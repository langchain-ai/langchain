"""Client-side tool search: the model searches a catalog and loads what it finds."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NotRequired,
    Protocol,
    TypeAlias,
    cast,
    runtime_checkable,
)

from langchain_core._api import beta
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables.config import run_in_executor
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.runtime import Runtime, get_runtime
from langgraph.types import Command

from langchain.agents.middleware.provider_tool_search import (
    _SERVER_TOOL_SEARCH_TOOLS,
    _defer_tool_if_needed,
    _get_model_provider,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    ResponseT,
    ToolCallRequest,
)
from langchain.tools import ToolRuntime  # noqa: TC001  # resolved at runtime for tool injection

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore

DEFER_LOADING = "defer_loading"
"""Tool `extras` key that marks a tool as searchable instead of bound up front."""

SEARCH_TOOL_NAME = "tool_search"
_OWN_TOOL = "langchain_tool_search"
"""Metadata key on the tools this middleware adds."""
DISPATCH_TOOL_NAME = "call_tool"
_DISPATCH_KEY = "langchain_tool_search_dispatched"
_DISPATCH_ERRORS_KEY = "langchain_tool_search_dispatch_errors"
_ASYNC_CATALOG_ERROR = "Async searchable_tools requires the async agent API (for example, ainvoke)."

_SEARCH_AGAIN = (
    "\n\nIf none of these does what you need, search again with different words "
    "instead of using a near match."
)

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_CJK_RANGES = (
    (0x2E80, 0x2EFF),
    (0x2F00, 0x2FDF),
    (0x3000, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FA1F),
    (0x30000, 0x323AF),
)


def _is_cjk(char: str) -> bool:
    codepoint = ord(char)
    return any(start <= codepoint <= end for start, end in _CJK_RANGES)


_INDEXES_KEPT = 64
"""Tool sets `BM25ToolRetriever` keeps indexed, such as one per user."""


SearchableToolsFn: TypeAlias = Callable[
    [Mapping[str, Any], Runtime[ContextT]],
    Sequence[BaseTool] | Awaitable[Sequence[BaseTool]],
]
"""Sync or async lookup of searchable tools for the current agent run."""


@dataclass(frozen=True)
class SearchHit:
    """A matched tool with an optional retriever-specific score."""

    tool: BaseTool
    score: float | None = None


class ToolRetriever(Protocol):
    """Ranks searchable tools for a query.

    Thresholds, top-k and reranking belong here, not in the middleware. Optionally
    implement `aretrieve(query, tools, runtime) -> list[SearchHit]` for native async
    retrieval; otherwise the async search tool runs `retrieve` in an executor.
    """

    def retrieve(
        self, query: str, tools: Sequence[BaseTool], runtime: ToolRuntime
    ) -> list[SearchHit]:
        """Return the tools that best match `query`, best first."""
        ...


@runtime_checkable
class _AsyncToolRetriever(Protocol):
    async def aretrieve(
        self, query: str, tools: Sequence[BaseTool], runtime: ToolRuntime
    ) -> list[SearchHit]: ...


def _keep_first(current: dict[str, str] | None, update: dict[str, str] | None) -> dict[str, str]:
    """Merge loaded-tool records so a tool keeps the search that first loaded it."""
    merged = dict(current or {})
    for name, anchor in (update or {}).items():
        merged.setdefault(name, anchor)
    return merged


class ToolSearchState(AgentState[ResponseT]):
    """State for `ToolSearchMiddleware`."""

    tool_search_loaded: NotRequired[Annotated[dict[str, str], PrivateStateAttr, _keep_first]]
    """Loaded tool name to the `tool_call_id` of the search that found it, in load order."""


def _tokens(text: str) -> list[str]:
    """Tokenize ASCII words and preserve useful terms from other scripts.

    CJK text commonly has no spaces between words, so adjacent character
    bigrams provide a lightweight lexical signal without an external segmenter.
    """
    runs: list[str] = []
    current: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in {"L", "M", "N"}:
            current.append(char)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))

    tokens: list[str] = []
    for run in runs:
        if run.isascii():
            tokens.extend(word.casefold() for word in _WORD.findall(run))
        else:
            folded = run.casefold()
            if any(_is_cjk(char) for char in folded):
                if len(folded) == 1:
                    tokens.append(folded)
                else:
                    tokens.extend(folded[index : index + 2] for index in range(len(folded) - 1))
            else:
                tokens.append(folded)
    return tokens


def _index_fields(tool: BaseTool) -> tuple[str, ...]:
    return (tool.name, tool.description, _server_name(tool), *tool.args)


def _server_name(tool: BaseTool) -> str:
    """Return the MCP server a tool came from, or an empty string."""
    server = ((tool.metadata or {}).get("mcp") or {}).get("server")
    name = server.get("name") if isinstance(server, dict) else server
    return name if isinstance(name, str) else ""


class _Bm25:
    """Okapi BM25 over pre-tokenized documents."""

    def __init__(
        self, documents: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75
    ) -> None:
        self._k1 = k1
        self._b = b
        self._counts = [Counter(document) for document in documents]
        average = sum(map(len, documents)) / len(documents) if documents else 0
        self._lengths = [len(document) / (average or 1) for document in documents]
        self._having = Counter(term for count in self._counts for term in count)

    def scores(self, query: Sequence[str]) -> list[float]:
        total = len(self._counts)
        scores = [0.0] * total
        for term in set(query):
            having = self._having[term]
            if not having:
                continue
            idf = math.log(1 + (total - having + 0.5) / (having + 0.5))
            for index, count in enumerate(self._counts):
                frequency = count[term]
                if frequency:
                    norm = self._k1 * (1 - self._b + self._b * self._lengths[index])
                    scores[index] += idf * frequency * (self._k1 + 1) / (frequency + norm)
        return scores


def _bm25(documents: tuple[tuple[str, ...], ...]) -> _Bm25:
    return _Bm25([_tokens(" ".join(fields)) for fields in documents])


@beta()
class BM25ToolRetriever:
    """Keyword search over tool names, descriptions, argument names and MCP server names.

    All of a tool's text is scored as one document. An exact name match ranks first.
    """

    def __init__(self, *, k: int = 5) -> None:
        """Initialize the retriever.

        Args:
            k: Maximum number of tools to return. Every returned tool is loaded
                for the rest of the thread, so keep it small.
        """
        self.k = k
        self._index = functools.lru_cache(maxsize=_INDEXES_KEPT)(_bm25)

    def retrieve(
        self,
        query: str,
        tools: Sequence[BaseTool],
        runtime: ToolRuntime,  # noqa: ARG002  # protocol signature
    ) -> list[SearchHit]:
        """Return up to `k` tools matching `query`, best first."""
        if not tools:
            return []
        scores = self._index(tuple(map(_index_fields, tools))).scores(_tokens(query))
        exact = query.strip()
        ranked = sorted(
            (tool.name != exact, -score, tool.name, index)
            for index, (tool, score) in enumerate(zip(tools, scores, strict=True))
            if score > 0 or tool.name == exact
        )
        return [SearchHit(tools[index], scores[index]) for *_, index in ranked[: self.k]]


@beta()
class EmbeddingToolRetriever:
    """Semantic search over tool names and descriptions.

    Tool text is indexed by content, so different tools with the same name can
    coexist. Shared stores must support lookup by ID and scored similarity search.
    Results are filtered to the current catalog on the client. A shared store may
    need repeated, increasingly large searches if many indexed tools aren't in
    that catalog, so use separate stores for very large or disjoint catalogs.
    """

    def __init__(
        self,
        embeddings: Embeddings | None = None,
        *,
        vectorstore: VectorStore | None = None,
        k: int = 5,
        score_threshold: float | None = None,
    ) -> None:
        """Initialize the retriever.

        Args:
            embeddings: Model for the default in-memory vector store. Provide
                exactly one of `embeddings` or `vectorstore`.
            vectorstore: A store configured to embed tool text and queries.
            k: Maximum number of tools to return.
            score_threshold: Minimum score to return a tool. Use a store that
                returns higher scores for better matches when setting a threshold.
        """
        self._indexed: set[str] | None = None
        if vectorstore is None:
            if embeddings is None:
                msg = "Provide exactly one of embeddings or vectorstore."
                raise ValueError(msg)
            if importlib.util.find_spec("numpy") is None:
                msg = (
                    "EmbeddingToolRetriever needs numpy for its in-memory store. "
                    "Install it with `pip install numpy`."
                )
                raise ImportError(msg)
            vectorstore = InMemoryVectorStore(embeddings)
            self._indexed = set()
        elif embeddings is not None:
            msg = "Provide exactly one of embeddings or vectorstore."
            raise ValueError(msg)
        self.k = k
        self.score_threshold = score_threshold
        self._store = vectorstore

    def _ranked(
        self, scored: Sequence[tuple[Document, float]], by_id: Mapping[str, BaseTool]
    ) -> list[SearchHit]:
        hits: dict[str, SearchHit] = {}
        for document, score in scored:
            if self.score_threshold is not None and score < self.score_threshold:
                continue
            key = _embedding_id(document.page_content)
            if key in by_id:
                hits.setdefault(key, SearchHit(by_id[key], score))
        return list(hits.values())[: self.k]

    def _fetch(self, target: int, catalog_size: int) -> int:
        return (
            target + max(0, len(self._indexed) - catalog_size)
            if self._indexed is not None
            else target
        )

    def _exhausted(self, scored: Sequence[tuple[Document, float]], fetch: int) -> bool:
        """Whether a larger search can't add hits: the store ran out or fell below the threshold."""
        if len(scored) < fetch:
            return True
        return self.score_threshold is not None and scored[-1][1] < self.score_threshold

    def retrieve(
        self,
        query: str,
        tools: Sequence[BaseTool],
        runtime: ToolRuntime,  # noqa: ARG002  # protocol signature
    ) -> list[SearchHit]:
        """Return up to `k` scored tools closest in meaning to `query`, best first."""
        if not tools or self.k <= 0:
            return []
        by_id, documents = _embedding_documents(tools)
        indexed = (
            self._indexed
            if self._indexed is not None
            else {d.id for d in self._store.get_by_ids(list(by_id))}
        )
        if pending := {id_: doc for id_, doc in documents.items() if id_ not in indexed}:
            self._store.add_documents(list(pending.values()), ids=list(pending))
            if self._indexed is not None:
                self._indexed.update(documents)
        target = min(self.k, len(by_id))
        fetch = self._fetch(target, len(by_id))
        while True:
            scored = self._store.similarity_search_with_score(query, k=fetch)
            hits = self._ranked(scored, by_id)
            if self._indexed is not None or len(hits) >= target or self._exhausted(scored, fetch):
                return hits
            fetch *= 2

    async def aretrieve(
        self,
        query: str,
        tools: Sequence[BaseTool],
        runtime: ToolRuntime,  # noqa: ARG002  # protocol signature
    ) -> list[SearchHit]:
        """Asynchronously index tools and return up to `k` scored matches."""
        if not tools or self.k <= 0:
            return []
        by_id, documents = _embedding_documents(tools)
        indexed = (
            self._indexed
            if self._indexed is not None
            else {d.id for d in await self._store.aget_by_ids(list(by_id))}
        )
        if pending := {id_: doc for id_, doc in documents.items() if id_ not in indexed}:
            await self._store.aadd_documents(list(pending.values()), ids=list(pending))
            if self._indexed is not None:
                self._indexed.update(documents)
        target = min(self.k, len(by_id))
        fetch = self._fetch(target, len(by_id))
        while True:
            scored = await self._store.asimilarity_search_with_score(query, k=fetch)
            hits = self._ranked(scored, by_id)
            if self._indexed is not None or len(hits) >= target or self._exhausted(scored, fetch):
                return hits
            fetch *= 2


def _embedding_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _embedding_documents(
    tools: Sequence[BaseTool],
) -> tuple[dict[str, BaseTool], dict[str, Document]]:
    by_id: dict[str, BaseTool] = {}
    documents: dict[str, Document] = {}
    for tool in tools:
        server = _server_name(tool)
        prefix = f"[{server}] " if server else ""
        tokens = " ".join(_tokens(tool.name))
        text = f"{prefix}{tool.name} ({tokens}): {tool.description}"
        key = _embedding_id(text)
        by_id[key] = tool
        documents[key] = Document(text, id=key, metadata={"name": tool.name})
    return by_id, documents


def _format_tool_search_results(
    hits: Sequence[SearchHit], loading: Literal["bind", "dispatch"] | None
) -> str:
    """Format search results for the model using the default tool search layout.

    Args:
        hits: Matches in retriever order.
        loading: The mode that determines how the model invokes found tools.

    Returns:
        The search tool's text result.
    """
    if not hits:
        return "No matching tools. Try other words."
    if loading == "bind":
        lines = [f"- {hit.tool.name}: {hit.tool.description}" for hit in hits]
        return "Found tools, now available to call:\n" + "\n".join(lines) + _SEARCH_AGAIN
    specs = [convert_to_openai_tool(hit.tool)["function"] for hit in hits]
    run = f". Run one with {DISPATCH_TOOL_NAME}(name, arguments)" if loading else ""
    return f"Found tools{run}:\n" + json.dumps(specs, indent=1) + _SEARCH_AGAIN


@beta(obj_type="middleware")
class ToolSearchMiddleware(AgentMiddleware[ToolSearchState[ResponseT], ContextT, ResponseT]):
    """Let the model search a tool catalog and load only the tools it finds.

    Searchable tools are hidden from the model until a `tool_search` call returns
    them. Loaded tools are never unloaded.

    With `loading="bind"`, loaded tools become ordinary tools, appended to the
    tool list.

    With `loading="dispatch"`, the tool list never changes on any model. The search
    result carries each found tool's schema and the model runs one through
    `call_tool(name, arguments)`. The call is recorded in state under the tool's
    own name, so approval, limits and tracing treat it as a direct call.

    With `loading=None`, the middleware only searches. The search result carries
    each found tool's schema, the tool list never changes and there is no
    `call_tool`. Use it when the model runs tools another way, such as from code.
    List the middleware that runs them before this one, so it sees the hidden tools.

    With `loading="native"`, Anthropic or OpenAI searches the catalog on the server.
    No client search tools are registered. A step with an empty catalog adds no
    search tool, so it runs on any provider.

    Changing providers mid-thread does not convert native tool search history:
    `server_tool_use`, `tool_search_tool_result`, and `tool_search_call` blocks
    are not translated between providers.

    Place this middleware after any middleware that swaps the model, and before
    prompt caching, so it shapes the final request.

    A `searchable_tools` callable defines the entire catalog, ignoring deferral
    flags. Without a callable, flags and static entries are applied to the tools
    available at each step. A flag added only to the model request can hide a tool
    without making it searchable. Use a callable for per-request gating or deferral.

    Hiding a tool is not access control. Enforce authorization in `wrap_tool_call`
    (or `awrap_tool_call`) even for tools the agent already knows. Use the same
    hooks in outer middleware to run catalog tools not registered on the agent.

    !!! warning

        Experimental. The retriever signature may change.
    """

    state_schema = ToolSearchState  # type: ignore[assignment]

    def __init__(
        self,
        *,
        retriever: ToolRetriever | None = None,
        searchable_tools: Sequence[str | BaseTool] | SearchableToolsFn[ContextT] | None = None,
        loading: Literal["bind", "dispatch", "native"] | None = "bind",
        format_results: Callable[
            [Sequence[SearchHit], Literal["bind", "dispatch"] | None],
            str | list[str | dict[str, Any]],
        ]
        | None = None,
        search_tool_name: str = SEARCH_TOOL_NAME,
        search_tool_description: str | None = None,
    ) -> None:
        """Initialize tool search.

        Args:
            retriever: Ranks searchable tools for client-side search. Defaults to
                `BM25ToolRetriever`. Do not set a retriever for `"native"`.
            searchable_tools: Names of registered tools to make searchable, in
                addition to tools whose `extras` set `defer_loading`. A tool object
                counts as its name. Alternatively, a sync or async callable of
                `(state, runtime)` defining the entire catalog, which may include
                tools not registered on the agent. Both model and tool calls pass
                the graph `Runtime`, with `context` and `store`. Return the same
                gated tools in both contexts. Async callables require the async
                agent API.
            loading: How the model reaches a found tool. `"bind"` makes it an
                ordinary tool. `"dispatch"` keeps the tool list fixed and runs it
                through `call_tool`. `None` keeps the tool list fixed and adds no
                way to run it. `"native"` uses provider search.
            format_results: Customize model-visible search content from the ranked
                hits and loading mode. Defaults to the built-in layout. The message
                artifact always contains tool names. Native search does not call it.
            search_tool_name: Name the model calls to search.
            search_tool_description: Description shown to the model. `None` uses
                the built-in description for the loading mode.
        """
        super().__init__()
        if loading == "native" and retriever is not None:
            msg = 'A retriever cannot be specified with loading="native"; search is server-side.'
            raise ValueError(msg)
        if loading == "dispatch" and search_tool_name == DISPATCH_TOOL_NAME:
            msg = f"search_tool_name cannot be {DISPATCH_TOOL_NAME!r} in dispatch mode."
            raise ValueError(msg)
        self.loading = loading
        self.search_tool_name = search_tool_name
        self._format_results = (
            format_results if format_results is not None else _format_tool_search_results
        )
        self._search_tool_description = search_tool_description
        self._lookup = searchable_tools if callable(searchable_tools) else None
        static = () if callable(searchable_tools) else (searchable_tools or ())
        self._static_names = {t if isinstance(t, str) else t.name for t in static}
        self.tools: list[BaseTool] = []
        if loading == "native":
            self.retriever = None
            self.state_schema = cast("type[ToolSearchState[ResponseT]]", AgentState)
        else:
            self.retriever = retriever if retriever is not None else BM25ToolRetriever()
            self.tools.append(self._search_tool(self.retriever, loading))
            if loading == "dispatch":
                self.tools.append(self._dispatch_tool())

    def _supplied(self, state: Mapping[str, Any], runtime: Runtime[ContextT]) -> Sequence[BaseTool]:
        """Return the tools the `searchable_tools` callable gives for this step.

        Returns nothing without a callable. Raises `TypeError` for an async
        callable, which only the async agent API can await.
        """
        if self._lookup is None:
            return ()
        if inspect.iscoroutinefunction(self._lookup):
            raise TypeError(_ASYNC_CATALOG_ERROR)
        tools = self._lookup(state, runtime)
        if inspect.isawaitable(tools):
            if inspect.iscoroutine(tools):
                tools.close()
            raise TypeError(_ASYNC_CATALOG_ERROR)
        return tools

    async def _asupplied(
        self, state: Mapping[str, Any], runtime: Runtime[ContextT]
    ) -> Sequence[BaseTool]:
        """Return the tools the `searchable_tools` callable gives, awaiting an async one."""
        tools = self._lookup(state, runtime) if self._lookup else ()
        return await tools if inspect.isawaitable(tools) else tools

    def _catalog(
        self, tools: Sequence[BaseTool | dict[str, Any]], supplied: Sequence[BaseTool]
    ) -> dict[str, BaseTool]:
        """Return the searchable tools for one step, by name.

        The model call and the search tool each compute it, so both must reach
        the same answer. With a callable, the catalog is exactly `supplied`.
        Without one, it is the tools in `tools` that `searchable_tools` names or
        that set `defer_loading`. `tools` is the model request's tools on the
        model side and the agent's registered tools on the search side.
        """
        if self._lookup is not None:
            self._validate(supplied)
            return {t.name: t for t in supplied if not (t.metadata or {}).get(_OWN_TOOL)}
        return {
            t.name: t
            for t in tools
            if isinstance(t, BaseTool)
            and not (t.metadata or {}).get(_OWN_TOOL)
            and (t.name in self._static_names or (t.extras or {}).get(DEFER_LOADING) is True)
        }

    def _tool_catalog(
        self, runtime: ToolRuntime[Any, Any], supplied: Sequence[BaseTool]
    ) -> dict[str, BaseTool]:
        tools = runtime.tools
        unknown = self._static_names.difference(t.name for t in tools)
        if unknown:
            msg = (
                "ToolSearchMiddleware: searchable_tools references tool(s) the agent "
                f"doesn't have: {', '.join(sorted(unknown))}"
            )
            raise ValueError(msg)
        return self._catalog(tools, supplied)

    def _found(
        self,
        hits: list[SearchHit],
        runtime: ToolRuntime,
        loading: Literal["bind", "dispatch"] | None,
    ) -> Command[Any]:
        names = [hit.tool.name for hit in hits]
        message = ToolMessage(
            self._format_results(hits, loading),
            tool_call_id=runtime.tool_call_id,
            name=self.search_tool_name,
            artifact=names,
        )
        update: dict[str, Any] = {"messages": [message]}
        if self.loading in {"bind", "dispatch"}:
            update["tool_search_loaded"] = dict.fromkeys(names, runtime.tool_call_id)
        return Command(update=update)

    def _search_tool(
        self, retriever: ToolRetriever, loading: Literal["bind", "dispatch"] | None
    ) -> BaseTool:
        def search(query: str, runtime: ToolRuntime[Any, Any]) -> Command[Any]:
            supplied = self._supplied(runtime.state, get_runtime())
            catalog = list(self._tool_catalog(runtime, supplied).values())
            return self._found(retriever.retrieve(query, catalog, runtime), runtime, loading)

        async def asearch(query: str, runtime: ToolRuntime[Any, Any]) -> Command[Any]:
            supplied = await self._asupplied(runtime.state, get_runtime())
            catalog = list(self._tool_catalog(runtime, supplied).values())
            if isinstance(retriever, _AsyncToolRetriever):
                hits = await retriever.aretrieve(query, catalog, runtime)
            else:
                hits = await run_in_executor(None, retriever.retrieve, query, catalog, runtime)
            return self._found(hits, runtime, loading)

        return StructuredTool.from_function(
            func=search,
            coroutine=asearch,
            name=self.search_tool_name,
            metadata={_OWN_TOOL: True},
            description=(
                self._search_tool_description
                if self._search_tool_description is not None
                else "Search for more tools by describing the capability you need. "
                + (
                    "The result gives each found tool's name and input schema."
                    if loading is None
                    else f"Run the tools it finds with {DISPATCH_TOOL_NAME}(name, arguments)."
                    if loading == "dispatch"
                    else "Tools it finds become available on your next turn."
                )
            ),
        )

    def _dispatch_problem(
        self, name: object, arguments: object, catalog: dict[str, BaseTool]
    ) -> str | None:
        """Return why `call_tool(name, arguments)` can't run, or `None` if it can.

        Any searchable tool can run, found or not: the model may have learned its
        name and schema elsewhere, and hiding a tool does not block it.
        """
        if not isinstance(name, str) or not name.strip():
            return f"Pass the exact `name` {self.search_tool_name} returned."
        if name not in catalog:
            return f"No tool named {name!r}. Use {self.search_tool_name} to find tools."
        if not isinstance(arguments, dict):
            return "`arguments` must be an object of the tool's arguments."
        return _schema_problem(catalog[name], arguments)

    def _dispatch_tool(self) -> BaseTool:
        def reject(
            name: str,
            runtime: ToolRuntime[Any, Any],
            arguments: dict[str, Any] | None,
            supplied: Sequence[BaseTool],
        ) -> str:
            errors = _calling_message_metadata(runtime).get(_DISPATCH_ERRORS_KEY, {})
            problem = errors.get(runtime.tool_call_id) or self._dispatch_problem(
                name, _as_object(arguments or {}), self._tool_catalog(runtime, supplied)
            )
            msg = problem or "The call could not be dispatched."
            raise ToolException(msg)

        def call_tool(
            runtime: ToolRuntime[Any, Any],
            name: str,
            arguments: dict[str, Any] | None = None,
        ) -> str:
            return reject(name, runtime, arguments, self._supplied(runtime.state, get_runtime()))

        async def acall_tool(
            runtime: ToolRuntime[Any, Any],
            name: str,
            arguments: dict[str, Any] | None = None,
        ) -> str:
            return reject(
                name, runtime, arguments, await self._asupplied(runtime.state, get_runtime())
            )

        return StructuredTool.from_function(
            func=call_tool,
            coroutine=acall_tool,
            name=DISPATCH_TOOL_NAME,
            metadata={_OWN_TOOL: True},
            handle_tool_error=True,
            description=(
                f"Run a tool found by {self.search_tool_name}. Pass the tool's name and its "
                "arguments as an object."
            ),
        )

    def _record_calls(
        self, response: ModelResponse[ResponseT] | AIMessage, catalog: dict[str, BaseTool]
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Translate dispatch calls and keep the IDs needed to replay them."""

        def record(message: AIMessage) -> AIMessage:
            metadata = dict(message.response_metadata)
            dispatched: list[str] = []
            errors: dict[str, str] = {}

            def direct(call: ToolCall) -> ToolCall:
                call_id = call["id"]
                if call["name"] != DISPATCH_TOOL_NAME or not call_id:
                    return call
                name = call["args"].get("name")
                arguments = _as_object(call["args"].get("arguments") or {})
                if problem := self._dispatch_problem(name, arguments, catalog):
                    errors[call_id] = problem
                    return call
                dispatched.append(call_id)
                return ToolCall(
                    name=str(name),
                    args=cast("dict[str, Any]", arguments),
                    id=call_id,
                    type="tool_call",
                )

            if self.loading == "dispatch":
                message = _with_calls(message, direct)
            if dispatched:
                metadata[_DISPATCH_KEY] = dispatched
            if errors:
                metadata[_DISPATCH_ERRORS_KEY] = errors
            if metadata == message.response_metadata:
                return message
            return message.model_copy(update={"response_metadata": metadata})

        if isinstance(response, AIMessage):
            return record(response)
        return replace(
            response, result=[record(m) if isinstance(m, AIMessage) else m for m in response.result]
        )

    def _to_dispatch_calls(self, messages: Sequence[AnyMessage]) -> list[AnyMessage]:
        """Show the model only its original dispatch calls as `call_tool` calls."""

        def dispatch(call: ToolCall) -> ToolCall:
            if call["id"] not in dispatched:
                return call
            args = {"name": call["name"], "arguments": call["args"]}
            return ToolCall(name=DISPATCH_TOOL_NAME, args=args, id=call["id"], type="tool_call")

        restored: list[AnyMessage] = []
        dispatched: set[str | None] = set()
        for message in messages:
            if isinstance(message, AIMessage):
                dispatched.update(message.response_metadata.get(_DISPATCH_KEY, ()))
                restored.append(_with_calls(message, dispatch))
            elif isinstance(message, ToolMessage) and message.tool_call_id in dispatched:
                restored.append(message.model_copy(update={"name": DISPATCH_TOOL_NAME}))
            else:
                restored.append(message)
        return restored

    def _validate(self, tools: Sequence[BaseTool | dict[str, Any]]) -> None:
        """Raise on a tool that shadows one of ours."""
        present = {tool.name: tool for tool in tools if isinstance(tool, BaseTool)}
        shadowed = sorted(
            own.name
            for own in self.tools
            if own.name in present and not (present[own.name].metadata or {}).get(_OWN_TOOL)
        )
        if shadowed:
            msg = f"ToolSearchMiddleware reserves the tool name(s): {', '.join(shadowed)}"
            raise ValueError(msg)

    def _prepare(
        self, request: ModelRequest[ContextT], catalog: Mapping[str, BaseTool]
    ) -> ModelRequest[ContextT]:
        self._validate([*request.tools, *catalog.values()])
        kept = [
            _without_defer(t) if isinstance(t, BaseTool) else t
            for t in request.tools
            if not isinstance(t, BaseTool) or t.name not in catalog
        ]
        if self.loading == "bind":
            kept.extend(
                _without_defer(catalog[name]) for name in _loaded(request.state) if name in catalog
            )
        return request.override(tools=kept, messages=self._model_messages(request.messages))

    def _model_messages(self, messages: list[AnyMessage]) -> list[AnyMessage]:
        if self.loading == "dispatch":
            messages = self._to_dispatch_calls(messages)
        return [_without_search_metadata(m) for m in messages]

    def _native_provider(self, request: ModelRequest[ContextT]) -> str:
        provider = _get_model_provider(request.model, request.runtime)
        if provider is None or provider not in _SERVER_TOOL_SEARCH_TOOLS:
            supported = ", ".join(sorted(_SERVER_TOOL_SEARCH_TOOLS))
            msg = (
                "ToolSearchMiddleware requires a provider with server-side tool search "
                f'for loading="native"; got {provider!r}. Supported providers: {supported}.'
            )
            raise ValueError(msg)
        return provider

    def _prepare_native(
        self, request: ModelRequest[ContextT], catalog: Mapping[str, BaseTool]
    ) -> ModelRequest[ContextT]:
        self._validate(request.tools)
        names = set(catalog)
        present: set[str] = set()
        tools: list[BaseTool | dict[str, Any]] = []
        for t in request.tools:
            if not isinstance(t, BaseTool):
                tools.append(t)
            elif not (t.metadata or {}).get(_OWN_TOOL):
                present.add(t.name)
                tools.append(
                    _defer_tool_if_needed(t, names) if t.name in names else _without_defer(t)
                )
        tools.extend(
            _defer_tool_if_needed(t, names) for name, t in catalog.items() if name not in present
        )
        if catalog:
            tools.append(dict(_SERVER_TOOL_SEARCH_TOOLS[self._native_provider(request)]))
        return request.override(tools=tools, messages=self._model_messages(request.messages))

    def prepare_request(
        self, request: ModelRequest[ContextT], catalog: Mapping[str, BaseTool]
    ) -> ModelRequest[ContextT]:
        """Shape a model request for this step's searchable catalog.

        Override to adjust the request or the catalog before tool search shapes
        the request, then call `super().prepare_request`. An empty catalog hides
        nothing and makes every tool on the request visible. With `"native"`, it
        also adds no provider search tool, which turns search off for the call.
        Other modes keep `tool_search`, and `call_tool` in dispatch mode, on the
        request. The `tool_search` tool computes its own catalog, so changing the
        catalog here changes only the model request.

        Args:
            request: The model request before tool search changes it.
            catalog: The searchable tools for this step, by name.

        Returns:
            The request to send to the model.
        """
        if self.loading == "native":
            return self._prepare_native(request, catalog)
        return self._prepare(request, catalog)

    def before_agent(
        self,
        state: ToolSearchState[ResponseT],
        runtime: Runtime[ContextT],  # noqa: ARG002  # hook signature
    ) -> dict[str, Any] | None:
        """Reload tools that earlier searches in the message history found.

        A run that starts from copied messages, such as a forked subagent, has the
        search results but not the private record of what they loaded.
        """
        if self.loading not in {"bind", "dispatch"}:
            return None
        loaded = _loaded(state)
        missing = {
            name: anchor
            for name, anchor in _found_in(state["messages"], self.search_tool_name).items()
            if name not in loaded
        }
        return {"tool_search_loaded": missing} if missing else None

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Hide unloaded searchable tools and show loaded ones."""
        supplied = self._supplied(request.state, request.runtime)
        catalog = self._catalog(request.tools, supplied)
        response = handler(self.prepare_request(request, catalog))
        if self.loading == "native":
            return response
        return self._record_calls(response, catalog)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Hide unloaded searchable tools and show loaded ones."""
        supplied = await self._asupplied(request.state, request.runtime)
        catalog = self._catalog(request.tools, supplied)
        response = await handler(self.prepare_request(request, catalog))
        if self.loading == "native":
            return response
        return self._record_calls(response, catalog)

    def _mark_dispatch(self, request: ToolCallRequest) -> ToolCallRequest:
        tool = request.tool
        if (
            self.loading != "dispatch"
            or tool is None
            or request.tool_call["id"]
            not in _calling_message_metadata(request.runtime).get(_DISPATCH_KEY, ())
        ):
            return request
        metadata = {**(tool.metadata or {}), "ls_dispatched_via": DISPATCH_TOOL_NAME}
        return request.override(tool=tool.model_copy(update={"metadata": metadata}))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Mark the executed tool's trace when the call came through dispatch."""
        return handler(self._mark_dispatch(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Mark the executed tool's trace when the call came through dispatch."""
        return await handler(self._mark_dispatch(request))


def _calling_message_metadata(runtime: ToolRuntime[Any, Any]) -> dict[str, Any]:
    for message in reversed(runtime.state.get("messages", ())):
        if isinstance(message, AIMessage) and any(
            call["id"] == runtime.tool_call_id for call in message.tool_calls
        ):
            return message.response_metadata
    return {}


def _without_search_metadata(message: AnyMessage) -> AnyMessage:
    if not isinstance(message, AIMessage):
        return message
    private = {_DISPATCH_KEY, _DISPATCH_ERRORS_KEY}
    if private.isdisjoint(message.response_metadata):
        return message
    metadata = {k: v for k, v in message.response_metadata.items() if k not in private}
    return message.model_copy(update={"response_metadata": metadata})


def _as_object(arguments: object) -> object:
    """Parse `arguments` when a model sent the object as a JSON string."""
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments
    return arguments


def _schema_problem(tool: BaseTool, arguments: dict[str, Any]) -> str | None:
    """Check `arguments` against a JSON-schema tool, which the tool node doesn't validate."""
    schema = tool.args_schema
    if not isinstance(schema, dict):
        return None
    missing = [key for key in schema.get("required", ()) if key not in arguments]
    if missing:
        return (
            f"Missing required argument(s) for {tool.name}: {', '.join(missing)}. "
            f"Its parameters: {json.dumps(schema)}"
        )
    properties = schema.get("properties", {})
    unknown = [key for key in arguments if key not in properties]
    if unknown and schema.get("additionalProperties") is False:
        return f"Unknown argument(s) for {tool.name}: {', '.join(unknown)}."
    return None


def _with_calls(message: AIMessage, change: Callable[[ToolCall], ToolCall]) -> AIMessage:
    """Return `message` with `change` applied to its tool calls and their content blocks."""
    if not message.tool_calls:
        return message
    calls = [change(call) for call in message.tool_calls]
    changed: dict[str | None, ToolCall] = {
        c["id"]: c
        for c, old in zip(calls, message.tool_calls, strict=True)
        if c is not old and c["id"]
    }
    if not changed:
        return message
    content = message.content
    if isinstance(content, list):
        content = [_with_call_block(block, changed) for block in content]
    return message.model_copy(update={"tool_calls": calls, "content": content})


def _with_call_block(block: Any, changed: dict[str | None, ToolCall]) -> Any:
    """Mirror a changed tool call into a provider or standard tool-call content block."""
    if not isinstance(block, dict) or "name" not in block:
        return block
    call = changed.get(block.get("call_id")) or changed.get(block.get("id"))
    if call is None:
        return block
    updated = {**block, "name": call["name"]}
    for key in ("input", "args"):
        if key in block:
            updated[key] = call["args"]
    if "arguments" in block:
        updated["arguments"] = json.dumps(call["args"])
    return updated


def _found_in(messages: Sequence[AnyMessage], search_tool_name: str) -> dict[str, str]:
    """Return each tool the search results in `messages` found, with the first search that did."""
    found: dict[str, str] = {}
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == search_tool_name:
            for name in message.artifact if isinstance(message.artifact, list) else ():
                found.setdefault(name, message.tool_call_id)
    return found


def _loaded(state: Mapping[str, Any]) -> dict[str, str]:
    """Return the loaded-tool record: tool name to the search that found it, in found order."""
    return state.get("tool_search_loaded") or {}


def _without_defer(tool: BaseTool) -> BaseTool:
    extras = tool.extras or {}
    if DEFER_LOADING not in extras:
        return tool
    rest = {key: value for key, value in extras.items() if key != DEFER_LOADING}
    return tool.model_copy(update={"extras": rest})
