from typing import Any

import pytest
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)
from typing_extensions import override

from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers import SelfQueryRetriever
from tests.unit_tests.indexes.test_indexing import InMemoryVectorStore
from tests.unit_tests.llms.fake_llm import FakeLLM


class FakeTranslator(Visitor):
    allowed_comparators = (
        Comparator.EQ,
        Comparator.NE,
        Comparator.LT,
        Comparator.LTE,
        Comparator.GT,
        Comparator.GTE,
        Comparator.CONTAIN,
        Comparator.LIKE,
    )
    allowed_operators = (Operator.AND, Operator.OR, Operator.NOT)

    def _format_func(self, func: Operator | Comparator) -> str:
        self._validate_func(func)
        return f"${func.value}"

    def visit_operation(self, operation: Operation) -> dict:
        args = [arg.accept(self) for arg in operation.arguments]
        return {self._format_func(operation.operator): args}

    def visit_comparison(self, comparison: Comparison) -> dict:
        return {
            comparison.attribute: {
                self._format_func(comparison.comparator): comparison.value,
            },
        }

    def visit_structured_query(
        self,
        structured_query: StructuredQuery,
    ) -> tuple[str, dict]:
        if structured_query.filter is None:
            kwargs = {}
        else:
            kwargs = {"filter": structured_query.filter.accept(self)}
        return structured_query.query, kwargs


class InMemoryVectorstoreWithSearch(InMemoryVectorStore):
    @override
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        res = self.store.get(query)
        if res is None:
            return []
        return [res]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(
        queries={
            "1": """```json
{
    "query": "test",
    "filter": null
}
```""",
            "bar": "baz",
        },
        sequential_responses=True,
    )


@pytest.fixture
def fake_vectorstore() -> InMemoryVectorstoreWithSearch:
    vectorstore = InMemoryVectorstoreWithSearch()
    vectorstore.add_documents(
        [
            Document(
                page_content="test",
                metadata={
                    "foo": "bar",
                },
            ),
        ],
        ids=["test"],
    )
    return vectorstore


@pytest.fixture
def fake_self_query_retriever(
    fake_llm: FakeLLM,
    fake_vectorstore: InMemoryVectorstoreWithSearch,
) -> SelfQueryRetriever:
    return SelfQueryRetriever.from_llm(
        llm=fake_llm,
        vectorstore=fake_vectorstore,
        document_contents="test",
        metadata_field_info=[
            AttributeInfo(
                name="foo",
                type="string",
                description="test",
            ),
        ],
        structured_query_translator=FakeTranslator(),
    )


def test__get_relevant_documents(fake_self_query_retriever: SelfQueryRetriever) -> None:
    relevant_documents = fake_self_query_retriever._get_relevant_documents(
        "foo",
        run_manager=CallbackManagerForRetrieverRun.get_noop_manager(),
    )
    assert len(relevant_documents) == 1
    assert relevant_documents[0].metadata["foo"] == "bar"


async def test__aget_relevant_documents(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    relevant_documents = await fake_self_query_retriever._aget_relevant_documents(
        "foo",
        run_manager=AsyncCallbackManagerForRetrieverRun.get_noop_manager(),
    )
    assert len(relevant_documents) == 1
    assert relevant_documents[0].metadata["foo"] == "bar"


def test__prepare_query_preserves_caller_filter_when_llm_emits_none(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    caller_filter = {"tenant": {"$eq": "A"}}
    fake_self_query_retriever.search_kwargs = {"filter": caller_filter}

    new_query, search_kwargs = fake_self_query_retriever._prepare_query(
        "notes",
        StructuredQuery(query="notes", filter=None),
    )

    assert new_query == "notes"
    assert search_kwargs == {"filter": {"tenant": {"$eq": "A"}}}


def test__prepare_query_combines_caller_and_llm_dict_filters(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    caller_filter = {"tenant": {"$eq": "A"}}
    fake_self_query_retriever.search_kwargs = {"filter": caller_filter, "k": 10}
    llm_filter = Comparison(
        comparator=Comparator.EQ,
        attribute="tenant",
        value="B",
    )

    _, search_kwargs = fake_self_query_retriever._prepare_query(
        "notes",
        StructuredQuery(query="notes", filter=llm_filter, limit=3),
    )

    assert search_kwargs == {
        "filter": {
            "$and": [
                {"tenant": {"$eq": "A"}},
                {"tenant": {"$eq": "B"}},
            ],
        },
        "k": 3,
    }
    assert fake_self_query_retriever.search_kwargs == {
        "filter": {"tenant": {"$eq": "A"}},
        "k": 10,
    }


def test__prepare_query_combines_string_expr_filters(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    class ExprTranslator(Visitor):
        allowed_comparators = (Comparator.EQ,)
        allowed_operators = (Operator.AND, Operator.OR)

        def visit_operation(self, operation: Operation) -> str:
            args = [f"({arg.accept(self)})" for arg in operation.arguments]
            return f" {operation.operator.value} ".join(args)

        def visit_comparison(self, comparison: Comparison) -> str:
            return f'{comparison.attribute} == "{comparison.value}"'

        def visit_structured_query(
            self,
            structured_query: StructuredQuery,
        ) -> tuple[str, dict[str, Any]]:
            if structured_query.filter is None:
                return structured_query.query, {}
            return (
                structured_query.query,
                {"expr": structured_query.filter.accept(self)},
            )

    fake_self_query_retriever.structured_query_translator = ExprTranslator()
    fake_self_query_retriever.search_kwargs = {"expr": 'tenant == "A"'}
    llm_filter = Operation(
        operator=Operator.OR,
        arguments=[
            Comparison(comparator=Comparator.EQ, attribute="cat", value="x"),
            Comparison(comparator=Comparator.EQ, attribute="cat", value="y"),
        ],
    )

    _, search_kwargs = fake_self_query_retriever._prepare_query(
        "notes",
        StructuredQuery(query="notes", filter=llm_filter),
    )

    assert search_kwargs == {
        "expr": '(tenant == "A") and ((cat == "x") or (cat == "y"))',
    }


def test__prepare_query_raises_when_filters_cannot_combine(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    fake_self_query_retriever.search_kwargs = {"filter": lambda _doc: True}
    llm_filter = Comparison(comparator=Comparator.EQ, attribute="foo", value="bar")

    with pytest.raises(ValueError, match="Cannot combine caller search_kwargs"):
        fake_self_query_retriever._prepare_query(
            "notes",
            StructuredQuery(query="notes", filter=llm_filter),
        )


def test__prepare_query_raises_when_translator_disallows_and(
    fake_self_query_retriever: SelfQueryRetriever,
) -> None:
    class NoAndTranslator(FakeTranslator):
        allowed_operators = (Operator.OR,)

    fake_self_query_retriever.structured_query_translator = NoAndTranslator()
    fake_self_query_retriever.search_kwargs = {"filter": {"tenant": {"$eq": "A"}}}
    llm_filter = Comparison(comparator=Comparator.EQ, attribute="foo", value="bar")

    with pytest.raises(ValueError, match="Cannot combine caller search_kwargs"):
        fake_self_query_retriever._prepare_query(
            "notes",
            StructuredQuery(query="notes", filter=llm_filter),
        )
