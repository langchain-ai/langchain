"""Wrapper around xAI's Responses API."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, Self, TypeAlias, cast

import openai
from langchain_core._api import warn_deprecated
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.utils import from_env
from langchain_core.utils._gateway import (
    _apply_gateway_config,
    _first_env,
    _gateway_headers,
    _with_gateway_headers,
)
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from langchain_xai._version import __version__
from langchain_xai.data._profiles import _PROFILES

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langchain_core.language_models import (
        ModelProfile,
        ModelProfileRegistry,
    )
    from langchain_core.language_models.chat_models import (
        LangSmithParams,
        LanguageModelInput,
    )
    from langchain_core.outputs import ChatGenerationChunk, ChatResult
    from langchain_core.runnables import Runnable

_DictOrPydanticClass: TypeAlias = dict[str, Any] | type[BaseModel] | type
_DictOrPydantic: TypeAlias = dict | BaseModel


_MODEL_PROFILES = cast("ModelProfileRegistry", _PROFILES)

_API_KEY_ENV = ("XAI_API_KEY", "GROK_API_KEY")


def _api_key_from_env() -> SecretStr | None:
    api_key = _first_env(_API_KEY_ENV)
    return SecretStr(api_key) if api_key else None


def _get_default_model_profile(model_name: str) -> ModelProfile:
    default = _MODEL_PROFILES.get(model_name) or {}
    return default.copy()


def _model_rejects_stop(model_name: str) -> bool:
    """Whether an *unprofiled* xAI model rejects the `stop` parameter.

    Used only as a fallback when no model profile is available; profiled models
    defer to their `reasoning_output` flag, which is authoritative. The flag and
    the name cannot be reconciled by string matching alone: the API accepts
    `stop` for `grok-4.20-0309-non-reasoning` but rejects it for
    `grok-4-fast-non-reasoning`, despite both containing `non-reasoning`.

    Every current `grok-3`, `grok-4`, and `grok-code-fast` model that is not in
    the generated profiles rejects `stop`, so the fallback drops it for those
    families. Dropping a `stop` the API would reject degrades more gracefully
    than letting the request fail outright.
    """
    return model_name.startswith(("grok-3", "grok-4")) or "grok-code-fast" in model_name


class ChatXAI(BaseChatOpenAI):  # type: ignore[override]
    r"""ChatXAI chat model.

    `ChatGrok` is an alias of this class, and `init_chat_model` accepts `grok` and
    `xai` as the provider.

    Requests go to xAI's [Responses API](https://docs.x.ai/developers/model-capabilities/text/generate-text)
    (`/v1/responses`) by default. Refer to [xAI's documentation](https://docs.x.ai/docs/api-reference)
    for more nuanced details on the API's behavior and supported parameters.

    !!! warning "Behavior changed in `langchain-xai` 1.5.0"

        The Responses API is the default. `AIMessage.content` is a list of content
        blocks; use `AIMessage.text` for the text. The Chat Completions-only parameters
        `n`, `seed`, `frequency_penalty`, `presence_penalty`, `logprobs` and `logit_bias`
        are not accepted, and `stop` is ignored.

    !!! deprecated

        As of `langchain-xai` 1.5.0, the Chat Completions API
        (`use_responses_api=False`) is deprecated. It will be removed in 2.0.0.

    Setup:
        Install `langchain-xai` and set environment variable `XAI_API_KEY`.
        `GROK_API_KEY` is read when `XAI_API_KEY` is not set.

        ```bash
        pip install -U langchain-xai
        export XAI_API_KEY="your-api-key"
        ```

    Key init args — completion params:
        model:
            Name of model to use.
        temperature:
            Sampling temperature between `0` and `2`. Higher values mean more random completions,
            while lower values (like `0.2`) mean more focused and deterministic completions.
            (Default: `1`.)
        max_tokens:
            Max number of tokens to generate. Refer to your [model's documentation](https://docs.x.ai/docs/models#model-pricing)
            for the maximum number of tokens it can generate.
        reasoning_effort:
            Reasoning effort, for models that support it.
        use_responses_api:
            Whether to use the Responses API. Defaults to `True`; `False` (the Chat
            Completions API) is deprecated.

    Key init args — client params:
        timeout:
            Timeout for requests.
        max_retries:
            Max number of retries.
        api_key:
            xAI API key. If not passed in will be read from env var `XAI_API_KEY`,
            then `GROK_API_KEY`.

    Instantiate:
        ```python
        from langchain_xai import ChatXAI

        model = ChatXAI(
            model="grok-4",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            # api_key="...",
            # other params...
        )
        ```

    Invoke:
        ```python
        messages = [
            (
                "system",
                "You are a helpful translator. Translate the user sentence to French.",
            ),
            ("human", "I love programming."),
        ]
        model.invoke(messages)
        ```

        ```python
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "J'adore la programmation.",
                    "annotations": [],
                    "id": "msg_168dceca-3b8b-4283-94e3-4c739dbc1525",
                }
            ],
            response_metadata={
                "id": "168dceca-3b8b-4283-94e3-4c739dbc1525",
                "model_name": "grok-4",
                "object": "response",
                "status": "completed",
            },
            id="168dceca-3b8b-4283-94e3-4c739dbc1525",
            usage_metadata={
                "input_tokens": 32,
                "output_tokens": 9,
                "total_tokens": 41,
            },
        )
        ```

        Reasoning models may return `reasoning` blocks before the text block.
        `AIMessage.text` returns the text:

        ```python
        model.invoke(messages).text
        ```

        ```python
        "J'adore la programmation."
        ```

    Stream:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

        ```python
        content='J' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content="'" id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content='ad' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content='ore' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content=' la' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content=' programm' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content='ation' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content='.' id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'
        content='' response_metadata={'finish_reason': 'stop', 'model_name': 'grok-4'} id='run-1bc996b5-293f-4114-96a1-e0f755c05eb9'

        ```

    Async:
        ```python
        await model.ainvoke(messages)

        # stream:
        # async for chunk in (await model.astream(messages))

        # batch:
        # await model.abatch([messages])
        ```

        ```python
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "J'adore la programmation.",
                    "annotations": [],
                    "id": "msg_09371a11-7f72-4c53-8e7c-9de5c238b34c",
                }
            ],
            response_metadata={
                "id": "09371a11-7f72-4c53-8e7c-9de5c238b34c",
                "model_name": "grok-4",
                "object": "response",
                "status": "completed",
            },
            id="09371a11-7f72-4c53-8e7c-9de5c238b34c",
            usage_metadata={
                "input_tokens": 32,
                "output_tokens": 9,
                "total_tokens": 41,
            },
        )
        ```

    Reasoning:
        [Certain xAI models](https://docs.x.ai/docs/models#model-pricing) support reasoning,
        which allows the model to provide reasoning content along with the response.

        If provided, reasoning content is returned as `reasoning` blocks in the `content`
        field of the `AIMessage` or `AIMessageChunk`.

        If supported, reasoning effort can be specified with `reasoning_effort`, in the
        model constructor or per call, which will control the amount of reasoning the
        model does.

        ```python
        model = ChatXAI(model="grok-4.3", reasoning_effort="high")
        model.invoke(messages, reasoning_effort="low")
        ```

    Tool calling / function calling:

    ```python
    from pydantic import BaseModel, Field

    model = ChatXAI(model="grok-4")


    class GetWeather(BaseModel):
        '''Get the current weather in a given location'''

        location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


    class GetPopulation(BaseModel):
        '''Get the current population in a given location'''

        location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


    model_with_tools = model.bind_tools([GetWeather, GetPopulation])
    ai_msg = model_with_tools.invoke("Which city is bigger: LA or NY?")
    ai_msg.tool_calls
    ```

    ```python
    [
        {
            "name": "GetPopulation",
            "args": {"location": "NY"},
            "id": "call_m5tstyn2004pre9bfuxvom8x",
            "type": "tool_call",
        },
        {
            "name": "GetPopulation",
            "args": {"location": "LA"},
            "id": "call_0vjgq455gq1av5sp9eb1pw6a",
            "type": "tool_call",
        },
    ]
    ```

    !!! note
        With stream response, the tool / function call will be returned in whole in a
        single chunk, instead of being streamed across chunks.

    Tool choice can be controlled by setting the `tool_choice` argument of `bind_tools`.
    For example, to disable tool / function calling:

    ```python
    model.bind_tools([GetWeather, GetPopulation], tool_choice="none")
    ```
    To require that the model always calls a tool / function, set `tool_choice` to `'required'`:

    ```python
    model.bind_tools([GetWeather, GetPopulation], tool_choice="required")
    ```

    To specify a tool / function to call, set `tool_choice` to the name of the tool / function:

    ```python
    from pydantic import BaseModel, Field

    model = ChatXAI(model="grok-4")

    class GetWeather(BaseModel):
        \"\"\"Get the current weather in a given location\"\"\"

        location: str = Field(..., description='The city and state, e.g. San Francisco, CA')


    class GetPopulation(BaseModel):
        \"\"\"Get the current population in a given location\"\"\"

        location: str = Field(..., description='The city and state, e.g. San Francisco, CA')


    model_with_tools = model.bind_tools(
        [GetWeather, GetPopulation], tool_choice="GetWeather"
    )
    ai_msg = model_with_tools.invoke(
        "Which city is bigger: LA or NY?",
    )
    ai_msg.tool_calls
    ```

    The resulting tool call would be:

    ```python
    [
        {
            "name": "GetWeather",
            "args": {"location": "Los Angeles, CA"},
            "id": "call_81668711",
            "type": "tool_call",
        }
    ]
    ```

    Parallel tool calling / parallel function calling:
        By default, parallel tool / function calling is enabled, so you can process
        multiple function calls in one request/response cycle. When two or more tool calls
        are required, all of the tool call requests will be included in the response body.

    Structured output:
        ```python
        from typing import Optional

        from pydantic import BaseModel, Field


        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: int | None = Field(description="How funny the joke is, from 1 to 10")


        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        Joke(
            setup="Why was the cat sitting on the computer?",
            punchline="To keep an eye on the mouse!",
            rating=7,
        )
        ```

    Web search:
        **Live Search** (the legacy `search_parameters` option) has been deprecated by xAI.
        Use `bind_tools` with compatible tool definitions when using the OpenAI-compatible
        Responses API instead. If you pass `search_parameters` to `ChatXAI`, a
        `DeprecationWarning` is emitted and the parameter is ignored; requests otherwise
        succeed without search.

    Token usage:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

        ```python
        {"input_tokens": 37, "output_tokens": 6, "total_tokens": 43}
        ```

    Logprobs:
        `logprobs` is a Chat Completions parameter, so it requires the deprecated
        `use_responses_api=False`:

        ```python
        logprobs_model = ChatXAI(model="grok-4", use_responses_api=False).bind(logprobs=True)
        messages = [("human", "Say Hello World! Do not return anything else.")]
        ai_msg = logprobs_model.invoke(messages)
        ai_msg.response_metadata["logprobs"]
        ```

        ```python
        {
            "content": None,
            "token_ids": [22557, 3304, 28808, 2],
            "tokens": [" Hello", " World", "!", "</s>"],
            "token_logprobs": [-4.7683716e-06, -5.9604645e-07, 0, -0.057373047],
        }
        ```

    Response metadata:

    ```python
    ai_msg = model.invoke(messages)
    ai_msg.response_metadata
    ```

    ```python
    {
        "id": "168dceca-3b8b-4283-94e3-4c739dbc1525",
        "model_name": "grok-4",
        "object": "response",
        "status": "completed",
    }
    ```
    """  # noqa: E501

    model_name: str = Field(default="grok-4", alias="model")
    """Model name to use."""

    xai_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=_api_key_from_env,
    )
    """xAI API key.

    Automatically read from env variable `XAI_API_KEY` if not provided, then from
    `GROK_API_KEY`.
    """

    xai_api_base: str = Field(
        alias="base_url",
        default_factory=from_env("XAI_API_BASE", default="https://api.x.ai/v1/"),
    )
    """Base URL path for API requests.

    Automatically read from env variable `XAI_API_BASE` if not provided.
    """

    use_responses_api: bool | None = True
    """Whether to use the Responses API (`/v1/responses`).

    !!! warning "Behavior changed in `langchain-xai` 1.5.0"

        Defaults to `True`. Previously requests went to the Chat Completions API
        unless a Responses-only feature was used.

    !!! deprecated

        As of `langchain-xai` 1.5.0, `use_responses_api=False` (the Chat Completions
        API, `/v1/chat/completions`) is deprecated. It will be removed in 2.0.0.
    """

    search_parameters: dict[str, Any] | None = None
    """**Deprecated.** Use web search tools instead:

    ```python
    ChatXAI(model="...").bind_tools([{"type": "web_search"}])
    ```
    """

    openai_api_key: SecretStr | None = None

    openai_api_base: str | None = None

    model_config = ConfigDict(
        populate_by_name=True,
    )

    @property
    def lc_secrets(self) -> dict[str, str]:
        """A map of constructor argument names to secret ids.

        For example, `{"xai_api_key": "XAI_API_KEY"}`
        """
        return {"xai_api_key": "XAI_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the LangChain object.

        Returns:
            `["langchain_xai", "chat_models"]`
        """
        return ["langchain_xai", "chat_models"]

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Return whether this model can be serialized by LangChain."""
        return True

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "xai-chat"

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Get the parameters used to invoke the model."""
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "xai"
        return params

    @model_validator(mode="after")
    def _set_xai_version(self) -> Self:
        """Set package version in metadata.

        Named uniquely to avoid shadowing `BaseChatOpenAI._set_openai_chat_version`;
        Pydantic replaces same-named validators rather than chaining them.
        """
        self._add_version("langchain-xai", __version__)
        return self

    @model_validator(mode="after")
    def _warn_search_parameters_deprecated(self) -> Self:
        """Emit deprecation warning if search_parameters (Live Search) is used."""
        if self.search_parameters:
            warnings.warn(
                "search_parameters (Live Search) is deprecated by xAI and is ignored. "
                'Use `ChatXAI(model="...").bind_tools([{"type": "web_search"}])` '
                "instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _warn_chat_completions_deprecated(self) -> Self:
        """Emit deprecation warning if the Chat Completions API is selected."""
        if self.use_responses_api is False:
            warn_deprecated(
                since="1.5.0",
                message=(
                    "`use_responses_api=False` (the xAI Chat Completions API) is "
                    "deprecated. The Responses API is the default; remove "
                    "`use_responses_api=False` to use it."
                ),
                removal="2.0.0",
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _apply_xai_gateway_config(cls, values: Any) -> Any:
        """Resolve the base URL and API key, applying LangSmith gateway settings.

        Routes through the gateway when `LANGSMITH_GATEWAY` is set or the model is
        built inside `langsmith_gateway`. See `langchain_core.utils._gateway` for
        precedence.
        """
        if isinstance(values, dict):
            _apply_gateway_config(
                values,
                cls,
                base_url_field="xai_api_base",
                api_key_field="xai_api_key",
                provider_path="xai/v1",
                base_url_env="XAI_API_BASE",
                api_key_env=_API_KEY_ENV,
                default_base_url="https://api.x.ai/v1/",
            )
        return values

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Validate that api key and python package exists in environment."""
        if self._langsmith_gateway_headers is None:
            self._langsmith_gateway_headers = _gateway_headers()
        if self.n is not None and self.n < 1:
            msg = "n must be at least 1."
            raise ValueError(msg)
        if self.n is not None and self.n > 1 and self.streaming:
            msg = "n must be 1 when streaming."
            raise ValueError(msg)

        client_params: dict = {
            "api_key": (
                self.xai_api_key.get_secret_value() if self.xai_api_key else None
            ),
            "base_url": self.xai_api_base,
            "timeout": self.request_timeout,
            "default_headers": _with_gateway_headers(
                self.default_headers, self._langsmith_gateway_headers
            ),
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            client_params["max_retries"] = self.max_retries

        if client_params["api_key"] is None:
            msg = (
                "xAI API key is not set. Please set it in the `xai_api_key` field or "
                "in the `XAI_API_KEY` or `GROK_API_KEY` environment variable."
            )
            raise ValueError(msg)

        if not (self.client or None):
            sync_specific: dict = {"http_client": self.http_client}
            self.client = openai.OpenAI(
                **client_params, **sync_specific
            ).chat.completions
            self.root_client = openai.OpenAI(**client_params, **sync_specific)
        if not (self.async_client or None):
            async_specific: dict = {"http_client": self.http_async_client}
            self.async_client = openai.AsyncOpenAI(
                **client_params, **async_specific
            ).chat.completions
            self.root_async_client = openai.AsyncOpenAI(
                **client_params,
                **async_specific,
            )

        # Enable streaming usage metadata by default
        if self.stream_usage is not False:
            self.stream_usage = True

        return self

    def _resolve_model_profile(self) -> ModelProfile | None:
        return _get_default_model_profile(self.model_name) or None

    def _use_responses_api(self, payload: dict) -> bool:  # noqa: ARG002
        return self.use_responses_api is not False

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        if self.use_previous_response_id and self._use_responses_api({}):
            messages = self._convert_input(input_).to_messages()
            for i in range(len(messages) - 1, -1, -1):
                msg = messages[i]
                if (
                    isinstance(msg, AIMessage)
                    and msg.response_metadata.get("object") == "response"
                    and (response_id := msg.response_metadata.get("id"))
                ):
                    input_ = messages[i + 1 :]
                    kwargs["previous_response_id"] = response_id
                    break
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if payload.get("stop") is not None:
            # xAI rejects `stop` for reasoning models. The model profile is
            # authoritative when available (it correctly distinguishes models
            # that only differ from each other by profile, not by name); the
            # name-based check is a fallback for aliases absent from the
            # generated profiles.
            model_profile = self._resolve_model_profile()
            rejects_stop = (
                bool(model_profile.get("reasoning_output"))
                if model_profile is not None
                else _model_rejects_stop(self.model_name)
            )
            if rejects_stop:
                payload.pop("stop", None)

        # xAI expects `reasoning_effort` in `extra_body`, not as a top-level field.
        # Move it there so it reaches the API.
        reasoning_effort = payload.pop("reasoning_effort", None)
        if reasoning_effort is not None:
            extra_body = payload.get("extra_body")
            if not isinstance(extra_body, dict):
                extra_body = {}
            payload["extra_body"] = {**extra_body, "reasoning_effort": reasoning_effort}

        return payload

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """Route to Chat Completions or Responses API."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            return super()._stream_responses(*args, **kwargs)
        return super()._stream(*args, **kwargs)

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Route to Chat Completions or Responses API."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            async for chunk in super()._astream_responses(*args, **kwargs):
                yield chunk
        else:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        rtn = super()._create_chat_result(response, generation_info)

        for generation in rtn.generations:
            generation.message.response_metadata["model_provider"] = "xai"

        if not isinstance(response, openai.BaseModel):
            return rtn

        if hasattr(response.choices[0].message, "reasoning_content"):  # type: ignore[attr-defined]
            rtn.generations[0].message.additional_kwargs["reasoning_content"] = (
                response.choices[0].message.reasoning_content  # type: ignore[attr-defined]
            )

        if hasattr(response, "citations"):
            rtn.generations[0].message.additional_kwargs["citations"] = (
                response.citations
            )

        # Unlike OpenAI, xAI reports reasoning tokens < completion tokens. So we assume
        # they are not counted in output tokens, and we add them here.
        if (
            (not self._use_responses_api({}))
            and (usage_metadata := rtn.generations[0].message.usage_metadata)  # type: ignore[attr-defined]
            and (
                reasoning_tokens := usage_metadata.get("output_token_details", {}).get(
                    "reasoning"
                )
            )
        ):
            rtn.generations[0].message.usage_metadata["output_tokens"] += (  # type: ignore[attr-defined]
                reasoning_tokens
            )
            # Keep the documented UsageMetadata invariant
            # total_tokens == input_tokens + output_tokens (gh #39634).
            usage_metadata["total_tokens"] = (
                usage_metadata["input_tokens"] + usage_metadata["output_tokens"]
            )

        return rtn

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk,
            default_chunk_class,
            base_generation_info,
        )

        if generation_chunk:
            generation_chunk.message.response_metadata["model_provider"] = "xai"

        if (choices := chunk.get("choices")) and generation_chunk:
            top = choices[0]
            if isinstance(generation_chunk.message, AIMessageChunk) and (
                reasoning_content := top.get("delta", {}).get("reasoning_content")
            ):
                generation_chunk.message.additional_kwargs["reasoning_content"] = (
                    reasoning_content
                )

        if (
            (citations := chunk.get("citations"))
            and generation_chunk
            and isinstance(generation_chunk.message, AIMessageChunk)
            and not chunk.get("usage")  # citations are repeated in final usage chunk
        ):
            generation_chunk.message.additional_kwargs["citations"] = citations

        # Unlike OpenAI, xAI reports reasoning tokens < completion tokens. So we assume
        # they are not counted in output tokens, and we add them here.
        if (
            generation_chunk
            and (not self._use_responses_api({}))
            and (usage_metadata := generation_chunk.message.usage_metadata)  # type: ignore[attr-defined]
            and (
                reasoning_tokens := usage_metadata.get("output_token_details", {}).get(
                    "reasoning"
                )
            )
        ):
            generation_chunk.message.usage_metadata["output_tokens"] += reasoning_tokens  # type: ignore[attr-defined]
            # Keep the documented UsageMetadata invariant
            # total_tokens == input_tokens + output_tokens (gh #39634).
            usage_metadata["total_tokens"] = (
                usage_metadata["input_tokens"] + usage_metadata["output_tokens"]
            )
        return generation_chunk

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass | None = None,
        *,
        method: Literal[
            "function_calling", "json_mode", "json_schema"
        ] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, _DictOrPydantic]:
        """Model wrapper that returns outputs formatted to match the given schema.

        Args:
            schema: The output schema. Can be passed in as:

                - An OpenAI function/tool schema,
                - A JSON Schema,
                - A `TypedDict` class,
                - Or a Pydantic class.

                If `schema` is a Pydantic class then the model output will be a
                Pydantic instance of that class, and the model-generated fields will be
                validated by the Pydantic class. Otherwise the model output will be a
                dict and will not be validated.

                See `langchain_core.utils.function_calling.convert_to_openai_tool` for
                more on how to properly specify types and descriptions of schema fields
                when specifying a Pydantic or `TypedDict` class.

            method: The method for steering model generation, one of:

                - `'function_calling'`:
                    Uses xAI's [tool-calling features](https://docs.x.ai/docs/guides/function-calling).
                - `'json_schema'`:
                    Uses xAI's [structured output feature](https://docs.x.ai/docs/guides/structured-outputs).
                - `'json_mode'`:
                    Uses xAI's JSON mode feature.

            include_raw:
                If `False` then only the parsed structured output is returned.

                If an error occurs during model output parsing it will be raised.

                If `True` then both the raw model response (a `BaseMessage`) and the
                parsed model response will be returned.

                If an error occurs during output parsing it will be caught and returned
                as well.

                The final output is always a `dict` with keys `'raw'`, `'parsed'`, and
                `'parsing_error'`.
            strict:
                - `True`:
                    Model output is guaranteed to exactly match the schema.
                    The input schema will also be validated according to the [supported schemas](https://docs.x.ai/docs/guides/structured-outputs).
                - `False`:
                    Input schema will not be validated and model output will not be
                    validated.
                - `None`:
                    `strict` argument will not be passed to the model.

            kwargs: Additional keyword args aren't supported.

        Returns:
            A `Runnable` that takes same inputs as a
                `langchain_core.language_models.chat.BaseChatModel`. If `include_raw` is
                `False` and `schema` is a Pydantic class, `Runnable` outputs an instance
                of `schema` (i.e., a Pydantic object). Otherwise, if `include_raw` is
                `False` then `Runnable` outputs a `dict`.

                If `include_raw` is `True`, then `Runnable` outputs a `dict` with keys:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: `None` if there was a parsing error, otherwise the type
                    depends on the `schema` as described above.
                - `'parsing_error'`: `BaseException | None`
        """
        # Some applications require that incompatible parameters (e.g., unsupported
        # methods) be handled.
        if method == "function_calling" and strict:
            strict = None
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )


ChatGrok = ChatXAI
"""Alias of `ChatXAI`."""
