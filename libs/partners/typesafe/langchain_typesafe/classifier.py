"""LangChain runnable for TypeSafe classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import httpx2
from langchain_core.decisions import BaseDecisionModel, Box
from langchain_core.utils import from_env, secret_from_env
from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    SecretStr,
    field_validator,
    model_validator,
)
from typing_extensions import override

from langchain_typesafe._assets import ImageAssets
from langchain_typesafe._state import serialize_state
from langchain_typesafe._version import __version__
from langchain_typesafe.client import (
    TypeSafeAPIConnectionError,
    TypeSafeAPITimeoutError,
    parse_response,
)

if TYPE_CHECKING:
    from langchain_typesafe.types import ClassifierResponse, Question, State

_DEFAULT_BASE_URL = "https://api.typesafe.ai"
_DEFAULT_MODEL = "jev-latest"
_DEFAULT_TIMEOUT = 30.0
_LS_PROVIDER = "typesafe"


class TypeSafeClassifier(BaseDecisionModel):
    """Classify JSON-compatible state with TypeSafe.

    `TypeSafeClassifier` is a LangChain decision model for asking one or more typed
    questions about text, images, or structured state. A single request can combine
    binary `Noul` judgments, categorical `Choice` classifications, ordinal `Score`
    evaluations, and `Box` localizations. The response preserves probabilities,
    confidence, and token usage so application code can decide whether to act, route,
    or request human review.

    After configuration is validated, the classifier creates both synchronous and
    asynchronous `httpx2` clients. Supply `client` and/or `async_client` to reuse
    clients configured by your application, including custom transports for testing,
    or network policy enforcement. Injected clients are used as-is; `timeout` only
    configures clients created by this class.

    The classifier does not add separate client lifecycle methods. Keep classifier
    instances long-lived to benefit from connection pooling. Applications that require
    deterministic cleanup can close `classifier.client` and `classifier.async_client`
    directly, following the corresponding `httpx2` sync and async client interfaces.

    Native TypeSafe state may be a string, JSON object, or JSON array. LangChain
    `BaseMessage` objects and message sequences can appear at the root or anywhere
    inside JSON objects and arrays. They are converted to role/content JSON before the
    request is sent. Message IDs are omitted, while system, user, assistant, and tool
    roles are preserved.

    LangChain image content blocks with base64 data or a base64 `data:` URL, in state
    or in question instructions and criteria, are sent as TypeSafe image assets. PNG
    and JPEG images are supported. Images are not downloaded from other URLs.

    Images, `Box` questions, and long context are TypeSafe "danger zone" features.
    Turn them on with `danger_zone_images` and `danger_zone_long_context`.

    `Choice` and `Score` confidence describes how concentrated the probability
    distribution is; it is not the selected label's probability.

    Requests raise `TypeSafeAPIError` subclasses for unsuccessful HTTP responses,
    `TypeSafeAPIConnectionError` or `TypeSafeAPITimeoutError` when no response is
    received, and `TypeSafeAPIResponseValidationError` for malformed responses.

    The API key is read from `TYPESAFE_API_KEY` when `api_key` is omitted. Explicit
    constructor values take precedence over environment configuration.

    Args:
        model: TypeSafe model used to answer invocation questions.
        api_key: TypeSafe API key. If omitted, reads `TYPESAFE_API_KEY`.
        base_url: Root URL for the TypeSafe API.
        timeout: Timeout, in seconds, applied to clients created by this class.
        client: Optional synchronous `httpx2.Client` used by `invoke`.
        async_client: Optional asynchronous `httpx2.AsyncClient` used by `ainvoke`.
        danger_zone_images: Allow images and `Box` questions.
        danger_zone_long_context: Allow TypeSafe's long context limits.

    Raises:
        ValueError: If credentials are unavailable or the timeout is not positive.

    ??? example "Classify state on several dimensions"

        Send questions that share the same state together. Each answer remains
        independently addressable through its question ID.

        ```python
        from langchain_typesafe import Choice, Noul, Score, TypeSafeClassifier

        classifier = TypeSafeClassifier()

        response = classifier.invoke(
            {
                "state": (
                    "Stripe has failed to connect for three days. "
                    "Please help immediately."
                ),
                "questions": {
                    "department": Choice(
                        instructions="Which team should handle this request?",
                        criteria={
                            "billing": "Payment or subscription issues.",
                            "technical": "Product bugs or integration failures.",
                        },
                    ),
                    "urgent": Noul(
                        instructions="Does this message require an urgent response?"
                    ),
                    "frustration": Score(
                        instructions="How frustrated does the customer appear?",
                        criteria=["Calm.", "Concerned but civil.", "Very angry."],
                    ),
                },
            }
        )
        print(response.choices["department"].choice)
        print(response.nouls["urgent"].noul)
        print(response.scores["frustration"].score)
        ```

    ??? example "Classify asynchronously"

        `ainvoke` uses the classifier's asynchronous HTTP client and returns the same
        `ClassifierResponse` type as `invoke`.

        ```python
        from langchain_typesafe import Noul, TypeSafeClassifier

        classifier = TypeSafeClassifier()

        response = await classifier.ainvoke(
            {
                "state": "Please refund the duplicate charge.",
                "questions": {
                    "refund_requested": Noul(
                        instructions="Does the customer request a refund?"
                    )
                },
            }
        )
        print(response.nouls["refund_requested"].noul)
        ```
    """

    model: str = Field(default=_DEFAULT_MODEL, min_length=1)
    """TypeSafe model name used for classification.

    The default, `jev-latest`, follows TypeSafe's latest compatible Jev release. Use a
    concrete model identifier when an application requires reproducible behavior across
    model updates. Leading and trailing whitespace is removed, and empty model names are
    rejected during initialization.
    """

    api_key: SecretStr | str = Field(
        default_factory=secret_from_env("TYPESAFE_API_KEY", default=""),
        exclude=True,
        repr=False,
    )
    """API key used to authenticate TypeSafe requests.

    If omitted, the key is read from the `TYPESAFE_API_KEY` environment variable when
    the classifier is initialized. An explicit constructor value takes precedence. The
    value is stored as `SecretStr` and excluded from model representation and
    serialization.

    ??? example "Specify with an environment variable"

        ```bash
        export TYPESAFE_API_KEY=...
        ```

        ```python
        from langchain_typesafe import Noul, TypeSafeClassifier

        classifier = TypeSafeClassifier()
        ```

    ??? example "Specify directly"

        ```python
        classifier = TypeSafeClassifier(api_key="...")
        ```
    """

    base_url: str = Field(
        default_factory=from_env("TYPESAFE_BASE_URL", default=_DEFAULT_BASE_URL)
    )
    """Root URL used for TypeSafe API requests.

    Resolution order:

    1. Explicit `base_url` supplied to `TypeSafeClassifier`.
    2. The `TYPESAFE_BASE_URL` environment variable.
    3. `https://api.typesafe.ai`.

    Requests are sent to `/v1/systemone` beneath this URL. Override it for a compatible
    gateway, test server, or private deployment. URL validation is delegated to
    `httpx2` when a request is made.
    """

    timeout: float = Field(default=_DEFAULT_TIMEOUT, gt=0)
    """Timeout in seconds for clients created by this classifier.

    This setting is passed to both `httpx2.Client` and `httpx2.AsyncClient` when their
    respective fields are omitted. It does not modify an injected client's timeout;
    configure custom clients directly when different sync and async policies are needed.
    """

    danger_zone_images: bool = False
    """Allow images and `Box` questions.

    TypeSafe serves these only to requests that send the
    `TypeSafe-Danger-Zone-Images: true` header. When `True`, every request sends it.
    When `False`, a request containing an image or a `Box` question raises
    `ValueError` before it is sent.

    !!! warning

        TypeSafe considers images and `Box` experimental: the request format, answers,
        and accuracy can change between releases.
    """

    danger_zone_long_context: bool = False
    """Allow TypeSafe's long context limits.

    When `True`, every request sends the `TypeSafe-Danger-Zone-Long-Context: true`
    header, which raises the per-request and per-question context limits. Accuracy
    degrades on long contexts, so keep state small where possible.
    """

    client: httpx2.Client | None = Field(default=None, exclude=True, repr=False)
    """Optional synchronous `httpx2.Client` used by `invoke` and `batch`.

    If omitted, the classifier creates a client using `timeout`. Supply a client to
    reuse connection pools or configure a custom transport, proxy, TLS policy, or test
    fixture. The injected client is used as-is and is not closed by the classifier; the
    caller retains responsibility for its lifecycle.

    This client is not used by `ainvoke` or `abatch`. Configure `async_client`
    separately when asynchronous calls also require custom HTTP behavior.
    """

    async_client: httpx2.AsyncClient | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )
    """Optional asynchronous `httpx2.AsyncClient` used by `ainvoke` and `abatch`.

    If omitted, the classifier creates an asynchronous client using `timeout`. Supply a
    client to reuse connection pools or configure a custom transport, proxy, TLS policy,
    or test fixture. The injected client is used as-is and is not closed by the
    classifier; the caller retains responsibility for its lifecycle.

    This client is not used by `invoke` or `batch`. Configure `client` separately when
    synchronous calls also require custom HTTP behavior.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        validate_default=True,
    )

    @field_validator("model")
    @classmethod
    def _validate_model(cls, model: str) -> str:
        model = model.strip()
        if not model:
            message = "TypeSafe model must not be empty."
            raise ValueError(message)
        return model

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, api_key: SecretStr | str) -> SecretStr:
        secret = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        if not secret.get_secret_value().strip():
            message = (
                "TypeSafe API key is required. Pass `api_key` or set "
                "`TYPESAFE_API_KEY`."
            )
            raise ValueError(message)
        return secret

    @model_validator(mode="after")
    def _build_clients(self) -> Self:
        """Create missing sync and async clients after configuration is validated."""
        if self.client is None:
            self.client = httpx2.Client(timeout=self.timeout)
        if self.async_client is None:
            self.async_client = httpx2.AsyncClient(timeout=self.timeout)
        return self

    @classmethod
    @override
    def is_lc_serializable(cls) -> bool:
        return True

    @classmethod
    @override
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain", "classifiers", "typesafe"]

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map the API-key field to its environment variable for serialization."""
        return {"api_key": "TYPESAFE_API_KEY"}

    @property
    @override
    def _provider(self) -> str:
        return _LS_PROVIDER

    @override
    def _classify(
        self, state: State, questions: dict[str, Question]
    ) -> ClassifierResponse:
        payload = self._payload(state, questions)
        if self.client is None:  # pragma: no cover - guaranteed by model validation
            message = "Synchronous TypeSafe client was not initialized."
            raise TypeSafeAPIConnectionError(message)
        try:
            response = self.client.post(
                self._endpoint,
                json=payload,
                headers=self._request_headers,
            )
        except httpx2.TimeoutException as error:
            raise TypeSafeAPITimeoutError(self.client.timeout) from error
        except httpx2.HTTPError as error:
            message = "Unable to connect to the TypeSafe API."
            raise TypeSafeAPIConnectionError(message) from error
        return parse_response(response)

    @override
    async def _aclassify(
        self, state: State, questions: dict[str, Question]
    ) -> ClassifierResponse:
        payload = self._payload(state, questions)
        if self.async_client is None:  # pragma: no cover - guaranteed by validation
            message = "Asynchronous TypeSafe client was not initialized."
            raise TypeSafeAPIConnectionError(message)
        try:
            response = await self.async_client.post(
                self._endpoint,
                json=payload,
                headers=self._request_headers,
            )
        except httpx2.TimeoutException as error:
            raise TypeSafeAPITimeoutError(self.async_client.timeout) from error
        except httpx2.HTTPError as error:
            message = "Unable to connect to the TypeSafe API."
            raise TypeSafeAPIConnectionError(message) from error
        return parse_response(response)

    @property
    def _endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/systemone"

    @property
    def _request_headers(self) -> dict[str, str]:
        api_key = (
            self.api_key.get_secret_value()
            if isinstance(self.api_key, SecretStr)
            else self.api_key
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"langchain-typesafe/{__version__}",
        }
        if self.danger_zone_images:
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        if self.danger_zone_long_context:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        return headers

    def _payload(
        self, state: State, questions: dict[str, Question]
    ) -> dict[str, JsonValue]:
        images = ImageAssets()
        payload: dict[str, JsonValue] = {
            "state": images.replace(serialize_state(state)),
            "model": self.model,
            "questions": {
                name: images.replace(
                    question.model_dump(mode="json", exclude_none=True)
                )
                for name, question in questions.items()
            },
        }
        uses_images = bool(images.assets) or any(
            isinstance(question, Box) for question in questions.values()
        )
        if uses_images and not self.danger_zone_images:
            msg = (
                "Images and `Box` questions are TypeSafe danger zone features. Set "
                "`danger_zone_images=True` on `TypeSafeClassifier` to use them."
            )
            raise ValueError(msg)
        if images.assets:
            payload["assets"] = dict(images.assets)
        return payload


__all__ = ["TypeSafeClassifier"]
