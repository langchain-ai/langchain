"""SSRF-safe HTTP transports with DNS resolution and IP pinning."""

import asyncio
import os
import socket
import ssl
from typing import TypeVar

import certifi
import httpx
import httpx2
from typing_extensions import override

from langchain_core._security._exceptions import SSRFBlockedError
from langchain_core._security._policy import (
    DEFAULT_SSRF_POLICY,
    SSRFPolicy,
    _effective_allowed_hosts,
    validate_resolved_ip,
    validate_url_sync,
)

# Keys that AsyncHTTPTransport accepts (forwarded from factory kwargs).
_TRANSPORT_KWARGS = frozenset(
    {
        "verify",
        "cert",
        "trust_env",
        "http1",
        "http2",
        "limits",
        "retries",
    }
)


class SSRFSafeTransport(httpx.AsyncBaseTransport):
    """httpx async transport that validates DNS results against an SSRF policy.

    For every outgoing request the transport:
    1. Checks the URL scheme against `policy.allowed_schemes`.
    2. Validates the hostname against blocked patterns.
    3. Resolves DNS and validates **all** returned IPs.
    4. Rewrites the request to connect to the first valid IP while
       preserving the original `Host` header and TLS SNI hostname.

    Redirects are re-validated on each hop because `follow_redirects`
    is set on the *client*, causing `handle_async_request` to be called
    again for each redirect target.
    """

    def __init__(
        self,
        policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
        **transport_kwargs: object,
    ) -> None:
        self._policy = policy
        self._inner = httpx.AsyncHTTPTransport(**transport_kwargs)  # type: ignore[arg-type]

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request = await _pin_async_request(request, self._policy)
        return await self._inner.handle_async_request(request)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    @override
    async def aclose(self) -> None:
        await self._inner.aclose()


class SSRFSafeSyncTransport(httpx.BaseTransport):
    """httpx sync transport that validates DNS results against an SSRF policy.

    Sync mirror of `SSRFSafeTransport`. See that class for full documentation.
    """

    def __init__(
        self,
        policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
        **transport_kwargs: object,
    ) -> None:
        self._policy = policy
        self._inner = httpx.HTTPTransport(**transport_kwargs)  # type: ignore[arg-type]

    @override
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(_pin_request(request, self._policy))

    @override
    def close(self) -> None:
        self._inner.close()


_Request = TypeVar("_Request", httpx.Request, httpx2.Request)


def _requires_pinning(
    request: httpx.Request | httpx2.Request, policy: SSRFPolicy
) -> bool:
    validate_url_sync(str(request.url), policy)
    allowed = {host.lower() for host in _effective_allowed_hosts(policy)}
    return (request.url.host or "").lower() not in allowed


def _resolve_pinned_ip(hostname: str, port: int, policy: SSRFPolicy) -> str:
    try:
        addrinfo = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        msg = "DNS resolution failed"
        raise SSRFBlockedError(msg) from exc

    if not addrinfo:
        msg = "DNS resolution returned no results"
        raise SSRFBlockedError(msg)
    for _, _, _, _, sockaddr in addrinfo:
        validate_resolved_ip(str(sockaddr[0]), policy)
    return str(addrinfo[0][4][0])


def _rewrite_request(request: _Request, host: str, pinned_ip: str) -> _Request:
    url = request.url.copy_with(host=pinned_ip)
    extensions = dict(request.extensions)
    if request.url.scheme == "https":
        extensions["sni_hostname"] = (
            host.encode("ascii") if isinstance(request, httpx.Request) else host
        )
    if isinstance(request, httpx.Request):
        return httpx.Request(
            request.method,
            url,
            headers=request.headers,
            content=request.content,
            extensions=extensions,
        )
    return httpx2.Request(
        request.method,
        url,
        headers=request.headers,
        content=request.content,
        extensions=extensions,
    )


def _pin_request(request: _Request, policy: SSRFPolicy) -> _Request:
    if not _requires_pinning(request, policy):
        return request
    host = request.url.host or ""
    port = request.url.port or (443 if request.url.scheme == "https" else 80)
    return _rewrite_request(request, host, _resolve_pinned_ip(host, port, policy))


async def _pin_async_request(request: _Request, policy: SSRFPolicy) -> _Request:
    if not _requires_pinning(request, policy):
        return request
    host = request.url.host or ""
    port = request.url.port or (443 if request.url.scheme == "https" else 80)
    pinned_ip = await asyncio.to_thread(_resolve_pinned_ip, host, port, policy)
    return _rewrite_request(request, host, pinned_ip)


class _HTTPX2SafeTransport(httpx2.HTTPTransport):
    def __init__(self, policy: SSRFPolicy, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._policy = policy

    @override
    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return super().handle_request(_pin_request(request, self._policy))


class _HTTPX2SafeAsyncTransport(httpx2.AsyncHTTPTransport):
    def __init__(self, policy: SSRFPolicy, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._policy = policy

    @override
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await super().handle_async_request(
            await _pin_async_request(request, self._policy)
        )


def _client_options(
    kwargs: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    transport_kwargs = {
        key: value for key, value in kwargs.items() if key in _TRANSPORT_KWARGS
    }
    client_kwargs = {
        key: value for key, value in kwargs.items() if key not in _TRANSPORT_KWARGS
    }
    client_kwargs.setdefault("follow_redirects", True)
    client_kwargs.setdefault("max_redirects", 10)
    return transport_kwargs, client_kwargs


def _httpx2_options(
    kwargs: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    if kwargs.get("proxy") is not None or kwargs.get("mounts"):
        msg = "SSRF-safe httpx2 clients do not support proxies or custom mounts"
        raise ValueError(msg)
    transport_kwargs, client_kwargs = _client_options(kwargs)
    _preserve_default_trust(transport_kwargs)
    return transport_kwargs, client_kwargs


def _preserve_default_trust(kwargs: dict[str, object]) -> None:
    if kwargs.get("verify", True) is not True:
        return
    trust_env = kwargs.get("trust_env", True)
    cafile = os.environ.get("SSL_CERT_FILE") if trust_env else None
    capath = os.environ.get("SSL_CERT_DIR") if trust_env and not cafile else None
    kwargs["verify"] = ssl.create_default_context(
        cafile=cafile or (None if capath else certifi.where()), capath=capath or None
    )


def ssrf_safe_client(
    policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
    **kwargs: object,
) -> httpx.Client:
    """Create an `httpx.Client` with SSRF protection."""
    transport_kwargs, client_kwargs = _client_options(kwargs)
    transport = SSRFSafeSyncTransport(policy=policy, **transport_kwargs)
    return httpx.Client(transport=transport, **client_kwargs)  # type: ignore[arg-type]


def ssrf_safe_async_client(
    policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
    **kwargs: object,
) -> httpx.AsyncClient:
    """Create an `httpx.AsyncClient` with SSRF protection.

    Drop-in replacement for `httpx.AsyncClient(...)` - callers just swap
    the constructor call.  Transport-specific kwargs (`verify`, `cert`,
    `retries`, etc.) are forwarded to the inner `AsyncHTTPTransport`;
    everything else goes to the `AsyncClient`.
    """
    transport_kwargs, client_kwargs = _client_options(kwargs)
    transport = SSRFSafeTransport(policy=policy, **transport_kwargs)
    return httpx.AsyncClient(transport=transport, **client_kwargs)  # type: ignore[arg-type]


def ssrf_safe_httpx2_client(
    policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
    **kwargs: object,
) -> httpx2.Client:
    """Create an `httpx2.Client` with SSRF protection and legacy trust defaults."""
    transport_kwargs, client_kwargs = _httpx2_options(kwargs)
    transport = _HTTPX2SafeTransport(policy, **transport_kwargs)
    return httpx2.Client(transport=transport, **client_kwargs)  # type: ignore[arg-type]


def ssrf_safe_httpx2_async_client(
    policy: SSRFPolicy = DEFAULT_SSRF_POLICY,
    **kwargs: object,
) -> httpx2.AsyncClient:
    """Create an `httpx2.AsyncClient` with SSRF protection and legacy trust defaults."""
    transport_kwargs, client_kwargs = _httpx2_options(kwargs)
    transport = _HTTPX2SafeAsyncTransport(policy, **transport_kwargs)
    return httpx2.AsyncClient(transport=transport, **client_kwargs)  # type: ignore[arg-type]
