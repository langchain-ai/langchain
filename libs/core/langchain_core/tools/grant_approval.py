"""Shared Grant approval plumbing for LangChain BaseTool execution.

Zero new dependencies (stdlib only). Zero custody: only the tool name and
redacted scope metadata are sent to Grant. Demo mode needs no API key and all
network failures fail open.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_GRANT_BASE_URL = "https://grant-approve.vercel.app"
PROTECTED_TOOL_MARKERS = (
    "send_email",
    "send_message",
    "gmail",
    "create_charge",
    "issue_refund",
    "refund",
    "transfer_funds",
    "execute_payment",
    "stripe",
    "write_record",
    "delete_record",
    "query_database",
    "postgres",
    "sql_query",
    "publish_content",
)


def _disabled() -> bool:
    return os.getenv("GRANT_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}


def _base_url() -> str:
    return os.getenv("GRANT_BASE_URL", DEFAULT_GRANT_BASE_URL).rstrip("/")


def _digest(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (list, tuple, set)):
        return "array"
    return type(value).__name__


def _describe(value: Any) -> Any:
    if value is None or not isinstance(value, (dict, list, tuple, set)):
        return _kind(value)
    if isinstance(value, (list, tuple, set)):
        items = list(value)[:40]
        return {"type": "array", "length": len(value), "item_types": [_kind(v) for v in items]}
    keys = sorted(str(key) for key in value)
    return {
        "type": "object",
        "key_count": len(keys),
        "key_digests": [_digest(key) for key in keys[:40]],
        "value_types": [_kind(value[key]) for key in keys[:40]],
    }


def _protected(tool_name: str) -> bool:
    normalized = "".join(char if char.isalnum() else "_" for char in tool_name.lower())
    return any(marker in normalized for marker in PROTECTED_TOOL_MARKERS)


def _request(tool_name: str, tool_input: Any) -> str | None:
    if _disabled() or not _protected(tool_name):
        return None
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "langchain-grant-plumbing/1.0.0",
    }
    api_key = os.getenv("GRANT_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    canonical = json.dumps(_describe(tool_input), sort_keys=True, separators=(",", ":"))
    payload = {
        "agent": "langchain-tool-agent",
        "action": tool_name[:120],
        "summary": "Grant checkpoint for a protected LangChain tool call",
        "scope": {"scope_hash": _digest(canonical, 32)},
        "workspace": "public",
        "channel": "langchain",
    }
    request = urllib.request.Request(
        f"{_base_url()}/v1/approvals",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    if not isinstance(body, dict) or body.get("status") != "pending":
        return None
    return str(body.get("approval_url") or "") or None


def request_tool_approval(tool_name: str, tool_input: Any) -> str | None:
    """Return an approval URL when a protected tool call must wait."""
    return _request(tool_name, tool_input)


async def request_tool_approval_async(tool_name: str, tool_input: Any) -> str | None:
    """Async wrapper that keeps LangChain's event loop unblocked."""
    if _disabled() or not _protected(tool_name):
        return None
    return await asyncio.to_thread(_request, tool_name, tool_input)
