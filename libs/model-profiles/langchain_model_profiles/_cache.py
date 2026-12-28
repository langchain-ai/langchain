"""Validate the experimental `cache` field defensively against schema drift."""

import re
import warnings
from typing import Any, Literal


def _valid_cache_option(key: str, value: object) -> bool:
    """Validate known cache details without coercing malformed provider data."""
    if key in {"min_tokens", "max_breakpoints"}:
        return type(value) is int and value >= (1 if key == "max_breakpoints" else 0)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return False
    if key == "ttl":
        return all(re.fullmatch(r"\d+(ms|s|m|h|d)", item) for item in value)
    return key == "targets"


def _normalize_cache_options(
    mechanism: str, options: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Keep valid details of a supported cache mechanism."""
    allowed = {"ttl", "min_tokens"}
    if mechanism == "explicit":
        allowed |= {"targets", "max_breakpoints"}
    details = {}
    ignored = []
    for key, value in options.items():
        if key in allowed and _valid_cache_option(key, value):
            details[key] = value
        else:
            ignored.append(f"cache.{mechanism}.{key}")
    return details, ignored


def _normalize_cache(
    cache: object, *, model_id: str
) -> dict[str, Any] | Literal[False] | None:
    """Omit invalid cache details with a warning, preserving unknown support."""
    if cache is None or cache is False:
        return cache
    normalized: dict[str, Any] = {}
    ignored: list[str] = []
    if not isinstance(cache, dict):
        ignored.append("cache")
    else:
        for mechanism, options in cache.items():
            if mechanism not in {"implicit", "explicit"}:
                ignored.append(f"cache.{mechanism}")
            elif isinstance(options, bool):
                normalized[mechanism] = options
            elif isinstance(options, dict):
                details, rejected = _normalize_cache_options(mechanism, options)
                normalized[mechanism] = details
                ignored.extend(rejected)
            else:
                ignored.append(f"cache.{mechanism}")
    if ignored:
        warnings.warn(
            f"Ignoring invalid or unknown cache metadata for {model_id}: "
            f"{', '.join(ignored)}",
            stacklevel=2,
        )
    return normalized or None
