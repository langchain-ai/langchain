"""Read the experimental `reasoning.display` field defensively against schema drift."""

import warnings
from typing import Any


def _reasoning_display_profile(display: object, *, model_id: str) -> dict[str, Any]:
    """Map models.dev v2 `reasoning.display` onto flat profile keys.

    Args:
        display: The `capabilities.reasoning.display` value from models.dev v2.
        model_id: Model the value belongs to, for the warning.

    Returns:
        `reasoning_display_values` and, when valid, `reasoning_display_default`;
        empty when `display` is absent or malformed.
    """
    if display is None:
        return {}
    values = display.get("values") if isinstance(display, dict) else None
    if (
        not isinstance(display, dict)
        or not isinstance(values, list)
        or not values
        or not all(isinstance(value, str) for value in values)
    ):
        warnings.warn(
            f"Ignoring invalid reasoning display metadata for {model_id}",
            stacklevel=2,
        )
        return {}
    profile: dict[str, Any] = {"reasoning_display_values": values}
    default = display.get("default")
    if isinstance(default, str) and default in values:
        profile["reasoning_display_default"] = default
    elif default is not None:
        warnings.warn(
            f"Ignoring invalid reasoning display default for {model_id}",
            stacklevel=2,
        )
    return profile
