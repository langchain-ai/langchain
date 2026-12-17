from __future__ import annotations

from typing import Any


def merge_dicts(left: dict[str, Any], *others: dict[str, Any]) -> dict[str, Any]:
    r"""Merge dictionaries.

    Merge many dicts, handling specific scenarios where a key exists in both
    dictionaries but has a value of `None` in `'left'`. In such cases, the method uses
    the value from `'right'` for that key in the merged dictionary.

    Args:
        left: The first dictionary to merge.
        others: The other dictionaries to merge.

    Returns:
        The merged dictionary.

    Raises:
        TypeError: If the key exists in both dictionaries but has a different type.
        TypeError: If the value has an unsupported type.

    Example:
        If `left = {"function_call": {"arguments": None}}` and
        `right = {"function_call": {"arguments": "{\n"}}`, then, after merging, for the
        key `'function_call'`, the value from `'right'` is used, resulting in
        `merged = {"function_call": {"arguments": "{\n"}}`.
    """
    merged = left.copy()
    for right in others:
        for right_k, right_v in right.items():
            if right_k not in merged or (
                right_v is not None and merged[right_k] is None
            ):
                merged[right_k] = right_v
            elif right_v is None:
                continue
            elif type(merged[right_k]) is not type(right_v):
                msg = (
                    f'additional_kwargs["{right_k}"] already exists in this message,'
                    " but with a different type."
                )
                raise TypeError(msg)
            elif isinstance(merged[right_k], str):
                # TODO: Add below special handling for 'type' key in 0.3 and remove
                # merge_lists 'type' logic.
                #
                # if right_k == "type":
                #     if merged[right_k] == right_v:
                #         continue
                #     else:
                #         raise ValueError(
                #             "Unable to merge. Two different values seen for special "
                #             f"key 'type': {merged[right_k]} and {right_v}. 'type' "
                #             "should either occur once or have the same value across "
                #             "all dicts."
                #         )
                if (right_k == "index" and merged[right_k].startswith("lc_")) or (
                    right_k in {"id", "output_version", "model_provider"}
                    and merged[right_k] == right_v
                ):
                    continue
                merged[right_k] += right_v
            elif isinstance(merged[right_k], dict):
                merged[right_k] = merge_dicts(merged[right_k], right_v)
            elif isinstance(merged[right_k], list):
                merged[right_k] = merge_lists(merged[right_k], right_v)
            elif merged[right_k] == right_v:
                continue
            elif isinstance(merged[right_k], bool):
                # `bool` is a subclass of `int`, so without this check differing
                # booleans would fall into the int branch below and get summed,
                # silently turning e.g. `True + False` into the int `1`.
                msg = (
                    f"Additional kwargs key {right_k} already exists in left dict and "
                    f"value has unsupported type {type(merged[right_k])}."
                )
                raise TypeError(msg)
            elif isinstance(merged[right_k], int):
                # Preserve identification and temporal fields using last-wins strategy
                # instead of summing:
                # - index: identifies which tool call a chunk belongs to
                # - created/timestamp: temporal values that shouldn't be accumulated
                if right_k in {"index", "created", "timestamp"}:
                    merged[right_k] = right_v
                else:
                    merged[right_k] += right_v
            else:
                msg = (
                    f"Additional kwargs key {right_k} already exists in left dict and "
                    f"value has unsupported type {type(merged[right_k])}."
                )
                raise TypeError(msg)
    return merged


def merge_lists(left: list[Any] | None, *others: list[Any] | None) -> list[Any] | None:
    """Add many lists, handling `None`.

    Args:
        left: The first list to merge.
        others: The other lists to merge.

    Returns:
        The merged list.
    """
    merged = left.copy() if left is not None else None
    # Built on the first indexed item, so lists without one never pay for it.
    targets: _MergeTargets | None = None
    for other in others:
        if other is None:
            continue
        if merged is None:
            merged = other.copy()
            continue
        for e in other:
            if _has_mergeable_index(e):
                if targets is None:
                    targets = _MergeTargets(merged)
                to_merge = targets.find(merged, e)
                if to_merge is not None:
                    merged[to_merge] = merge_dicts(
                        merged[to_merge], _merge_payload(merged[to_merge], e)
                    )
                    continue
            merged.append(e)
            if targets is not None:
                targets.add(len(merged) - 1, e)
    return merged


def _has_mergeable_index(e: Any) -> bool:
    """Whether `merge_lists` merges `e` into an earlier item with the same index."""
    return (
        isinstance(e, dict)
        and "index" in e
        and (
            isinstance(e["index"], int)
            or (isinstance(e["index"], str) and e["index"].startswith("lc_"))
        )
    )


def _is_merge_target(e_left: Any, e: dict[str, Any]) -> bool:
    """Whether `e` merges into `e_left`: same index, and IDs not inconsistent."""
    return (
        isinstance(e_left, dict)
        and "index" in e_left
        and e_left["index"] == e["index"]
        and (
            e_left.get("id") in {None, ""}
            or e.get("id") in {None, ""}
            or e_left.get("id") == e.get("id")
        )
    )


def _merge_payload(e_left: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
    """The dict to merge into `e_left` in place of `e`."""
    # TODO: Remove this once merge_dict is updated with special
    # handling for 'type'.
    if (left_type := e_left.get("type")) and (
        e.get("type") == "non_standard" and "value" in e
    ):
        if left_type != "non_standard":
            # standard + non_standard
            return {"extras": {k: v for k, v in e["value"].items() if k != "type"}}
        # non_standard + non_standard
        new_e: dict[str, Any] = {
            "value": {k: v for k, v in e["value"].items() if k != "type"}
        }
        if "index" in e:
            new_e["index"] = e["index"]
        return new_e
    return {k: v for k, v in e.items() if k != "type"} if "type" in e else e


class _MergeTargets:
    """Positions of the items in a list that have an `index`, grouped by index.

    Finds the item `merge_lists` merges into without scanning the whole list, so
    merging K indexed items (for example, K parallel tool call chunks) is linear
    in K rather than quadratic.

    Positions are kept in ascending order, so the first match in a group is the
    first match in the list. A merge never changes an item's index, so groups
    only grow as items are appended.
    """

    def __init__(self, items: list[Any]) -> None:
        self._groups: dict[Any, list[int]] = {}
        self._has_unhashable_index = False
        for position, item in enumerate(items):
            self.add(position, item)

    def add(self, position: int, item: Any) -> None:
        """Record the item appended at `position`."""
        if self._has_unhashable_index or not (
            isinstance(item, dict) and "index" in item
        ):
            return
        try:
            self._groups.setdefault(item["index"], []).append(position)
        except TypeError:
            self._has_unhashable_index = True

    def find(self, items: list[Any], e: dict[str, Any]) -> int | None:
        """Use the original scan if either side has an unhashable index."""
        positions: range | list[int] | tuple[()]
        if self._has_unhashable_index:
            positions = range(len(items))
        else:
            try:
                positions = self._groups.get(e["index"], ())
            except TypeError:
                positions = range(len(items))
        first = None
        for position in positions:
            if _is_merge_target(items[position], e) and first is None:
                first = position
        return first


def merge_obj(left: Any, right: Any) -> Any:
    """Merge two objects.

    It handles specific scenarios where a key exists in both dictionaries but has a
    value of `None` in `'left'`. In such cases, the method uses the value from `'right'`
    for that key in the merged dictionary.

    Args:
        left: The first object to merge.
        right: The other object to merge.

    Returns:
        The merged object.

    Raises:
        TypeError: If the key exists in both dictionaries but has a different type.
        ValueError: If the two objects cannot be merged.
    """
    if left is None or right is None:
        return left if left is not None else right
    if type(left) is not type(right):
        msg = (
            f"left and right are of different types. Left type:  {type(left)}. Right "
            f"type: {type(right)}."
        )
        raise TypeError(msg)
    if isinstance(left, str):
        return left + right
    if isinstance(left, dict):
        return merge_dicts(left, right)
    if isinstance(left, list):
        return merge_lists(left, right)
    if left == right:
        return left
    msg = (
        f"Unable to merge {left=} and {right=}. Both must be of type str, dict, or "
        f"list, or else be two equal objects."
    )
    raise ValueError(msg)
