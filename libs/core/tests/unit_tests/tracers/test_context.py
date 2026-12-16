import threading
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

import pytest

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import CallbackManager
from langchain_core.tracers.context import (
    _configure_hooks,
    register_configure_hook,
    unregister_configure_hook,
)


class _Handler(BaseCallbackHandler):
    pass


@pytest.fixture
def hook_var() -> Iterator[ContextVar[_Handler | None]]:
    var: ContextVar[_Handler | None] = ContextVar("test_hook_var", default=None)
    yield var
    unregister_configure_hook(var)


def _entries_for(var: ContextVar[Any]) -> list[Any]:
    return [hook for hook in _configure_hooks if hook[0] is var]


def test_register_configure_hook_deduplicates_identical_registrations(
    hook_var: ContextVar[_Handler | None],
) -> None:
    register_configure_hook(hook_var, inheritable=True)
    register_configure_hook(hook_var, inheritable=True)

    assert _entries_for(hook_var) == [(hook_var, True, None, None)]


def test_register_configure_hook_keeps_distinct_registrations(
    hook_var: ContextVar[_Handler | None],
) -> None:
    register_configure_hook(hook_var, inheritable=True)
    register_configure_hook(hook_var, inheritable=False)

    assert len(_entries_for(hook_var)) == 2


def test_register_configure_hook_distinguishes_vars_with_same_name(
    hook_var: ContextVar[_Handler | None],
) -> None:
    same_name: ContextVar[_Handler | None] = ContextVar(hook_var.name, default=None)
    register_configure_hook(hook_var, inheritable=True)
    register_configure_hook(same_name, inheritable=True)
    try:
        assert len(_entries_for(hook_var)) == 1
        assert len(_entries_for(same_name)) == 1
    finally:
        unregister_configure_hook(same_name)


def test_unregister_configure_hook_stops_attaching_handler(
    hook_var: ContextVar[_Handler | None],
) -> None:
    handler = _Handler()
    register_configure_hook(hook_var, inheritable=True)
    token = hook_var.set(handler)
    try:
        assert handler in CallbackManager.configure().handlers

        unregister_configure_hook(hook_var)

        assert _entries_for(hook_var) == []
        assert handler not in CallbackManager.configure().handlers
    finally:
        hook_var.reset(token)


def test_unregister_configure_hook_removes_all_registrations_for_var(
    hook_var: ContextVar[_Handler | None],
) -> None:
    register_configure_hook(hook_var, inheritable=True)
    register_configure_hook(hook_var, inheritable=False)

    unregister_configure_hook(hook_var)

    assert _entries_for(hook_var) == []


def test_unregister_configure_hook_unknown_var_is_noop(
    hook_var: ContextVar[_Handler | None],
) -> None:
    hooks_before = list(_configure_hooks)

    unregister_configure_hook(hook_var)

    assert _configure_hooks == hooks_before


def test_configure_hooks_list_is_mutated_in_place(
    hook_var: ContextVar[_Handler | None],
) -> None:
    """Modules that imported `_configure_hooks` must keep seeing updates."""
    hooks_list = _configure_hooks
    register_configure_hook(hook_var, inheritable=True)
    unregister_configure_hook(hook_var)

    from langchain_core.tracers import context  # noqa: PLC0415

    assert context._configure_hooks is hooks_list


def test_concurrent_register_unregister_while_configuring() -> None:
    """Configuring managers must stay safe while hooks change on other threads."""
    stable_var: ContextVar[_Handler | None] = ContextVar("stable", default=None)
    stable_handler = _Handler()
    register_configure_hook(stable_var, inheritable=True)
    token = stable_var.set(stable_handler)
    churn_vars: list[ContextVar[_Handler | None]] = [
        ContextVar(f"churn_{i}", default=None) for i in range(20)
    ]
    errors: list[BaseException] = []

    def churn() -> None:
        try:
            for _ in range(50):
                for var in churn_vars:
                    register_configure_hook(var, inheritable=True)
                for var in churn_vars:
                    unregister_configure_hook(var)
        except BaseException as e:  # pragma: no cover - only on failure
            errors.append(e)

    workers = [threading.Thread(target=churn) for _ in range(4)]
    try:
        for worker in workers:
            worker.start()
        for _ in range(200):
            assert stable_handler in CallbackManager.configure().handlers
    finally:
        for worker in workers:
            worker.join()
        stable_var.reset(token)
        unregister_configure_hook(stable_var)

    assert errors == []
    for var in churn_vars:
        assert _entries_for(var) == []
