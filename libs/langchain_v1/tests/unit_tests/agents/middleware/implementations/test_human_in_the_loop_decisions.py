"""Tests for HumanInTheLoopMiddleware recording decisions in machine-readable form.

Covers langchain-ai/langchain #41569: a human decision on a tool call was
saved only as unstructured text (a notice prepended to the ToolMessage, or
an interrupt resume payload). It is now also recorded as
`ToolMessage.response_metadata["human_decision"]` in both batched and
per-call mode.

These are unit tests for the record/stamp helpers; an end-to-end test (a
real agent run asserting the stamp on the result message in both modes)
should be added alongside the middleware's existing integration tests.
"""

from types import SimpleNamespace

from langchain.agents.middleware.human_in_the_loop import (
    HumanInTheLoopMiddleware,
    _answer_message,
    _human_decision_record,
    _stamp_human_decision,
)
from langchain_core.messages import ToolMessage


def _tool_call(**overrides):
    call = {"name": "search", "args": {"q": "x"}, "id": "call_abc", "type": "tool_call"}
    call.update(overrides)
    return call


def test_record_shape():
    record = _human_decision_record(
        {"type": "approve"}, _tool_call(), interrupt_mode="batched"
    )
    assert record["type"] == "approve"
    assert record["edited_action"] is None
    assert record["tool_call_id"] == "call_abc"
    assert record["interrupt_mode"] == "batched"
    assert record["decided_at"].endswith("+00:00")


def test_record_edit_carries_edited_action():
    edited = {"name": "search", "args": {"q": "y"}}
    record = _human_decision_record(
        {"type": "edit", "edited_action": edited},
        _tool_call(),
        interrupt_mode="per_call",
    )
    assert record["type"] == "edit"
    assert record["edited_action"] == edited
    assert record["interrupt_mode"] == "per_call"


def test_stamp_preserves_other_metadata():
    record = _human_decision_record(
        {"type": "approve"}, _tool_call(), interrupt_mode="batched"
    )
    message = ToolMessage(
        content="ok", tool_call_id="call_abc", response_metadata={"ls_model": "x"}
    )
    stamped = _stamp_human_decision(message, record)
    assert stamped.response_metadata["human_decision"] == record
    assert stamped.response_metadata["ls_model"] == "x"
    assert stamped.content == "ok"


def test_reject_answer_carries_machine_readable_record():
    message = _answer_message(
        _tool_call(),
        {"type": "reject", "message": "nope"},
        interrupt_mode="batched",
    )
    record = message.response_metadata["human_decision"]
    assert record["type"] == "reject"
    assert record["tool_call_id"] == "call_abc"
    assert record["interrupt_mode"] == "batched"
    assert "nope" in message.content


def test_respond_answer_carries_record_and_human_text():
    message = _answer_message(
        _tool_call(),
        {"type": "respond", "message": "the answer is 42"},
        interrupt_mode="per_call",
    )
    record = message.response_metadata["human_decision"]
    assert record["type"] == "respond"
    assert record["interrupt_mode"] == "per_call"
    assert message.content == "the answer is 42"


def test_process_decision_reject_stamps_record():
    config = {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
    _, message = HumanInTheLoopMiddleware._process_decision(
        {"type": "reject", "message": "nope"}, _tool_call(), config
    )
    assert message is not None
    assert message.response_metadata["human_decision"]["type"] == "reject"


def test_process_decision_approve_returns_no_message():
    config = {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
    revised, message = HumanInTheLoopMiddleware._process_decision(
        {"type": "approve"}, _tool_call(), config
    )
    assert revised == _tool_call()
    assert message is None


def test_batched_stamp_reads_state_record():
    # Built bare: these helpers only touch the request, never the instance.
    middleware = object.__new__(HumanInTheLoopMiddleware)
    record = _human_decision_record(
        {"type": "approve"}, _tool_call(), interrupt_mode="batched"
    )
    request = SimpleNamespace(
        tool_call=_tool_call(),
        state={"hitl_human_decisions": {"call_abc": record}},
    )
    result = ToolMessage(content="ok", tool_call_id="call_abc")
    stamped = middleware._stamp_decision_on_result(result, request, record)
    assert stamped.response_metadata["human_decision"] == record


def test_batched_stamp_no_record_is_noop():
    middleware = object.__new__(HumanInTheLoopMiddleware)
    request = SimpleNamespace(tool_call=_tool_call(), state={})
    result = ToolMessage(content="ok", tool_call_id="call_abc")
    assert middleware._stamp_decision_on_result(result, request, None) is result
    assert middleware._human_decision(request) is None
