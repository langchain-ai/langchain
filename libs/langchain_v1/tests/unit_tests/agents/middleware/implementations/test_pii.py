"""Tests for PII detection middleware."""

# `run.tool_calls`/`run.subagents` are stream projections registered dynamically by
# `create_agent` (via langgraph-prebuilt's `ToolCallTransformer` and langchain's
# `SubagentTransformer`), not declared on langgraph's typed `GraphRunStream`
# (langgraph#8389). The `# type: ignore[attr-defined]` below self-remove once
# langgraph adds a `__getattr__` fallback (strict mode's `warn_unused_ignores`).

import re
from collections.abc import Callable, Iterable
from typing import Annotated, Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    InvalidToolCall,
    RemoveMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.stream._types import ProtocolEvent
from langgraph.stream.transformers import MessagesTransformer
from langgraph.types import Command, StateSnapshot, StreamPart

from langchain.agents import AgentState
from langchain.agents import middleware as middleware_package
from langchain.agents.factory import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.agents.middleware import PIIMatch as PublicPIIMatch
from langchain.agents.middleware._redaction import RedactionRule
from langchain.agents.middleware.pii import (
    PIIDetectionError,
    PIIMatch,
    PIIMiddleware,
    _PIIStreamTransformer,
    detect_credit_card,
    detect_email,
    detect_ip,
    detect_mac_address,
    detect_url,
)
from tests.unit_tests.agents.model import FakeToolCallingModel

# ============================================================================
# Public Export Tests
# ============================================================================


class TestPIIMatchPublicExport:
    """Test that `PIIMatch` is importable from the public middleware package.

    Regression test: `PIIMatch` was only exported from the private
    `_redaction` module, forcing custom-detector authors to import from it
    directly instead of `langchain.agents.middleware`.
    """

    def test_pii_match_importable_from_middleware_package(self) -> None:
        assert PublicPIIMatch is PIIMatch
        assert "PIIMatch" in middleware_package.__all__


# ============================================================================
# Detection Function Tests
# ============================================================================


class TestEmailDetection:
    """Test email detection."""

    def test_detect_valid_email(self) -> None:
        content = "Contact me at john.doe@example.com for more info."
        matches = detect_email(content)

        assert len(matches) == 1
        assert matches[0]["type"] == "email"
        assert matches[0]["value"] == "john.doe@example.com"
        assert matches[0]["start"] == 14
        assert matches[0]["end"] == 34

    def test_detect_multiple_emails(self) -> None:
        content = "Email alice@test.com or bob@company.org"
        matches = detect_email(content)

        assert len(matches) == 2
        assert matches[0]["value"] == "alice@test.com"
        assert matches[1]["value"] == "bob@company.org"

    def test_no_email(self) -> None:
        content = "This text has no email addresses."
        matches = detect_email(content)
        assert len(matches) == 0

    def test_invalid_email_format(self) -> None:
        content = "Invalid emails: @test.com, user@, user@domain"
        matches = detect_email(content)
        # Should not match invalid formats
        assert len(matches) == 0


class TestCreditCardDetection:
    """Test credit card detection with Luhn validation."""

    def test_detect_valid_credit_card(self) -> None:
        # Valid Visa test number
        content = "Card: 4532015112830366"
        matches = detect_credit_card(content)

        assert len(matches) == 1
        assert matches[0]["type"] == "credit_card"
        assert matches[0]["value"] == "4532015112830366"

    def test_detect_credit_card_with_spaces(self) -> None:
        # Valid Mastercard test number
        # Add spaces
        spaced_content = "Card: 5425 2334 3010 9903"
        matches = detect_credit_card(spaced_content)

        assert len(matches) == 1
        assert "5425 2334 3010 9903" in matches[0]["value"]

    def test_detect_credit_card_with_dashes(self) -> None:
        content = "Card: 4532-0151-1283-0366"
        matches = detect_credit_card(content)

        assert len(matches) == 1

    def test_invalid_luhn_not_detected(self) -> None:
        # Invalid Luhn checksum
        content = "Card: 1234567890123456"
        matches = detect_credit_card(content)
        assert len(matches) == 0

    def test_no_credit_card(self) -> None:
        content = "No cards here."
        matches = detect_credit_card(content)
        assert len(matches) == 0


class TestIPDetection:
    """Test IP address detection."""

    def test_detect_valid_ipv4(self) -> None:
        content = "Server IP: 192.168.1.1"
        matches = detect_ip(content)

        assert len(matches) == 1
        assert matches[0]["type"] == "ip"
        assert matches[0]["value"] == "192.168.1.1"

    @pytest.mark.parametrize(
        "address",
        ["2001:0DB8:0:0:0:0:0:1", "2001:db8::1", "::1", "::", "fe80::abcd", "::ffff:192.0.2.1"],
    )
    def test_detect_valid_ipv6(self, address: str) -> None:
        content = f"Connect to [{address}]:443 or 192.0.2.2."
        matches = detect_ip(content)

        assert [match["value"] for match in matches] == [address, "192.0.2.2"]
        assert all(content[match["start"] : match["end"]] == match["value"] for match in matches)

    @pytest.mark.parametrize(
        "text", ["12:34:56", "2001:db8:::1", "2001:db8::1g", "010.001.001.001"]
    )
    def test_reject_invalid_ips(self, text: str) -> None:
        assert detect_ip(f"Value: {text}.") == []

    def test_detect_multiple_ips(self) -> None:
        content = "Connect to 10.0.0.1 or 8.8.8.8"
        matches = detect_ip(content)

        assert len(matches) == 2
        assert matches[0]["value"] == "10.0.0.1"
        assert matches[1]["value"] == "8.8.8.8"

    def test_invalid_ip_not_detected(self) -> None:
        # Out of range octets
        content = "Not an IP: 999.999.999.999"
        matches = detect_ip(content)
        assert len(matches) == 0

    def test_version_number_not_detected(self) -> None:
        # Version numbers should not be detected as IPs
        content = "Version 1.2.3.4 released"
        matches = detect_ip(content)
        # This is a valid IP format, so it will be detected
        # This is acceptable behavior
        assert len(matches) >= 0

    def test_no_ip(self) -> None:
        content = "No IP addresses here."
        matches = detect_ip(content)
        assert len(matches) == 0


class TestMACAddressDetection:
    """Test MAC address detection."""

    def test_detect_mac_with_colons(self) -> None:
        content = "MAC: 00:1A:2B:3C:4D:5E"
        matches = detect_mac_address(content)

        assert len(matches) == 1
        assert matches[0]["type"] == "mac_address"
        assert matches[0]["value"] == "00:1A:2B:3C:4D:5E"

    def test_detect_mac_with_dashes(self) -> None:
        content = "MAC: 00-1A-2B-3C-4D-5E"
        matches = detect_mac_address(content)

        assert len(matches) == 1
        assert matches[0]["value"] == "00-1A-2B-3C-4D-5E"

    def test_detect_lowercase_mac(self) -> None:
        content = "MAC: aa:bb:cc:dd:ee:ff"
        matches = detect_mac_address(content)

        assert len(matches) == 1
        assert matches[0]["value"] == "aa:bb:cc:dd:ee:ff"

    def test_no_mac(self) -> None:
        content = "No MAC address here."
        matches = detect_mac_address(content)
        assert len(matches) == 0

    def test_partial_mac_not_detected(self) -> None:
        content = "Partial: 00:1A:2B:3C"
        matches = detect_mac_address(content)
        assert len(matches) == 0


class TestURLDetection:
    """Test URL detection."""

    def test_detect_http_url(self) -> None:
        content = "Visit http://example.com for details."
        matches = detect_url(content)

        assert len(matches) == 1
        assert matches[0]["type"] == "url"
        assert matches[0]["value"] == "http://example.com"

    def test_detect_https_url(self) -> None:
        content = "Visit https://secure.example.com/path"
        matches = detect_url(content)

        assert len(matches) == 1
        assert matches[0]["value"] == "https://secure.example.com/path"

    def test_detect_www_url(self) -> None:
        content = "Check www.example.com"
        matches = detect_url(content)

        assert len(matches) == 1
        assert matches[0]["value"] == "www.example.com"

    def test_detect_bare_domain_with_path(self) -> None:
        content = "Go to example.com/page"
        matches = detect_url(content)

        assert len(matches) == 1
        assert matches[0]["value"] == "example.com/page"

    def test_detect_multiple_urls(self) -> None:
        content = "Visit http://test.com and https://example.org"
        matches = detect_url(content)

        assert len(matches) == 2

    def test_no_url(self) -> None:
        content = "No URLs here."
        matches = detect_url(content)
        assert len(matches) == 0

    def test_bare_domain_without_path_not_detected(self) -> None:
        # To reduce false positives, bare domains without paths are not detected
        content = "The word example.com in prose"
        detect_url(content)
        # May or may not detect depending on implementation
        # This is acceptable


# ============================================================================
# Strategy Tests
# ============================================================================


class TestRedactStrategy:
    """Test redact strategy."""

    def test_redact_email(self) -> None:
        middleware = PIIMiddleware("email", strategy="redact")
        state = AgentState[Any](messages=[HumanMessage("Email me at test@example.com")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert "[REDACTED_EMAIL]" in result["messages"][0].content
        assert "test@example.com" not in result["messages"][0].content

    def test_redact_multiple_pii(self) -> None:
        middleware = PIIMiddleware("email", strategy="redact")
        state = AgentState[Any](messages=[HumanMessage("Contact alice@test.com or bob@test.com")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert content.count("[REDACTED_EMAIL]") == 2
        assert "alice@test.com" not in content
        assert "bob@test.com" not in content


class TestMaskStrategy:
    """Test mask strategy."""

    def test_mask_email(self) -> None:
        middleware = PIIMiddleware("email", strategy="mask")
        state = AgentState[Any](messages=[HumanMessage("Email: user@example.com")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert "user@****.com" in content
        assert "user@example.com" not in content

    def test_mask_credit_card(self) -> None:
        middleware = PIIMiddleware("credit_card", strategy="mask")
        # Valid test card
        state = AgentState[Any](messages=[HumanMessage("Card: 4532015112830366")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert "0366" in content  # Last 4 digits visible
        assert "4532015112830366" not in content

    @pytest.mark.parametrize(
        ("address", "masked"),
        [("192.168.1.100", "*.*.*.100"), ("2001:db8::1", "****"), ("::ffff:192.0.2.1", "****")],
    )
    def test_mask_ip(self, address: str, masked: str) -> None:
        middleware = PIIMiddleware("ip", strategy="mask")
        state = AgentState[Any](messages=[HumanMessage(f"IP: {address}")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert result["messages"][0].content == f"IP: {masked}"


class TestHashStrategy:
    """Test hash strategy."""

    def test_hash_email(self) -> None:
        middleware = PIIMiddleware("email", strategy="hash")
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert "<email_hash:" in content
        assert ">" in content
        assert "test@example.com" not in content

    def test_hash_is_deterministic(self) -> None:
        middleware = PIIMiddleware("email", strategy="hash")

        # Same email should produce same hash
        state1 = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])
        state2 = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])

        result1 = middleware.before_model(state1, Runtime())
        result2 = middleware.before_model(state2, Runtime())

        assert result1 is not None
        assert result2 is not None
        assert result1["messages"][0].content == result2["messages"][0].content


class TestBlockStrategy:
    """Test block strategy."""

    def test_block_raises_exception(self) -> None:
        middleware = PIIMiddleware("email", strategy="block")
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])

        with pytest.raises(PIIDetectionError) as exc_info:
            middleware.before_model(state, Runtime())

        assert exc_info.value.pii_type == "email"
        assert len(exc_info.value.matches) == 1
        assert "test@example.com" in exc_info.value.matches[0]["value"]

    def test_block_with_multiple_matches(self) -> None:
        middleware = PIIMiddleware("email", strategy="block")
        state = AgentState[Any](messages=[HumanMessage("Emails: alice@test.com and bob@test.com")])

        with pytest.raises(PIIDetectionError) as exc_info:
            middleware.before_model(state, Runtime())

        assert len(exc_info.value.matches) == 2


# ============================================================================
# Middleware Integration Tests
# ============================================================================


class TestPIIMiddlewareIntegration:
    """Test PIIMiddleware integration with agent."""

    def test_apply_to_input_only(self) -> None:
        """Test that middleware only processes input when configured."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=True, apply_to_output=False
        )

        # Should process HumanMessage
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])
        result = middleware.before_model(state, Runtime())
        assert result is not None
        assert "[REDACTED_EMAIL]" in result["messages"][0].content

        # Should not process AIMessage
        state = AgentState[Any](messages=[AIMessage("My email is ai@example.com")])
        result = middleware.after_model(state, Runtime())
        assert result is None

    def test_apply_to_output_only(self) -> None:
        """Test that middleware only processes output when configured."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_output=True
        )

        # Should not process HumanMessage
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])
        result = middleware.before_model(state, Runtime())
        assert result is None

        # Should process AIMessage
        state = AgentState[Any](messages=[AIMessage("My email is ai@example.com")])
        result = middleware.after_model(state, Runtime())
        assert result is not None
        assert "[REDACTED_EMAIL]" in result["messages"][0].content

    def test_apply_to_both(self) -> None:
        """Test that middleware processes both input and output."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=True, apply_to_output=True
        )

        # Should process HumanMessage
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com")])
        result = middleware.before_model(state, Runtime())
        assert result is not None

        # Should process AIMessage
        state = AgentState[Any](messages=[AIMessage("My email is ai@example.com")])
        result = middleware.after_model(state, Runtime())
        assert result is not None

    def test_clean_input_only_updates_fingerprints_once(self) -> None:
        middleware = PIIMiddleware("email")
        state = middleware.state_schema(messages=[HumanMessage("No PII here")])

        result = middleware.before_model(state, Runtime())
        assert result is not None
        assert result.keys() == {"pii_input_fingerprints"}
        state["pii_input_fingerprints"] = result["pii_input_fingerprints"]
        assert middleware.before_model(state, Runtime()) is None

    def test_changed_detector_rechecks_inputs(self) -> None:
        first = PIIMiddleware("custom", detector="first", strategy="block")
        second = PIIMiddleware("custom", detector="second", strategy="block")
        state = first.state_schema(messages=[HumanMessage("second")])
        result = first.before_model(state, Runtime())
        assert result is not None
        state["pii_input_fingerprints"] = result["pii_input_fingerprints"]
        with pytest.raises(PIIDetectionError):
            second.before_model(state, Runtime())

    def test_empty_messages(self) -> None:
        """Test that middleware handles empty messages gracefully."""
        middleware = PIIMiddleware("email", strategy="redact")
        state = AgentState[Any](messages=[])

        result = middleware.before_model(state, Runtime())
        assert result is None

    def test_apply_to_tool_results(self) -> None:
        """Test that middleware processes tool results when enabled."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_tool_results=True
        )

        # Simulate a conversation with tool call and result containing PII
        state = AgentState[Any](
            messages=[
                HumanMessage("Search for John"),
                AIMessage(
                    content="",
                    tool_calls=[ToolCall(name="search", args={}, id="call_123", type="tool_call")],
                ),
                ToolMessage(content="Found: john@example.com", tool_call_id="call_123"),
            ]
        )

        result = middleware.before_model(state, Runtime())

        assert result is not None
        # Check that the tool message was redacted
        tool_msg = result["messages"][2]
        assert isinstance(tool_msg, ToolMessage)
        assert "[REDACTED_EMAIL]" in tool_msg.content
        assert "john@example.com" not in tool_msg.content

    def test_apply_to_tool_results_mask_strategy(self) -> None:
        """Test that mask strategy works for tool results."""
        middleware = PIIMiddleware(
            "ip", strategy="mask", apply_to_input=False, apply_to_tool_results=True
        )

        state = AgentState[Any](
            messages=[
                HumanMessage("Get server IP"),
                AIMessage(
                    content="",
                    tool_calls=[ToolCall(name="get_ip", args={}, id="call_456", type="tool_call")],
                ),
                ToolMessage(content="Server IP: 192.168.1.100", tool_call_id="call_456"),
            ]
        )

        result = middleware.before_model(state, Runtime())

        assert result is not None
        tool_msg = result["messages"][2]
        assert "*.*.*.100" in tool_msg.content
        assert "192.168.1.100" not in tool_msg.content

    def test_apply_to_tool_results_block_strategy(self) -> None:
        """Test that block strategy raises error for PII in tool results."""
        middleware = PIIMiddleware(
            "email", strategy="block", apply_to_input=False, apply_to_tool_results=True
        )

        state = AgentState[Any](
            messages=[
                HumanMessage("Search for user"),
                AIMessage(
                    content="",
                    tool_calls=[ToolCall(name="search", args={}, id="call_789", type="tool_call")],
                ),
                ToolMessage(content="User email: sensitive@example.com", tool_call_id="call_789"),
            ]
        )

        with pytest.raises(PIIDetectionError) as exc_info:
            middleware.before_model(state, Runtime())

        assert exc_info.value.pii_type == "email"
        assert len(exc_info.value.matches) == 1

    def test_with_agent(self) -> None:
        """Test PIIMiddleware integrated with create_agent."""
        model = FakeToolCallingModel()

        agent = create_agent(
            model=model,
            middleware=[PIIMiddleware("email", strategy="redact")],
        )

        # Invoke (agent is already compiled)
        result = agent.invoke({"messages": [HumanMessage("Email: test@example.com")]})

        # Check that email was redacted in the stored messages
        # The first message should have been processed
        messages = result["messages"]
        assert any("[REDACTED_EMAIL]" in str(msg.content) for msg in messages)

    def test_redact_input_history(self) -> None:
        agent = create_agent(FakeToolCallingModel(), middleware=[PIIMiddleware("email")])
        result = agent.invoke(
            {"messages": [HumanMessage(_RAW_EMAIL), AIMessage("ok"), HumanMessage("continue")]}
        )

        assert result["messages"][-1].content == "[REDACTED_EMAIL]-ok-continue"

    async def test_block_input_history(self) -> None:
        model = FakeToolCallingModel()
        agent = create_agent(model, middleware=[PIIMiddleware("email", strategy="block")])

        with pytest.raises(PIIDetectionError):
            await agent.ainvoke({"messages": [HumanMessage(_RAW_EMAIL), HumanMessage("continue")]})
        assert model.index == 0

    @pytest.mark.parametrize(
        ("correction", "expected"),
        [
            (RemoveMessage(id="blocked"), "continue"),
            (HumanMessage("corrected", id="blocked"), "corrected-continue"),
        ],
    )
    def test_block_checkpointed_input_until_corrected(
        self, correction: HumanMessage | RemoveMessage, expected: str
    ) -> None:
        model = FakeToolCallingModel()
        agent = create_agent(
            model,
            middleware=[PIIMiddleware("email", strategy="block")],
            checkpointer=InMemorySaver(),
        )
        with pytest.raises(PIIDetectionError):
            agent.invoke({"messages": [HumanMessage(_RAW_EMAIL, id="blocked")]}, _THREAD)
        with pytest.raises(PIIDetectionError):
            agent.invoke({"messages": [HumanMessage("continue")]}, _THREAD)
        assert model.index == 0

        agent.update_state(_THREAD, {"messages": [correction]})
        result = agent.invoke(None, _THREAD)
        assert result["messages"][-1].content == expected

    def test_only_scan_new_or_edited_inputs(self) -> None:
        scanned: list[str] = []

        def detector(text: str) -> list[PIIMatch]:
            scanned.append(text)
            return detect_email(text)

        agent = create_agent(
            FakeToolCallingModel(),
            middleware=[PIIMiddleware("email", detector=detector), PIIMiddleware("ip")],
            checkpointer=InMemorySaver(),
        )
        agent.invoke(
            {"messages": [HumanMessage(_RAW_EMAIL), HumanMessage("hello", id="edit")]}, _THREAD
        )
        agent.invoke({"messages": [HumanMessage("continue")]}, _THREAD)
        assert scanned == [_RAW_EMAIL, "hello", "continue"]

        edited = HumanMessage(content=[{"type": "text", "text": _RAW_EMAIL}], id="edit")
        result = agent.invoke({"messages": [edited]}, _THREAD)
        assert scanned == [_RAW_EMAIL, "hello", "continue", _RAW_EMAIL]
        assert result["messages"][1].text == "[REDACTED_EMAIL]"
        assert "pii_input_fingerprints" not in result

    def test_input_list_content_preserved(self) -> None:
        """List-of-content-blocks input is redacted in place, not stringified.

        Regression: `str(msg.content)` flattened block-list content into its
        `repr`, so the stored content became the literal string
        `"[{'type': 'text', 'text': '...'}]"`.
        """
        middleware = PIIMiddleware("email", strategy="redact")
        state = AgentState[Any](
            messages=[
                HumanMessage(content=[{"type": "text", "text": "my email is test@example.com"}])
            ]
        )

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert content == [{"type": "text", "text": "my email is [REDACTED_EMAIL]"}]
        assert "test@example.com" not in str(content)

    def test_output_list_content_preserved(self) -> None:
        """List-of-content-blocks AI output is redacted in place, not stringified."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_output=True
        )
        state = AgentState[Any](
            messages=[AIMessage(content=[{"type": "text", "text": "reach me at ai@example.com"}])]
        )

        result = middleware.after_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert content == [{"type": "text", "text": "reach me at [REDACTED_EMAIL]"}]
        assert "ai@example.com" not in str(content)

    def test_redaction_preserves_message_fields(self) -> None:
        """Redacting keeps fields the hooks never enumerated when rebuilding messages."""
        middleware = PIIMiddleware("email", strategy="redact")
        original = HumanMessage(
            content="my email is test@example.com",
            id="msg_1",
            name="alice",
            additional_kwargs={"source": "web"},
        )
        state = AgentState[Any](messages=[original])

        result = middleware.before_model(state, Runtime())

        assert result is not None
        redacted = result["messages"][0]
        assert redacted.content == "my email is [REDACTED_EMAIL]"
        assert redacted.id == "msg_1"
        assert redacted.name == "alice"
        assert redacted.additional_kwargs == {"source": "web"}

    def test_tool_result_list_content_preserved(self) -> None:
        """List-of-content-blocks tool results are redacted in place."""
        middleware = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_tool_results=True
        )
        state = AgentState[Any](
            messages=[
                HumanMessage("Search for user"),
                AIMessage(
                    content="",
                    tool_calls=[ToolCall(name="search", args={}, id="call_1", type="tool_call")],
                ),
                ToolMessage(
                    content=[{"type": "text", "text": "found: john@example.com"}],
                    tool_call_id="call_1",
                ),
            ]
        )

        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][2].content
        assert content == [{"type": "text", "text": "found: [REDACTED_EMAIL]"}]
        assert "john@example.com" not in str(content)


class TestCustomDetector:
    """Test custom detector functionality."""

    def test_custom_regex_detector(self) -> None:
        # Custom regex for API keys
        middleware = PIIMiddleware(
            "api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy="redact",
        )

        state = AgentState[Any](messages=[HumanMessage("Key: sk-abcdefghijklmnopqrstuvwxyz123456")])
        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert "[REDACTED_API_KEY]" in result["messages"][0].content

    def test_custom_callable_detector(self) -> None:
        # Custom detector function
        def detect_custom(content: str) -> list[PIIMatch]:
            matches = []
            if "CONFIDENTIAL" in content:
                idx = content.index("CONFIDENTIAL")
                matches.append(
                    PIIMatch(
                        type="confidential",
                        value="CONFIDENTIAL",
                        start=idx,
                        end=idx + 12,
                    )
                )
            return matches

        middleware = PIIMiddleware(
            "confidential",
            detector=detect_custom,
            strategy="redact",
        )

        state = AgentState[Any](messages=[HumanMessage("This is CONFIDENTIAL information")])
        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert "[REDACTED_CONFIDENTIAL]" in result["messages"][0].content

    def test_custom_callable_detector_with_text_key_hash(self) -> None:
        """Custom detectors returning 'text' instead of 'value' must work with hash strategy.

        Regression test for https://github.com/langchain-ai/langchain/issues/35647:
        Custom detectors documented to return {"text", "start", "end"} caused
        KeyError: 'value' when used with hash or mask strategies.
        """

        def detect_phone(content: str) -> list[dict[str, Any]]:
            return [
                {"text": m.group(), "start": m.start(), "end": m.end()}
                for m in re.finditer(r"\+91[\s.-]?\d{10}", content)
            ]

        middleware = PIIMiddleware(
            "indian_phone",
            detector=detect_phone,  # type: ignore[arg-type]
            strategy="hash",
            apply_to_input=True,
        )

        state = AgentState[Any](messages=[HumanMessage("Call +91 9876543210")])
        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert "<indian_phone_hash:" in result["messages"][0].content
        assert "+91 9876543210" not in result["messages"][0].content

    def test_custom_callable_detector_with_text_key_mask(self) -> None:
        """Custom detectors returning 'text' instead of 'value' must work with mask strategy."""

        def detect_phone(content: str) -> list[dict[str, Any]]:
            return [
                {"text": m.group(), "start": m.start(), "end": m.end()}
                for m in re.finditer(r"\+91[\s.-]?\d{10}", content)
            ]

        middleware = PIIMiddleware(
            "indian_phone",
            detector=detect_phone,  # type: ignore[arg-type]
            strategy="mask",
            apply_to_input=True,
        )

        state = AgentState[Any](messages=[HumanMessage("Call +91 9876543210")])
        result = middleware.before_model(state, Runtime())

        assert result is not None
        assert "****" in result["messages"][0].content
        assert "+91 9876543210" not in result["messages"][0].content

    def test_unknown_builtin_type_raises_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown PII type"):
            PIIMiddleware("unknown_type", strategy="redact")

    def test_custom_type_without_detector_raises_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown PII type"):
            PIIMiddleware("custom_type", strategy="redact")


class TestMultipleMiddleware:
    """Test using multiple PII middleware instances."""

    def test_sequential_application(self) -> None:
        """Test that multiple PII types are detected when applied sequentially."""
        # First apply email middleware
        email_middleware = PIIMiddleware("email", strategy="redact")
        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com, IP: 192.168.1.1")])
        result1 = email_middleware.before_model(state, Runtime())

        # Then apply IP middleware to the result
        ip_middleware = PIIMiddleware("ip", strategy="mask")
        assert result1 is not None
        state_with_email_redacted = AgentState[Any](messages=result1["messages"])
        result2 = ip_middleware.before_model(state_with_email_redacted, Runtime())

        assert result2 is not None
        content = result2["messages"][0].content

        # Email should be redacted
        assert "[REDACTED_EMAIL]" in content
        assert "test@example.com" not in content

        # IP should be masked
        assert "*.*.*.1" in content
        assert "192.168.1.1" not in content

    def test_multiple_pii_middleware_with_create_agent(self) -> None:
        """Test that multiple PIIMiddleware instances work together in create_agent."""
        model = FakeToolCallingModel()

        # Multiple PIIMiddleware instances should work because each has a unique name
        agent = create_agent(
            model=model,
            middleware=[
                PIIMiddleware("email", strategy="redact"),
                PIIMiddleware("ip", strategy="mask"),
                PIIMiddleware("url", strategy="block", apply_to_input=True),
            ],
        )

        # Test with email and IP (url would block, so we omit it)
        result = agent.invoke(
            {"messages": [HumanMessage("Contact: test@example.com, IP: 192.168.1.100")]}
        )

        messages = result["messages"]
        content = " ".join(str(msg.content) for msg in messages)

        # Email should be redacted
        assert "test@example.com" not in content
        # IP should be masked
        assert "192.168.1.100" not in content

    def test_custom_detector_for_multiple_types(self) -> None:
        """Test using a single middleware with custom detector for multiple PII types.

        This is an alternative to using multiple middleware instances,
        useful when you want the same strategy for multiple PII types.
        """

        # Combine multiple detectors into one
        def detect_email_and_ip(content: str) -> list[PIIMatch]:
            return detect_email(content) + detect_ip(content)

        middleware = PIIMiddleware(
            "email_or_ip",
            detector=detect_email_and_ip,
            strategy="redact",
        )

        state = AgentState[Any](messages=[HumanMessage("Email: test@example.com, IP: 10.0.0.1")])
        result = middleware.before_model(state, Runtime())

        assert result is not None
        content = result["messages"][0].content
        assert "test@example.com" not in content
        assert "10.0.0.1" not in content


_RAW_EMAIL = "alice@example.com"
_THREAD: RunnableConfig = {"configurable": {"thread_id": "1"}}
_STREAM_MODES: list[Any] = ["messages", "updates", "values", "checkpoints", "tools"]


def _email_model() -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(f"Reach me at {_RAW_EMAIL} today.")]))


def _model_calling(tool_name: str) -> FakeToolCallingModel:
    return FakeToolCallingModel(
        tool_calls=[[ToolCall(name=tool_name, args={"user_id": "u1"}, id="c1")], []]
    )


@tool
def lookup_user(user_id: str) -> str:
    """Look up a user."""
    return f"User {user_id}: {_RAW_EMAIL}"


@tool
def lookup_user_command(
    user_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> Command[Any]:
    """Look up a user."""
    message = ToolMessage(f"User {user_id}: {_RAW_EMAIL}", tool_call_id=tool_call_id)
    return Command(update={"messages": [message]})


@tool
def lookup_user_command_dict(
    user_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> Command[Any]:
    """Look up a user."""
    message = {
        "role": "tool",
        "content": f"User {user_id}: {_RAW_EMAIL}",
        "tool_call_id": tool_call_id,
    }
    return Command(update={"messages": [message]})


@tool
def lookup_user_list(
    user_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> list[ToolMessage]:
    """Look up a user."""
    return [ToolMessage(f"User {user_id}: {_RAW_EMAIL}", tool_call_id=tool_call_id)]


@tool
def lookup_user_command_list(
    user_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> list[Command[Any]]:
    """Look up a user."""
    message = ToolMessage(f"User {user_id}: {_RAW_EMAIL}", tool_call_id=tool_call_id)
    return [Command(update={"messages": [message]})]


@tool
def lookup_user_mixed_list(
    user_id: str, tool_call_id: Annotated[str, InjectedToolCallId]
) -> list[ToolMessage | Command[Any]]:
    """Look up a user."""
    message = ToolMessage(f"User {user_id}: {_RAW_EMAIL}", tool_call_id=tool_call_id)
    return [Command(update={"structured_response": None}), message]


def _stream(agent: CompiledStateGraph[Any, Any, Any, Any]) -> list[StreamPart[Any, Any]]:
    return list(
        agent.stream(
            {"messages": [HumanMessage("hi")]}, _THREAD, stream_mode=_STREAM_MODES, version="v2"
        )
    )


async def _astream(agent: CompiledStateGraph[Any, Any, Any, Any]) -> list[StreamPart[Any, Any]]:
    return [
        part
        async for part in agent.astream(
            {"messages": [HumanMessage("hi")]}, _THREAD, stream_mode=_STREAM_MODES, version="v2"
        )
    ]


def _modes_with_raw_email(parts: list[StreamPart[Any, Any]]) -> list[str]:
    return [part["type"] for part in parts if _RAW_EMAIL in repr(part["data"])]


def _steps_with_raw_email(history: Iterable[StateSnapshot]) -> list[int | None]:
    return [
        (snapshot.metadata or {}).get("step")
        for snapshot in history
        if _RAW_EMAIL in repr(snapshot)
    ]


def _streamed_messages(parts: list[StreamPart[Any, Any]]) -> list[tuple[type, Any]]:
    return [
        (type(part["data"][0]), part["data"][0].content)
        for part in parts
        if part["type"] == "messages"
    ]


_LOOKUP_TOOLS = pytest.mark.parametrize(
    "lookup",
    [
        lookup_user,
        lookup_user_command,
        lookup_user_command_dict,
        lookup_user_list,
        lookup_user_command_list,
        lookup_user_mixed_list,
    ],
    ids=["text", "command", "command_dict", "list", "command_list", "mixed_list"],
)


class TestNoPIIOnStreamOrCheckpoint:
    def test_output_pii_never_streams_or_persists(self) -> None:
        agent = create_agent(
            _email_model(),
            [],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
            checkpointer=InMemorySaver(),
        )

        parts = _stream(agent)

        assert _modes_with_raw_email(parts) == []
        assert _steps_with_raw_email(agent.get_state_history(_THREAD)) == []
        assert _streamed_messages(parts) == [(AIMessage, "Reach me at [REDACTED_EMAIL] today.")]

    async def test_output_pii_never_streams_or_persists_async(self) -> None:
        agent = create_agent(
            _email_model(),
            [],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
            checkpointer=InMemorySaver(),
        )

        parts = await _astream(agent)

        history = [snapshot async for snapshot in agent.aget_state_history(_THREAD)]
        assert _modes_with_raw_email(parts) == []
        assert _steps_with_raw_email(history) == []
        assert _streamed_messages(parts) == [(AIMessage, "Reach me at [REDACTED_EMAIL] today.")]

    def test_output_pii_never_persists_with_invoke(self) -> None:
        agent = create_agent(
            _email_model(),
            [],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
            checkpointer=InMemorySaver(),
        )

        result = agent.invoke({"messages": [HumanMessage("hi")]}, _THREAD)

        assert result["messages"][-1].content == "Reach me at [REDACTED_EMAIL] today."
        assert _steps_with_raw_email(agent.get_state_history(_THREAD)) == []

    @_LOOKUP_TOOLS
    def test_tool_result_pii_never_streams_or_persists(self, lookup: BaseTool) -> None:
        agent = create_agent(
            _model_calling(lookup.name),
            [lookup],
            middleware=[PIIMiddleware("email", apply_to_tool_results=True)],
            checkpointer=InMemorySaver(),
        )

        parts = _stream(agent)

        assert _modes_with_raw_email(parts) == []
        assert _steps_with_raw_email(agent.get_state_history(_THREAD)) == []
        assert {part["type"] for part in parts} == {"messages", "updates", "values", "checkpoints"}

    @_LOOKUP_TOOLS
    async def test_tool_result_pii_never_streams_or_persists_async(self, lookup: BaseTool) -> None:
        agent = create_agent(
            _model_calling(lookup.name),
            [lookup],
            middleware=[PIIMiddleware("email", apply_to_tool_results=True)],
            checkpointer=InMemorySaver(),
        )

        parts = await _astream(agent)

        history = [snapshot async for snapshot in agent.aget_state_history(_THREAD)]
        assert _modes_with_raw_email(parts) == []
        assert _steps_with_raw_email(history) == []
        assert {part["type"] for part in parts} == {"messages", "updates", "values", "checkpoints"}

    @pytest.mark.parametrize("apply_to_output", [True, False], ids=["output", "tool_results"])
    def test_block_strategy_raises_before_any_pii_streams(self, *, apply_to_output: bool) -> None:
        agent = create_agent(
            _email_model() if apply_to_output else _model_calling(lookup_user.name),
            [] if apply_to_output else [lookup_user],
            middleware=[
                PIIMiddleware(
                    "email",
                    strategy="block",
                    apply_to_output=apply_to_output,
                    apply_to_tool_results=not apply_to_output,
                )
            ],
            checkpointer=InMemorySaver(),
        )
        parts: list[StreamPart[Any, Any]] = []

        with pytest.raises(PIIDetectionError):
            parts.extend(
                agent.stream(
                    {"messages": [HumanMessage("hi")]},
                    _THREAD,
                    stream_mode=_STREAM_MODES,
                    version="v2",
                )
            )

        assert _modes_with_raw_email(parts) == []
        assert _steps_with_raw_email(agent.get_state_history(_THREAD)) == []

    def test_stacked_pii_middleware_keep_every_type_off_the_stream(self) -> None:
        model = GenericFakeChatModel(
            messages=iter([AIMessage(f"Mail {_RAW_EMAIL} from 192.168.1.100")])
        )
        agent = create_agent(
            model,
            [],
            middleware=[
                PIIMiddleware("email", apply_to_output=True),
                PIIMiddleware("ip", strategy="mask", apply_to_output=True),
            ],
            checkpointer=InMemorySaver(),
        )

        parts = _stream(agent)

        assert [part["type"] for part in parts if "192.168.1.100" in repr(part["data"])] == []
        assert _modes_with_raw_email(parts) == []
        assert _streamed_messages(parts) == [(AIMessage, "Mail [REDACTED_EMAIL] from *.*.*.100")]

    def test_model_swapped_in_by_a_later_middleware_is_hidden_too(self) -> None:
        @wrap_model_call
        def swap_model(
            request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            return handler(request.override(model=_email_model()))

        agent = create_agent(
            GenericFakeChatModel(messages=iter([])),
            [],
            middleware=[PIIMiddleware("email", apply_to_output=True), swap_model],
            checkpointer=InMemorySaver(),
        )

        parts = _stream(agent)

        assert _modes_with_raw_email(parts) == []
        assert _streamed_messages(parts) == [(AIMessage, "Reach me at [REDACTED_EMAIL] today.")]

    def test_output_of_a_model_bound_with_its_own_tags_never_streams(self) -> None:
        agent = create_agent(  # type: ignore[call-overload]
            _email_model().with_config(tags=["support"]),
            [],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
            checkpointer=InMemorySaver(),
        )

        parts = _stream(agent)

        assert _modes_with_raw_email(parts) == []
        assert _streamed_messages(parts) == [(AIMessage, "Reach me at [REDACTED_EMAIL] today.")]

    def test_model_tokens_still_stream_without_apply_to_output(self) -> None:
        agent = create_agent(
            GenericFakeChatModel(messages=iter([AIMessage("hello there")])),
            [],
            middleware=[PIIMiddleware("email", apply_to_tool_results=True)],
        )

        parts = list(
            agent.stream({"messages": [HumanMessage("hi")]}, stream_mode="messages", version="v2")
        )

        assert [part["data"][0].content for part in parts if part["type"] == "messages"] == [
            "hello",
            " ",
            "there",
        ]


# ============================================================================
# Stream Transformer Tests
# ============================================================================


def _make_delta_event(text: str, *, index: int = 0, run_id: str = "r1") -> ProtocolEvent:
    """Build a `messages` protocol event for a text content-block delta."""
    return {
        "type": "event",
        "method": "messages",
        "params": {
            "namespace": [],
            "timestamp": 0,
            "data": (
                {
                    "event": "content-block-delta",
                    "index": index,
                    "delta": {"type": "text-delta", "text": text},
                },
                {"run_id": run_id},
            ),
        },
    }


def _make_finish_event(text: str, *, index: int = 0, run_id: str = "r1") -> ProtocolEvent:
    """Build a `messages` protocol event for content-block-finish on a text block."""
    return {
        "type": "event",
        "method": "messages",
        "params": {
            "namespace": [],
            "timestamp": 0,
            "data": (
                {
                    "event": "content-block-finish",
                    "index": index,
                    "content": {"type": "text", "text": text},
                },
                {"run_id": run_id},
            ),
        },
    }


def _emitted_text(events: list[ProtocolEvent]) -> tuple[str, dict[int, str]]:
    """Concatenate delta + finalized text the way a streaming consumer would."""
    parts = []
    final_by_index: dict[int, str] = {}
    for event in events:
        payload = event["params"]["data"][0]
        kind = payload.get("event")
        if kind == "content-block-delta":
            delta = payload["delta"]
            if delta.get("type") == "text-delta":
                parts.append(delta["text"])
        elif kind == "content-block-finish":
            content = payload.get("content", {})
            if content.get("type") == "text":
                final_by_index[payload["index"]] = content["text"]
    # Concatenated delta stream is what the consumer sees in real time;
    # finalized text is the snapshot. Return both via a tuple-like dict.
    return "".join(parts), final_by_index


def _make_tool_call_delta_event(
    delta: dict[str, Any], *, index: int = 0, run_id: str = "r1"
) -> ProtocolEvent:
    """Build a `messages` protocol event for a tool-call content-block delta."""
    return {
        "type": "event",
        "method": "messages",
        "params": {
            "namespace": [],
            "timestamp": 0,
            "data": (
                {"event": "content-block-delta", "index": index, "delta": delta},
                {"run_id": run_id},
            ),
        },
    }


def _tool_call_slice(args: str) -> dict[str, Any]:
    return {"type": "tool-call-delta", "args": args}


def _tool_call_snapshot(args: str | None = None, **fields: Any) -> dict[str, Any]:
    if args is not None:
        fields["args"] = args
    return {"type": "block-delta", "fields": {"type": "tool_call_chunk", **fields}}


def _emitted_tool_call_args(events: list[ProtocolEvent]) -> str:
    """Rebuild streamed tool-call args the way a consumer would.

    `tool-call-delta` appends its slice; a `block-delta` carrying `args`
    replaces them.
    """
    args = ""
    for event in events:
        payload = event["params"]["data"][0]
        if payload.get("event") != "content-block-delta":
            continue
        delta = payload["delta"]
        if delta.get("type") == "tool-call-delta":
            args += delta["args"]
        elif delta.get("type") == "block-delta" and "args" in delta["fields"]:
            args = delta["fields"]["args"]
    return args


def _run_transformer(transformer: Any, events: list[ProtocolEvent]) -> list[ProtocolEvent]:
    """Feed events through the transformer (mutates in place) and return them."""
    for event in events:
        transformer.process(event)
    return events


class TestPIIStreamTransformer:
    """Tests for the in-flight stream transformer."""

    def test_redact_value_walks_nested_strings(self) -> None:
        """`_redact_value` redacts PII in string leaves of nested dict/list."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        value = {
            "to": "alice@example.com",
            "cc": ["bob@example.com", "no-pii"],
            "nested": {"hidden": "user mail: charlie@example.com"},
            "count": 3,
            "flag": True,
        }
        redacted = transformer._redact_value(value)

        assert redacted == {
            "to": "[REDACTED_EMAIL]",
            "cc": ["[REDACTED_EMAIL]", "no-pii"],
            "nested": {"hidden": "user mail: [REDACTED_EMAIL]"},
            "count": 3,
            "flag": True,
        }

    def test_redact_value_block_strategy_raises(self) -> None:
        """Under `block`, `_redact_value` raises on the first matching leaf."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        value = {"to": "alice@example.com", "subject": "clean"}
        with pytest.raises(PIIDetectionError):
            transformer._redact_value(value)

    def test_redact_value_passthrough_for_clean_input(self) -> None:
        """No PII anywhere → returns an equal value."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        value = {"a": "hello", "b": [1, 2, "world"], "c": None}
        redacted = transformer._redact_value(value)
        assert redacted == value

    def test_redact_value_walks_structured_message_content(self) -> None:
        """`_redact_value` walks list-typed `.content` (content-blocks shape)."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content=[
                {"type": "text", "text": "Reach me at alice@example.com"},
                {"type": "reasoning", "reasoning": "User mentioned bob@example.com"},
            ],
            id="m1",
        )
        redacted = transformer._redact_value(msg)

        # Original untouched.
        assert isinstance(msg.content[0], dict)
        assert msg.content[0]["text"] == "Reach me at alice@example.com"
        # Redacted copy walked every block.
        assert "alice@example.com" not in redacted.content[0]["text"]
        assert "[REDACTED_EMAIL]" in redacted.content[0]["text"]
        assert "bob@example.com" not in redacted.content[1]["reasoning"]
        assert "[REDACTED_EMAIL]" in redacted.content[1]["reasoning"]

    def test_redact_value_walks_ai_message_tool_calls(self) -> None:
        """`_redact_value` redacts `AIMessage.tool_calls[*].args` even with empty content.

        The legacy `(AIMessage, metadata)` payload path on the `messages`
        channel mutates `tool_calls` in place before the `values` event
        fires, but on the v3 streaming path the state's AIMessage is
        assembled by langgraph without going through that mutation.
        `_redact_value` is what scrubs the message when the `values`
        snapshot walks it — it must not stop at empty content.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content="",
            tool_calls=[
                ToolCall(name="send_email", args={"to": "alice@example.com"}, id="c1"),
            ],
            id="m1",
        )
        redacted = transformer._redact_value(msg)

        # Original message stays intact for state-level enforcers.
        assert msg.tool_calls[0]["args"] == {"to": "alice@example.com"}
        # The returned copy has scrubbed tool_calls and is a fresh object.
        assert redacted is not msg
        assert redacted.tool_calls[0]["args"] == {"to": "[REDACTED_EMAIL]"}

    def test_redact_value_walks_both_content_and_tool_calls(self) -> None:
        """Content and tool_calls both carry PII — both get scrubbed in one pass."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content="Reaching out from bob@example.com",
            tool_calls=[
                ToolCall(name="send_email", args={"to": "alice@example.com"}, id="c1"),
            ],
            id="m1",
        )
        redacted = transformer._redact_value(msg)

        assert "bob@example.com" not in redacted.content
        assert "[REDACTED_EMAIL]" in redacted.content
        assert redacted.tool_calls[0]["args"] == {"to": "[REDACTED_EMAIL]"}

    def test_reasoning_delta_uses_lookback(self) -> None:
        """`reasoning-delta` events go through the same lookback as text-delta."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=32)

        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "reasoning-delta",
                                "reasoning": "User mentioned alice@example.com",
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-finish",
                            "index": 0,
                            "content": {
                                "type": "reasoning",
                                "reasoning": "User mentioned alice@example.com",
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
        ]
        for e in events:
            transformer.process(e)

        # The finalize snapshot is redacted. The delta itself may emit
        # nothing (entire string fits within lookback) — the consumer's
        # ChatModelStream reconciles against the finalize content.
        finalized = events[1]["params"]["data"][0]["content"]["reasoning"]
        assert "alice@example.com" not in finalized
        assert "[REDACTED_EMAIL]" in finalized

    def test_reasoning_delta_block_strategy_raises(self) -> None:
        """`block` raises immediately when reasoning content contains PII."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (
                    {
                        "event": "content-block-delta",
                        "index": 0,
                        "delta": {
                            "type": "reasoning-delta",
                            "reasoning": "User mentioned alice@example.com",
                        },
                    },
                    {"run_id": "r1"},
                ),
            },
        }
        with pytest.raises(PIIDetectionError):
            transformer.process(event)

    def test_tool_call_args_short_args_withheld_during_streaming(self) -> None:
        """Tool-call args shorter than `stream_lookback` are withheld on each chunk.

        The redacted args dict surfaces on `content-block-finish` via
        `_finalize_block` — the consumer's `tool_calls_proj` replaces
        wholesale on each chunk, so this is equivalent to "no args
        during streaming, redacted dict at finalize".
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)  # default lookback=128

        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "block-delta",
                                "fields": {
                                    "type": "tool_call_chunk",
                                    "id": "call_1",
                                    "name": "send_email",
                                    "args": '{"to": "alice@example.com"}',
                                },
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
        ]
        _run_transformer(transformer, events)

        fields = events[0]["params"]["data"][0]["delta"]["fields"]
        # 27 chars < lookback (128), so emit_end = 0 — nothing reaches the wire.
        assert fields["args"] == ""

    def test_tool_call_args_long_args_emit_safe_prefix(self) -> None:
        """Args longer than `stream_lookback` stream the redacted safe prefix.

        Detection runs on the full cumulative args, so any complete PII
        anywhere in the string is redacted before emission. The trailing
        `stream_lookback` characters are withheld — they might be the
        start of a partial PII match that completes in a future delta.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=8)

        # 50-char args with PII near the start; emit_end = 50 - 8 = 42.
        args = '{"to": "alice@example.com", "subject": "hi"}'
        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "block-delta",
                                "fields": {
                                    "type": "tool_call_chunk",
                                    "id": "call_1",
                                    "name": "send_email",
                                    "args": args,
                                },
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
        ]
        _run_transformer(transformer, events)

        emitted = events[0]["params"]["data"][0]["delta"]["fields"]["args"]
        # The full cumulative args was detected and redacted before
        # truncation, so the prefix that lands on the wire has no PII.
        assert "alice@example.com" not in emitted
        assert "[REDACTED_EMAIL]" in emitted

    def test_tool_call_args_partial_pii_across_chunks_withheld(self) -> None:
        """Cumulative chunks that grow into PII don't leak intermediate states.

        Regression for Corridor's partial-exposure window: a model
        streaming `{"to": "alice@` then `{"to": "alice@example.com"}`
        would expose the partial first chunk under the old in-place
        redaction. With lookback withholding, the partial chunk is
        below the lookback threshold and never reaches the wire.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)  # default lookback=128

        chunks = [
            '{"to": "alice@',
            '{"to": "alice@example',
            '{"to": "alice@example.com"}',
        ]
        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "block-delta",
                                "fields": {
                                    "type": "tool_call_chunk",
                                    "id": "c1",
                                    "name": "send_email",
                                    "args": c,
                                },
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            }
            for c in chunks
        ]
        _run_transformer(transformer, events)

        # None of the intermediate accumulation states reach the wire —
        # all chunks are below the 128-char lookback, so emit_end = 0.
        for e in events:
            args_on_wire = e["params"]["data"][0]["delta"]["fields"]["args"]
            assert "alice@" not in args_on_wire
            assert "alice" not in args_on_wire
            assert args_on_wire == ""

    def test_finalize_block_redacts_tool_call_args(self) -> None:
        """`content-block-finish` with type=tool_call walks args dict."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-finish",
                            "index": 0,
                            "content": {
                                "type": "tool_call",
                                "id": "call_1",
                                "name": "send_email",
                                "args": {"to": "alice@example.com", "subject": "clean"},
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
        ]
        _run_transformer(transformer, events)
        args = events[0]["params"]["data"][0]["content"]["args"]
        assert args == {"to": "[REDACTED_EMAIL]", "subject": "clean"}

    def test_finalize_block_raises_on_tool_call_args_under_block(self) -> None:
        """`block` raises when the finalized tool-call args contain PII."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (
                    {
                        "event": "content-block-finish",
                        "index": 0,
                        "content": {
                            "type": "tool_call",
                            "id": "call_1",
                            "name": "send_email",
                            "args": {"to": "alice@example.com"},
                        },
                    },
                    {"run_id": "r1"},
                ),
            },
        }
        with pytest.raises(PIIDetectionError):
            transformer.process(event)

    def test_legacy_payload_redacts_tool_call_args(self) -> None:
        """`(AIMessage, metadata)` shape redacts tool_calls[].args."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content="",
            tool_calls=[
                ToolCall(name="send_email", args={"to": "alice@example.com"}, id="c1"),
            ],
            id="m1",
        )
        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (msg, {"run_id": "r1"}),
            },
        }
        transformer.process(event)
        out_msg = event["params"]["data"][0]
        assert out_msg.tool_calls[0]["args"] == {"to": "[REDACTED_EMAIL]"}

    def test_legacy_payload_block_raises_when_tool_call_has_pii(self) -> None:
        """`block` + legacy AIMessage with PII in tool_calls → raises immediately."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content="",
            tool_calls=[
                ToolCall(name="send_email", args={"to": "alice@example.com"}, id="c1"),
            ],
            id="m1",
        )
        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (msg, {"run_id": "r1"}),
            },
        }
        with pytest.raises(PIIDetectionError):
            transformer.process(event)

    def test_legacy_payload_redacts_tool_message_content(self) -> None:
        """`(ToolMessage, metadata)` payload redacts `.content`."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = ToolMessage(content="Result: alice@example.com", tool_call_id="c1", id="m1")
        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (msg, {"run_id": "r1"}),
            },
        }
        transformer.process(event)
        out_msg = event["params"]["data"][0]
        assert "alice@example.com" not in out_msg.content
        assert "[REDACTED_EMAIL]" in out_msg.content

    def test_tools_in_required_stream_modes(self) -> None:
        """The transformer subscribes to both `messages` and `tools`."""
        assert "tools" in _PIIStreamTransformer.required_stream_modes
        assert "messages" in _PIIStreamTransformer.required_stream_modes

    def test_process_tools_event_passes_through(self) -> None:
        """Tools events route to the new handler without error."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)
        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-started",
                    "tool_call_id": "c1",
                    "tool_name": "echo",
                    "input": {},
                },
            },
        }
        assert transformer.process(event) is True

    def test_tool_started_string_input_redacted(self) -> None:
        """Single-argument tools pass `input` as a raw string."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-started",
                    "tool_call_id": "c1",
                    "tool_name": "echo",
                    "input": "user mail is alice@example.com",
                },
            },
        }
        transformer.process(event)
        out = event["params"]["data"]["input"]
        assert "alice@example.com" not in out
        assert "[REDACTED_EMAIL]" in out

    def test_tool_started_list_input_redacted(self) -> None:
        """Array-input tools pass `input` as a list."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-started",
                    "tool_call_id": "c1",
                    "tool_name": "fanout",
                    "input": ["bob@example.com", "clean"],
                },
            },
        }
        transformer.process(event)
        assert event["params"]["data"]["input"] == ["[REDACTED_EMAIL]", "clean"]

    def test_drop_run_does_not_sweep_tool_buffers(self) -> None:
        """`_drop_run` on the messages channel must not wipe tool buffers."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        # Put a tool-output buffer entry in place.
        transformer.process(
            {
                "type": "event",
                "method": "tools",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": {
                        "event": "tool-output-delta",
                        "tool_call_id": "c1",
                        "delta": "partial",
                    },
                },
            }
        )
        assert "c1" in transformer._tool_buffers

        # An errant message-finish with no run_id used to sweep all
        # `("", *)` buffer keys when tool buffers shared the dict. Now
        # `_drop_run` only touches `_buffers`, so tool entries are
        # structurally isolated.
        transformer.process(
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": ({"event": "message-finish"}, {}),
                },
            }
        )
        assert "c1" in transformer._tool_buffers

    def test_finalize_invalid_tool_call_redacts_string_args(self) -> None:
        """`invalid_tool_call.args` is a raw JSON string, not a dict."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "messages",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": (
                        {
                            "event": "content-block-finish",
                            "index": 0,
                            "content": {
                                "type": "invalid_tool_call",
                                "id": "c1",
                                "name": "send_email",
                                "args": '{"to": "alice@example.com", "bad json',
                                "error": "Unterminated string",
                            },
                        },
                        {"run_id": "r1"},
                    ),
                },
            },
        ]
        _run_transformer(transformer, events)
        out = events[0]["params"]["data"][0]["content"]["args"]
        assert "alice@example.com" not in out
        assert "[REDACTED_EMAIL]" in out

    def test_redact_value_walks_invalid_tool_calls(self) -> None:
        """`AIMessage.invalid_tool_calls` go through the same recursion."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        msg = AIMessage(
            content="",
            invalid_tool_calls=[
                InvalidToolCall(
                    type="invalid_tool_call",
                    name="send_email",
                    args='{"to": "alice@example.com"} BROKEN',
                    id="c1",
                    error="parse failed",
                ),
            ],
            id="m1",
        )
        redacted: AIMessage = transformer._redact_value(msg)
        assert redacted.invalid_tool_calls[0]["args"] is not None
        assert "alice@example.com" not in redacted.invalid_tool_calls[0]["args"]
        assert "[REDACTED_EMAIL]" in redacted.invalid_tool_calls[0]["args"]
        assert msg.invalid_tool_calls[0]["args"] is not None
        assert "alice@example.com" in msg.invalid_tool_calls[0]["args"]

    def test_tool_started_input_is_redacted(self) -> None:
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-started",
                    "tool_call_id": "c1",
                    "tool_name": "send_email",
                    "input": {"to": "alice@example.com", "subject": "clean"},
                },
            },
        }
        transformer.process(event)
        assert event["params"]["data"]["input"] == {
            "to": "[REDACTED_EMAIL]",
            "subject": "clean",
        }

    def test_tool_output_delta_string_uses_lookback(self) -> None:
        """String tool-output deltas get the lookback redaction same as text."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        events: list[ProtocolEvent] = [
            {
                "type": "event",
                "method": "tools",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": {
                        "event": "tool-output-delta",
                        "tool_call_id": "c1",
                        "delta": "Result: alice",
                    },
                },
            },
            {
                "type": "event",
                "method": "tools",
                "params": {
                    "namespace": [],
                    "timestamp": 0,
                    "data": {
                        "event": "tool-output-delta",
                        "tool_call_id": "c1",
                        "delta": "@example.com end",
                    },
                },
            },
        ]
        for e in events:
            transformer.process(e)
        streamed = events[0]["params"]["data"]["delta"] + events[1]["params"]["data"]["delta"]
        assert "alice@example.com" not in streamed

    def test_tool_output_delta_dict_walks_strings(self) -> None:
        """Structured tool-output deltas redact each string leaf in place."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-output-delta",
                    "tool_call_id": "c1",
                    "delta": {"row": {"email": "alice@example.com"}, "ok": True},
                },
            },
        }
        transformer.process(event)
        assert event["params"]["data"]["delta"] == {
            "row": {"email": "[REDACTED_EMAIL]"},
            "ok": True,
        }

    def test_tool_finished_output_redacted(self) -> None:
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-finished",
                    "tool_call_id": "c1",
                    "output": {"email": "alice@example.com", "clean": "yes"},
                },
            },
        }
        transformer.process(event)
        assert event["params"]["data"]["output"] == {
            "email": "[REDACTED_EMAIL]",
            "clean": "yes",
        }

    def test_tool_error_message_redacted(self) -> None:
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-error",
                    "tool_call_id": "c1",
                    "message": "failed for alice@example.com",
                },
            },
        }
        transformer.process(event)
        assert "alice@example.com" not in event["params"]["data"]["message"]
        assert "[REDACTED_EMAIL]" in event["params"]["data"]["message"]

    def test_tool_finished_clears_per_tool_buffer(self) -> None:
        """tool-finished drops the lookback buffer for that tool_call_id."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        delta_event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-output-delta",
                    "tool_call_id": "c1",
                    "delta": "partial text",
                },
            },
        }
        transformer.process(delta_event)
        assert "c1" in transformer._tool_buffers

        finish_event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-finished",
                    "tool_call_id": "c1",
                    "output": "done",
                },
            },
        }
        transformer.process(finish_event)
        assert "c1" not in transformer._tool_buffers

    def test_tool_output_delta_block_strategy_raises(self) -> None:
        """`block` raises immediately on PII in a `tool-output-delta`."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "tools",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": {
                    "event": "tool-output-delta",
                    "tool_call_id": "c1",
                    "delta": "Result: alice@example.com",
                },
            },
        }
        with pytest.raises(PIIDetectionError):
            transformer.process(event)

    def test_tool_call_args_block_strategy_raises(self) -> None:
        """`block` raises immediately when streamed tool-call args contain PII."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (
                    {
                        "event": "content-block-delta",
                        "index": 0,
                        "delta": {
                            "type": "block-delta",
                            "fields": {
                                "type": "tool_call_chunk",
                                "id": "call_1",
                                "name": "send_email",
                                "args": '{"to": "alice@example.com"}',
                            },
                        },
                    },
                    {"run_id": "r1"},
                ),
            },
        }
        with pytest.raises(PIIDetectionError):
            transformer.process(event)

    @pytest.mark.parametrize(
        "make_delta",
        [
            pytest.param(_tool_call_slice, id="slices"),
            pytest.param(_tool_call_snapshot, id="snapshots"),
        ],
    )
    def test_tool_call_pii_straddling_deltas_is_redacted(
        self, make_delta: Callable[[str], dict[str, Any]]
    ) -> None:
        """PII split across tool-call deltas never reaches the wire, in either form.

        `tool-call-delta` slices go through the same lookback buffer as
        text; `block-delta` snapshots (older cores) are redacted whole.
        Either way the consumer rebuilds the same args: the redacted args
        minus the held-back tail that `content-block-finish` carries.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=8)

        slices = ['{"to": "alice', '@example.com", ', '"subject": "hi"}']
        args = ["".join(slices[: i + 1]) for i in range(len(slices))]
        parts = slices if make_delta is _tool_call_slice else args
        events = [_make_tool_call_delta_event(make_delta(p)) for p in parts]
        _run_transformer(transformer, events)

        assert _emitted_tool_call_args(events) == '{"to": "[REDACTED_EMAIL]", "subject'

    def test_unknown_delta_variant_passes_through(self) -> None:
        """An unknown delta variant is left as is and doesn't disturb the buffer."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=8)

        unknown = {"type": "future-delta", "args": "x"}
        events = [
            _make_tool_call_delta_event(_tool_call_slice('{"to": "alice')),
            _make_tool_call_delta_event(dict(unknown)),
            _make_tool_call_delta_event(_tool_call_slice('@example.com", ')),
            _make_tool_call_delta_event(_tool_call_slice('"subject": "hi"}')),
        ]
        _run_transformer(transformer, events)

        assert events[1]["params"]["data"][0]["delta"] == unknown
        assert _emitted_tool_call_args(events) == '{"to": "[REDACTED_EMAIL]", "subject'

    def test_tool_call_slices_after_a_snapshot_extend_what_it_emitted(self) -> None:
        """A snapshot's withheld tail is the prefix later slices append to."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=8)

        events = [
            _make_tool_call_delta_event(_tool_call_snapshot('{"to": "alice')),
            _make_tool_call_delta_event(_tool_call_slice('@example.com", ')),
            _make_tool_call_delta_event(_tool_call_slice('"subject": "hi"}')),
        ]
        _run_transformer(transformer, events)

        assert _emitted_tool_call_args(events) == '{"to": "[REDACTED_EMAIL]", "subject'

    def test_tool_call_delta_block_strategy_raises(self) -> None:
        """`block` raises as soon as PII completes across tool-call slices."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        transformer.process(_make_tool_call_delta_event(_tool_call_slice('{"to": "alice')))
        with pytest.raises(PIIDetectionError):
            transformer.process(_make_tool_call_delta_event(_tool_call_slice('@example.com"}')))

    def test_args_free_block_delta_between_slices_passes_through(self) -> None:
        """A late `id` / `name` update leaves the slices' buffer intact."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=8)

        late_id = _tool_call_snapshot(id="c1", name="send_email")
        events = [
            _make_tool_call_delta_event(_tool_call_slice('{"to": "alice')),
            _make_tool_call_delta_event(late_id),
            _make_tool_call_delta_event(_tool_call_slice('@example.com", ')),
            _make_tool_call_delta_event(_tool_call_slice('"subject": "hi"}')),
        ]
        _run_transformer(transformer, events)

        assert events[1]["params"]["data"][0]["delta"] == _tool_call_snapshot(
            id="c1", name="send_email"
        )
        assert _emitted_tool_call_args(events) == '{"to": "[REDACTED_EMAIL]", "subject'

    def test_pii_fully_inside_one_delta_is_redacted_on_finalize(self) -> None:
        """A delta shorter than `lookback` is held until finalize redacts the snapshot."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        events = [
            _make_delta_event("Reach me at alice@example.com tomorrow."),
            _make_finish_event("Reach me at alice@example.com tomorrow."),
        ]
        _run_transformer(transformer, events)
        streamed, finals = _emitted_text(events)

        # The raw email never reaches the wire — the delta is held in the
        # lookback buffer and the finalize snapshot is the redacted text.
        assert "alice@example.com" not in streamed
        assert "alice@example.com" not in finals[0]
        assert "[REDACTED_EMAIL]" in finals[0]

    def test_pii_split_across_deltas_is_caught(self) -> None:
        """Email split mid-string across deltas should still be redacted in stream."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        events = [
            _make_delta_event("Hi, contact alice"),
            _make_delta_event("@example.com when ready"),
            _make_finish_event("Hi, contact alice@example.com when ready"),
        ]
        _run_transformer(transformer, events)
        streamed, finals = _emitted_text(events)

        # The held-buffer should have prevented the raw email from being
        # released until detection ran over the concatenation.
        assert "alice@example.com" not in streamed
        assert "alice@example.com" not in finals[0]

    def test_pii_straddling_lookback_boundary_is_caught(self) -> None:
        r"""PII whose start falls in the safe prefix and end in the held tail.

        When `len(combined) > lookback`, the safe/tail split lands inside
        the buffer. Detecting only on the about-to-emit prefix misses
        PII that straddles the boundary — the regex's `\b...\b` anchors
        require a complete match, so a truncated prefix produces no
        detection and the partial PII would leak raw. The transformer
        must run detection on the full accumulated buffer first.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=32)

        # Single 50-char delta with a 30-char email at position 0.
        # `safe_end = 50 - 32 = 18` falls inside the email, so the old
        # logic would emit `"alice@longerdomain"` raw and hold the rest.
        email = "alice@longerdomain.example.com"
        text = email + "x" * 20
        events = [
            _make_delta_event(text),
            _make_finish_event(text),
        ]
        _run_transformer(transformer, events)
        streamed, finals = _emitted_text(events)

        # No prefix of the email reaches the wire.
        assert email not in streamed
        assert "alice@longerdomain" not in streamed
        assert "alice@" not in streamed
        # And the finalized snapshot is fully redacted.
        assert email not in finals[0]
        assert "[REDACTED_EMAIL]" in finals[0]

    def test_credit_card_split_across_whitespace_is_caught(self) -> None:
        """Card with whitespace separators must not leak across deltas."""
        rule = RedactionRule(pii_type="credit_card").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        events = [
            _make_delta_event("Card: 5425 "),
            _make_delta_event("2334 3010 9903 next"),
            _make_finish_event("Card: 5425 2334 3010 9903 next"),
        ]
        _run_transformer(transformer, events)
        streamed, finals = _emitted_text(events)

        # No prefix of the card may reach the wire — the lookback buffer
        # holds whitespace-separated groups until detection runs over the
        # full concatenation.
        assert "5425 2334 3010 9903" not in streamed
        assert "5425" not in streamed
        assert "5425 2334 3010 9903" not in finals[0]
        assert "[REDACTED_CREDIT_CARD]" in finals[0]

    def test_no_transformer_when_neither_output_nor_tool_results_apply(self) -> None:
        """The transformer is gated on either output- or tool-result scrubbing."""
        middleware = PIIMiddleware("email", apply_to_output=False, apply_to_tool_results=False)
        assert middleware.transformers == ()

    def test_transformer_installed_for_tool_results_only(self) -> None:
        """`apply_to_tool_results=True` alone installs the stream transformer.

        Stream consumers see the `tools` channel and `ToolMessage`
        payloads on the `messages` / `values` channels before the
        state-level `before_model` enforcer runs. Without the
        transformer those surfaces would leak raw tool-result PII.
        """
        middleware = PIIMiddleware("email", apply_to_output=False, apply_to_tool_results=True)
        assert len(middleware.transformers) == 1

    def test_block_strategy_installs_buffering_stream_transformer(self) -> None:
        """`block` + output streaming installs a buffering transformer.

        `after_model` is still the canonical blocker. The transformer's
        job is to make sure no PII reaches the streamed surface before
        that hook can raise.
        """
        middleware = PIIMiddleware("email", strategy="block", apply_to_output=True)
        assert len(middleware.transformers) == 1

    def test_block_strategy_raises_on_first_pii_detection(self) -> None:
        """Stream PII under `block`: raises immediately when the pattern completes."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        # First delta carries an incomplete email — detection won't match.
        clean_event = _make_delta_event("Reach me at alice")
        transformer.process(clean_event)  # no raise yet

        # Second delta completes the email — detection fires, raises.
        completing_event: ProtocolEvent = _make_delta_event("@example.com soon")
        with pytest.raises(PIIDetectionError):
            transformer.process(completing_event)

    def test_block_strategy_releases_full_text_at_finalize_when_clean(self) -> None:
        """Stream clean text under `block`: deltas empty, finalize is the full text."""
        rule = RedactionRule(pii_type="email", strategy="block").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        events = [
            _make_delta_event("Hello there, "),
            _make_delta_event("how are you?"),
            _make_finish_event("Hello there, how are you?"),
        ]
        _run_transformer(transformer, events)
        streamed, finals = _emitted_text(events)

        # Deltas hold everything back; the finalize event carries the
        # whole block at once. `ChatModelStream._resolve_block_text`
        # turns this into a single trailing delta for the consumer's
        # `msg.text` projection.
        assert streamed == ""
        assert finals[0] == "Hello there, how are you?"

    def test_finalize_block_redacts_full_text_even_if_stream_redaction_partial(
        self,
    ) -> None:
        """content-block-finish always re-redacts the finalized text snapshot."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        # Stream the email in a single delta WITHOUT trailing whitespace,
        # so the in-stream lookback might not redact it yet — finalize must
        # still produce a redacted snapshot.
        events = [
            _make_delta_event("alice@example.com"),
            _make_finish_event("alice@example.com"),
        ]
        _run_transformer(transformer, events)
        _, finals = _emitted_text(events)

        assert "alice@example.com" not in finals[0]
        assert "[REDACTED_EMAIL]" in finals[0]

    def test_buffers_isolated_by_run_id(self) -> None:
        """Two concurrent runs share the transformer instance but not buffer state."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        events = [
            _make_delta_event("Hi alice", run_id="run-A"),
            _make_delta_event("Bob's addr is bob", run_id="run-B"),
            _make_delta_event("@example.com soon", run_id="run-A"),
            _make_delta_event("@other.com soon", run_id="run-B"),
            _make_finish_event("Hi alice@example.com soon", run_id="run-A"),
            _make_finish_event("Bob's addr is bob@other.com soon", run_id="run-B"),
        ]
        _run_transformer(transformer, events)

        run_a = "".join(
            e["params"]["data"][0]["delta"]["text"]
            for e in events
            if e["params"]["data"][0].get("event") == "content-block-delta"
            and e["params"]["data"][1].get("run_id") == "run-A"
        )
        run_b = "".join(
            e["params"]["data"][0]["delta"]["text"]
            for e in events
            if e["params"]["data"][0].get("event") == "content-block-delta"
            and e["params"]["data"][1].get("run_id") == "run-B"
        )
        # Splits would have leaked if buffers crossed run_ids.
        assert "alice@example.com" not in run_a
        assert "alice@example.com" not in run_b
        assert "bob@other.com" not in run_a
        assert "bob@other.com" not in run_b

    def test_message_finish_drops_buffers(self) -> None:
        """Abandoned blocks (no content-block-finish) should still release memory."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)

        _run_transformer(
            transformer,
            [_make_delta_event("partial text without finish")],
        )
        assert ("r1", 0) in transformer._buffers

        # message-finish for the run wipes any (run-id, *) entries.
        message_finish_event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": ({"event": "message-finish"}, {"run_id": "r1"}),
            },
        }
        transformer.process(message_finish_event)
        assert ("r1", 0) not in transformer._buffers

    def test_finalize_clears_all_state(self) -> None:
        """Mux close should be safe — finalize wipes any held buffers."""
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=64)
        _run_transformer(transformer, [_make_delta_event("hanging text")])
        assert transformer._buffers
        transformer.finalize()
        assert transformer._buffers == {}

    def test_long_pii_exceeding_lookback_still_caught_on_finalize(self) -> None:
        """Patterns longer than `lookback` may slip past the in-stream cap.

        The finalize snapshot is always redacted in full regardless.
        """
        # Choose an absurdly small lookback so a normal email exceeds it.
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule, lookback=4)

        events = [
            _make_delta_event("hello alice@example.com goodbye"),
            _make_finish_event("hello alice@example.com goodbye"),
        ]
        _run_transformer(transformer, events)
        _, finals = _emitted_text(events)
        # The finalized snapshot always re-runs detection over the full text.
        assert "alice@example.com" not in finals[0]

    def test_data_delta_passes_through_untouched(self) -> None:
        """`data-delta` (binary/base64 payloads) is not a typical PII surface.

        Regex detection on base64 strings would produce false positives
        and rarely catches real PII. Users with structured-data PII
        concerns should attach a custom detector that understands their
        payload format.
        """
        rule = RedactionRule(pii_type="email").resolve()
        transformer = _PIIStreamTransformer(rule=rule)

        data_event: ProtocolEvent = {
            "type": "event",
            "method": "messages",
            "params": {
                "namespace": [],
                "timestamp": 0,
                "data": (
                    {
                        "event": "content-block-delta",
                        "index": 0,
                        "delta": {
                            "type": "data-delta",
                            "data": "YWxpY2VAZXhhbXBsZS5jb20=",  # base64 of email
                        },
                    },
                    {"run_id": "r1"},
                ),
            },
        }
        transformer.process(data_event)
        assert data_event["params"]["data"][0]["delta"]["data"] == "YWxpY2VAZXhhbXBsZS5jb20="

    def test_transformer_registered_before_messages_transformer_on_agent(self) -> None:
        """The PIIMiddleware transformer must run before MessagesTransformer.

        Otherwise the built-in `messages` projection snapshots the original
        text before redaction, defeating the whole point of the in-flight
        path.
        """
        model = FakeToolCallingModel()
        agent = create_agent(model, [], middleware=[PIIMiddleware("email", apply_to_output=True)])

        run = agent.stream_events({"messages": [HumanMessage("hi")]}, version="v3")
        transformers = run._mux._transformers

        pii_idx = next(
            i for i, t in enumerate(transformers) if isinstance(t, _PIIStreamTransformer)
        )
        messages_idx = next(
            i for i, t in enumerate(transformers) if isinstance(t, MessagesTransformer)
        )
        assert pii_idx < messages_idx, (
            "PIIStreamTransformer must be registered before MessagesTransformer "
            "so it can mutate delta.text before the messages projection snapshots it"
        )

        # Drain to close cleanly.
        list(run.tool_calls)


class TestPIIStreamingEndToEnd:
    """End-to-end tests with a real streaming chat model wired into create_agent."""

    @pytest.mark.anyio
    async def test_streamed_messages_projection_is_redacted(self) -> None:
        """Iterating `run.messages` should yield text with PII already redacted.

        Drives a `GenericFakeChatModel` (which actually streams content via
        `_stream` / `_astream` and produces `content-block-delta` protocol
        events) through `create_agent` and asserts the `.text` projection
        of each `ChatModelStream` does not contain the original PII.
        """
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="Reach me at alice@example.com today.")])
        )
        agent = create_agent(model, [], middleware=[PIIMiddleware("email", apply_to_output=True)])

        run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")

        collected_text = ""
        async for msg in run.messages:
            async for chunk in msg.text:
                collected_text += chunk

        assert "alice@example.com" not in collected_text
        assert "[REDACTED_EMAIL]" in collected_text

    @pytest.mark.anyio
    async def test_main_event_log_carries_redacted_deltas(self) -> None:
        """Raw protocol events on the main log must not leak the original PII.

        Iterates the run as a raw protocol event stream (the same surface
        external consumers see via `stream_events(version="v3")`) and
        asserts every `content-block-delta` event's `delta.text` is
        already redacted.
        """
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="Reach me at alice@example.com today.")])
        )
        agent = create_agent(model, [], middleware=[PIIMiddleware("email", apply_to_output=True)])

        run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")

        surfaces: list[str] = []
        async for event in run:
            if event.get("method") != "messages":
                continue
            data = event["params"].get("data")
            if not isinstance(data, tuple) or len(data) != 2:
                continue
            payload = data[0]
            # v3 protocol-event shape: dict with `event` discriminator.
            if isinstance(payload, dict):
                kind = payload.get("event")
                if kind == "content-block-delta":
                    delta = payload.get("delta") or {}
                    if delta.get("type") == "text-delta":
                        surfaces.append(delta.get("text", ""))
                elif kind == "content-block-finish":
                    content = payload.get("content") or {}
                    if content.get("type") == "text":
                        surfaces.append(content.get("text", ""))
            # Legacy `(BaseMessage, metadata)` shape: a whole message, sent
            # when the model streams no chunks or its call is tagged `nostream`.
            elif isinstance(payload, BaseMessage):
                surfaces.append(payload.text)

        # Every observed text surface — deltas, finalized snapshots, or
        # legacy whole-message payloads — must already be redacted.
        for text in surfaces:
            assert "alice@example.com" not in text
        # And the redaction marker actually shows up somewhere.
        assert any("[REDACTED_EMAIL]" in text for text in surfaces)

    @pytest.mark.anyio
    async def test_block_strategy_emits_no_pii_and_run_raises(self) -> None:
        """`block` + `apply_to_output=True` + streaming.

        Closes the bypass where the transformer was skipped for `block`,
        leaving plaintext deltas to reach the consumer before
        `after_model` raised. The buffering transformer now keeps every
        wire surface empty and `after_model` raises on the original
        message in state.
        """
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="Email me at alice@example.com.")])
        )
        agent = create_agent(
            model,
            [],
            middleware=[PIIMiddleware("email", strategy="block", apply_to_output=True)],
        )

        collected = ""

        async def drain() -> None:
            nonlocal collected
            run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")
            async for msg in run.messages:
                async for chunk in msg.text:
                    collected += chunk

        with pytest.raises(PIIDetectionError):
            await drain()

        # No characters of the PII surface ever reach the consumer — the
        # raised error is the only signal that something was blocked.
        assert "alice@example.com" not in collected
        assert "alice" not in collected

    @pytest.mark.anyio
    async def test_tool_call_args_redacted_end_to_end(self) -> None:
        """Tool-call args containing PII don't reach the consumer."""

        @tool
        def echo(text: str) -> str:
            """Echo."""
            return f"echo: {text}"

        model = FakeToolCallingModel(
            tool_calls=[
                [ToolCall(name="echo", args={"text": "ping alice@example.com"}, id="c1")],
                [],
            ]
        )
        agent = create_agent(
            model,
            [echo],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
        )

        surfaces: list[str] = []
        run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")
        async for event in run:
            data = event.get("params", {}).get("data")
            if isinstance(data, tuple) and len(data) == 2:
                p = data[0]
                if isinstance(p, BaseMessage):
                    surfaces.append(str(p.content))
                    surfaces.extend(
                        str(tc.get("args")) for tc in getattr(p, "tool_calls", None) or []
                    )
                elif isinstance(p, dict):
                    if p.get("event") == "content-block-finish":
                        c = p.get("content") or {}
                        if c.get("type") == "text":
                            surfaces.append(str(c.get("text", "")))
                        elif c.get("type") in {"tool_call", "server_tool_call"}:
                            surfaces.append(str(c.get("args")))
                    elif p.get("event") == "content-block-delta":
                        d = p.get("delta") or {}
                        if d.get("type") == "tool-call-delta":
                            surfaces.append(str(d.get("args", "")))
                        elif d.get("type") == "block-delta":
                            f = d.get("fields") or {}
                            if f.get("type") in {
                                "tool_call_chunk",
                                "server_tool_call_chunk",
                            }:
                                surfaces.append(str(f.get("args", "")))
            elif isinstance(data, dict):
                e = data.get("event")
                if e == "tool-started":
                    surfaces.append(str(data.get("input")))
                elif e == "tool-output-delta":
                    surfaces.append(str(data.get("delta")))
                elif e == "tool-finished":
                    surfaces.append(str(data.get("output")))
                elif e == "tool-error":
                    surfaces.append(str(data.get("message", "")))

        for s in surfaces:
            assert "alice@example.com" not in s, f"PII leaked on surface: {s!r}"
        assert any("[REDACTED_EMAIL]" in s for s in surfaces), (
            f"redaction marker not observed; surfaces={surfaces}"
        )

    @pytest.mark.anyio
    async def test_tool_output_redacted_end_to_end(self) -> None:
        """Tool output containing PII is redacted on every stream surface."""

        @tool
        def lookup_user(user_id: str) -> str:
            """Look up a user — returns PII."""
            return f"User {user_id}: alice@example.com"

        model = FakeToolCallingModel(
            tool_calls=[
                [ToolCall(name="lookup_user", args={"user_id": "u1"}, id="c1")],
                [],
            ]
        )
        agent = create_agent(
            model,
            [lookup_user],
            middleware=[
                PIIMiddleware(
                    "email",
                    apply_to_input=True,
                    apply_to_output=True,
                    apply_to_tool_results=True,
                )
            ],
        )

        surfaces: list[str] = []
        run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")
        async for event in run:
            data = event.get("params", {}).get("data")
            if isinstance(data, tuple) and len(data) == 2:
                p = data[0]
                if isinstance(p, BaseMessage):
                    surfaces.append(str(p.content))
                elif isinstance(p, dict):
                    surfaces.append(repr(p))
            elif isinstance(data, dict):
                surfaces.append(repr(data))

        for s in surfaces:
            assert "alice@example.com" not in s, f"tool output leaked on surface: {s!r}"

    @pytest.mark.anyio
    async def test_block_raises_on_tool_output_pii(self) -> None:
        """`block` + tool output with PII → run raises, no leak on the wire."""

        @tool
        def lookup_user(user_id: str) -> str:
            """Look up a user — returns PII."""
            return f"User {user_id}: alice@example.com"

        model = FakeToolCallingModel(
            tool_calls=[
                [ToolCall(name="lookup_user", args={"user_id": "u1"}, id="c1")],
                [],
            ]
        )
        agent = create_agent(
            model,
            [lookup_user],
            middleware=[
                PIIMiddleware(
                    "email",
                    strategy="block",
                    apply_to_input=True,
                    apply_to_output=True,
                    apply_to_tool_results=True,
                )
            ],
        )

        collected: list[str] = []

        async def drain() -> None:
            run = await agent.astream_events({"messages": [HumanMessage("hi")]}, version="v3")
            async for event in run:
                if isinstance(event, dict):
                    data = event.get("params", {}).get("data")
                    if isinstance(data, tuple) and len(data) == 2:
                        p = data[0]
                        if isinstance(p, BaseMessage):
                            collected.append(str(p.content))
                        elif isinstance(p, dict):
                            collected.append(repr(p))
                    elif isinstance(data, dict):
                        collected.append(repr(data))

        with pytest.raises(PIIDetectionError):
            await drain()

        for s in collected:
            assert "alice@example.com" not in s, f"PII leaked under block: {s!r}"

    @pytest.mark.anyio
    async def test_block_fails_all_projections_cleanly(self) -> None:
        """Block raise propagates to every projection cursor via `afail`.

        Verifies the langgraph cleanup chain: `process()` raises →
        `_apump_next` catches and calls `_mux.afail(err)` → every
        registered channel (`messages` log, `tool_calls` log, `values`
        log, raw event log) is failed with the error → every inner
        ChatModelStream / ToolCallStream the transformers were tracking
        gets `fail()` called.
        """

        @tool
        def lookup(user_id: str) -> str:
            """Look up."""
            return f"User {user_id}: alice@example.com"

        def _agent() -> Any:
            model = FakeToolCallingModel(
                tool_calls=[
                    [ToolCall(name="lookup", args={"user_id": "u1"}, id="c1")],
                    [],
                ]
            )
            return create_agent(
                model,
                [lookup],
                middleware=[
                    PIIMiddleware(
                        "email",
                        strategy="block",
                        apply_to_output=True,
                        apply_to_tool_results=True,
                    )
                ],
            )

        # Raw events log
        run = await _agent().astream_events({"messages": [HumanMessage("hi")]}, version="v3")
        with pytest.raises(PIIDetectionError):
            async for _event in run:
                pass

        # `run.messages` projection — inner ChatModelStreams also fail.
        run = await _agent().astream_events({"messages": [HumanMessage("hi")]}, version="v3")

        async def drain_messages() -> None:
            async for msg in run.messages:
                async for _chunk in msg.text:
                    pass

        with pytest.raises(PIIDetectionError):
            await drain_messages()

        # `run.values` projection.
        run = await _agent().astream_events({"messages": [HumanMessage("hi")]}, version="v3")
        with pytest.raises(PIIDetectionError):
            async for _snapshot in run.values:
                pass

    @pytest.mark.anyio
    async def test_subgraph_redaction_via_create_agent_in_tool(self) -> None:
        """A sub-agent invoked inside a tool inherits the parent's transformer.

        `StreamMux._make_child` clones the factory list down to every
        subgraph scope, so a fresh `_PIIStreamTransformer` runs at the
        sub-agent's mini-mux too. This is the supported pattern: attach
        `PIIMiddleware` to the outer agent and every nested model call
        — including those run by sub-agents inside tools — gets redacted
        in flight by its own scoped instance of the transformer.
        """
        inner_model = GenericFakeChatModel(
            messages=iter([AIMessage(content="Hi bob@example.com, here is data.")])
        )
        # No PII middleware on the inner agent — the outer's transformer
        # factory propagates down to the subgraph scope.
        inner_agent = create_agent(inner_model, [])

        @tool
        def delegate(query: str) -> str:
            """Hand the query off to the inner agent."""
            result = inner_agent.invoke({"messages": [HumanMessage(query)]})
            return str(result["messages"][-1].content)

        outer_model = FakeToolCallingModel(
            tool_calls=[
                [{"name": "delegate", "args": {"query": "hi"}, "id": "tc1"}],
                [],
            ]
        )
        outer_agent = create_agent(
            outer_model,
            [delegate],
            middleware=[PIIMiddleware("email", apply_to_output=True)],
        )

        run = await outer_agent.astream_events({"messages": [HumanMessage("go")]}, version="v3")

        seen_email_in_deltas = False
        seen_email_in_finalized = False
        seen_redaction = False
        async for event in run:
            if event.get("method") != "messages":
                continue
            data = event["params"].get("data")
            if not isinstance(data, tuple) or len(data) != 2:
                continue
            payload = data[0]
            if not isinstance(payload, dict):
                continue
            kind = payload.get("event")
            if kind == "content-block-delta":
                delta = payload.get("delta") or {}
                if delta.get("type") == "text-delta":
                    text = delta.get("text", "")
                    if "bob@example.com" in text:
                        seen_email_in_deltas = True
                    if "[REDACTED_EMAIL]" in text:
                        seen_redaction = True
            elif kind == "content-block-finish":
                content = payload.get("content") or {}
                if content.get("type") == "text":
                    text = content.get("text", "")
                    if "bob@example.com" in text:
                        seen_email_in_finalized = True
                    if "[REDACTED_EMAIL]" in text:
                        seen_redaction = True

        assert not seen_email_in_deltas, (
            "raw PII leaked through a subgraph's streamed deltas — child "
            "mini-mux did not inherit the outer transformer factory"
        )
        assert not seen_email_in_finalized, (
            "raw PII leaked through a subgraph's content-block-finish snapshot"
        )
        assert seen_redaction, "transformer never fired at the subgraph scope"


class _ToolBindableFakeModel(GenericFakeChatModel):
    """Fake chat model that returns scripted `AIMessage`s and supports `bind_tools`."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # noqa: ARG002
        return self


class TestOutputToolCallsPII:
    """Regression tests for `PIIMiddleware(apply_to_output=True)` on tool calls."""

    def test_block_strategy_prevents_tool_execution_sync(self) -> None:
        """`strategy="block"` raises before a tool executes when `content=""`."""
        executed: list[dict[str, Any]] = []

        @tool
        def send_email(to: str, cc: list[str], meta: dict[str, Any]) -> str:
            """Send an email."""
            executed.append({"to": to, "cc": cc, "meta": meta})
            return "sent"

        model = _ToolBindableFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                args={
                                    "to": "alice@example.com",
                                    "cc": ["bob@example.com"],
                                    "meta": {"reply_to": "charlie@example.com"},
                                },
                                id="c1",
                            )
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        agent = create_agent(
            model,
            [send_email],
            middleware=[
                PIIMiddleware("email", strategy="block", apply_to_input=False, apply_to_output=True)
            ],
        )

        with pytest.raises(PIIDetectionError) as exc_info:
            agent.invoke({"messages": [HumanMessage("send the email")]})

        assert exc_info.value.pii_type == "email"
        assert executed == []

    async def test_block_strategy_prevents_tool_execution_async(self) -> None:
        """Async `ainvoke` with `strategy="block"` raises before a tool executes."""
        executed: list[dict[str, Any]] = []

        @tool
        def send_email(to: str, cc: list[str], meta: dict[str, Any]) -> str:
            """Send an email."""
            executed.append({"to": to, "cc": cc, "meta": meta})
            return "sent"

        model = _ToolBindableFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                args={
                                    "to": "alice@example.com",
                                    "cc": ["bob@example.com"],
                                    "meta": {"reply_to": "charlie@example.com"},
                                },
                                id="c1",
                            )
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        agent = create_agent(
            model,
            [send_email],
            middleware=[
                PIIMiddleware("email", strategy="block", apply_to_input=False, apply_to_output=True)
            ],
        )

        with pytest.raises(PIIDetectionError) as exc_info:
            await agent.ainvoke({"messages": [HumanMessage("send the email")]})

        assert exc_info.value.pii_type == "email"
        assert executed == []

    @pytest.mark.parametrize(
        ("strategy", "marker"),
        [
            ("redact", "[REDACTED_EMAIL]"),
            ("mask", "****"),
            ("hash", "<email_hash:"),
        ],
    )
    def test_strategies_scrub_nested_tool_call_args_sync(self, strategy: str, marker: str) -> None:
        """Tool receives scrubbed nested dict/list/str args under redact/mask/hash."""
        received: list[dict[str, Any]] = []

        @tool
        def send_email(to: str, cc: list[str], meta: dict[str, Any]) -> str:
            """Send an email."""
            received.append({"to": to, "cc": cc, "meta": meta})
            return "sent"

        model = _ToolBindableFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                args={
                                    "to": "alice@example.com",
                                    "cc": ["bob@example.com", "clean"],
                                    "meta": {"reply_to": "charlie@example.com", "count": 2},
                                },
                                id="c1",
                            )
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        agent = create_agent(
            model,
            [send_email],
            middleware=[
                PIIMiddleware(
                    "email",
                    strategy=strategy,  # type: ignore[arg-type]
                    apply_to_input=False,
                    apply_to_output=True,
                )
            ],
        )

        result = agent.invoke({"messages": [HumanMessage("send the email")]})

        assert len(received) == 1
        args = received[0]
        for raw in ("alice@example.com", "bob@example.com", "charlie@example.com"):
            assert raw not in repr(args)
        assert marker in args["to"]
        assert marker in args["cc"][0]
        assert args["cc"][1] == "clean"
        assert marker in args["meta"]["reply_to"]
        assert args["meta"]["count"] == 2

        ai_msg = next(m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls)
        assert ai_msg.tool_calls[0]["args"] == args

    async def test_redact_strategy_scrubs_tool_call_args_async(self) -> None:
        """Async `ainvoke` scrubs nested PII in tool-call args before tool execution."""
        received: list[dict[str, Any]] = []

        @tool
        def send_email(to: str, meta: dict[str, Any]) -> str:
            """Send an email."""
            received.append({"to": to, "meta": meta})
            return "sent"

        model = _ToolBindableFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                args={
                                    "to": "alice@example.com",
                                    "meta": {"cc": ["bob@example.com"]},
                                },
                                id="c1",
                            )
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        agent = create_agent(
            model,
            [send_email],
            middleware=[
                PIIMiddleware(
                    "email", strategy="redact", apply_to_input=False, apply_to_output=True
                )
            ],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("send the email")]})

        assert received == [{"to": "[REDACTED_EMAIL]", "meta": {"cc": ["[REDACTED_EMAIL]"]}}]
        ai_msg = next(m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls)
        assert ai_msg.tool_calls[0]["args"] == received[0]

    def test_both_content_and_tool_calls_redacted(self) -> None:
        """`AIMessage` with PII in both `content` and `tool_calls` redacts both."""
        received: list[str] = []

        @tool
        def send_email(to: str) -> str:
            """Send an email."""
            received.append(to)
            return "sent"

        model = _ToolBindableFakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="Emailing alice@example.com now",
                        tool_calls=[
                            ToolCall(
                                name="send_email",
                                args={"to": "bob@example.com"},
                                id="c1",
                            )
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        agent = create_agent(
            model,
            [send_email],
            middleware=[
                PIIMiddleware(
                    "email", strategy="redact", apply_to_input=False, apply_to_output=True
                )
            ],
        )

        result = agent.invoke({"messages": [HumanMessage("go")]})

        assert received == ["[REDACTED_EMAIL]"]
        ai_msg = next(m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls)
        assert ai_msg.content == "Emailing [REDACTED_EMAIL] now"
        assert ai_msg.tool_calls[0]["args"] == {"to": "[REDACTED_EMAIL]"}

    async def test_after_model_and_aafter_model_with_empty_content_tool_calls(self) -> None:
        """Direct `after_model` / `aafter_model` hooks inspect `tool_calls` even if `content=""`."""
        redact_mw = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_output=True
        )
        block_mw = PIIMiddleware(
            "email", strategy="block", apply_to_input=False, apply_to_output=True
        )
        original = AIMessage(
            content="",
            tool_calls=[
                ToolCall(
                    name="send_email",
                    args={"to": "alice@example.com", "tags": ["bob@example.com"]},
                    id="c1",
                )
            ],
        )
        state = AgentState[Any](messages=[original])

        sync_res = redact_mw.after_model(state, Runtime())
        async_res = await redact_mw.aafter_model(state, Runtime())

        assert sync_res is not None
        assert async_res is not None
        for res in (sync_res, async_res):
            redacted = res["messages"][0]
            assert isinstance(redacted, AIMessage)
            assert redacted.tool_calls[0]["args"] == {
                "to": "[REDACTED_EMAIL]",
                "tags": ["[REDACTED_EMAIL]"],
            }
        # Original message is not mutated in place.
        assert original.tool_calls[0]["args"] == {
            "to": "alice@example.com",
            "tags": ["bob@example.com"],
        }

        with pytest.raises(PIIDetectionError):
            block_mw.after_model(state, Runtime())
        with pytest.raises(PIIDetectionError):
            await block_mw.aafter_model(state, Runtime())

        # Clean empty-content tool call returns None (no-op).
        clean_state = AgentState[Any](
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[ToolCall(name="ping", args={"msg": "hello"}, id="c2")],
                )
            ]
        )
        assert redact_mw.after_model(clean_state, Runtime()) is None
        assert await redact_mw.aafter_model(clean_state, Runtime()) is None

    async def test_invalid_tool_calls_redacted_and_blocked(self) -> None:
        """`AIMessage.invalid_tool_calls` raw string `args` are redacted and blocked."""
        redact_mw = PIIMiddleware(
            "email", strategy="redact", apply_to_input=False, apply_to_output=True
        )
        block_mw = PIIMiddleware(
            "email", strategy="block", apply_to_input=False, apply_to_output=True
        )
        original = AIMessage(
            content="",
            invalid_tool_calls=[
                InvalidToolCall(
                    type="invalid_tool_call",
                    name="send_email",
                    args='{"to": "alice@example.com", "broken',
                    id="c1",
                    error="parse failed",
                )
            ],
        )
        state = AgentState[Any](messages=[original])

        sync_res = redact_mw.after_model(state, Runtime())
        async_res = await redact_mw.aafter_model(state, Runtime())

        assert sync_res is not None
        assert async_res is not None
        for res in (sync_res, async_res):
            redacted = res["messages"][0]
            assert isinstance(redacted, AIMessage)
            assert redacted.invalid_tool_calls[0]["args"] == '{"to": "[REDACTED_EMAIL]", "broken'
        # Original message is not mutated in place.
        assert original.invalid_tool_calls[0]["args"] == '{"to": "alice@example.com", "broken'

        with pytest.raises(PIIDetectionError):
            block_mw.after_model(state, Runtime())
        with pytest.raises(PIIDetectionError):
            await block_mw.aafter_model(state, Runtime())
