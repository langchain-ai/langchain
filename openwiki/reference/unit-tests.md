---
type: API Reference
title: Unit Tests Reference
description: API reference for pytest fixtures, mock implementations, and test utilities provided by LangChain's test infrastructure.
tags: [unit-tests, pytest, fixtures, testing, reference, api]
verified:
  - by: openwiki/0.5.0
    at: 2026-12-12T08:18:11.243Z
sources:
  - id: openwiki-source-727aef6a92fb635fdbb41cd6
    resource: repo://libs/core/tests/unit_tests/conftest.py
  - id: openwiki-source-5e13d2c899eb5925ef28fddf
    resource: repo://libs/core/tests/unit_tests/fake/callbacks.py
  - id: openwiki-source-e8916b46b41eee662deabd17
    resource: repo://libs/core/tests/unit_tests/fake/test_fake_chat_model.py
  - id: openwiki-source-f0e376fe9b6befdcc2505465
    resource: repo://libs/core/tests/unit_tests/pydantic_utils.py
  - id: openwiki-source-5839db669f618a6d604790ca
    resource: repo://libs/core/tests/unit_tests/stubs.py
  - id: openwiki-source-09fd21baed875d7f9c53a492
    resource: repo://libs/langchain_v1/tests/unit_tests/agents/conftest.py
  - id: openwiki-source-6904a2d923d0abd0c1af93bd
    resource: repo://libs/langchain_v1/tests/unit_tests/agents/model.py
generated: { by: "openwiki/0.5.0", at: "2026-12-12T08:18:11.243Z" }
---

## Overview

This page documents the fixtures, helper functions, and mock implementations available in LangChain's unit test infrastructure. These utilities enable consistent, network-independent testing across the codebase without API calls or external dependencies.

## Core Test Configuration (conftest.py)

### blockbuster Fixture

**Location**: `repo://libs/core/tests/unit_tests/conftest.py`

The `blockbuster` fixture (autouse=True) prevents blocking I/O in async code by tracking which functions block and where. It allows specific blocking operations only in designated locations, enforcing non-blocking patterns in async functions.

```python
@pytest.fixture(autouse=True)
def blockbuster() -> Iterator[BlockBuster]:
    """Prevents blocking I/O in async code."""
    with blockbuster_ctx("langchain_core") as bb:
        # Allow os.stat in specific functions
        bb.functions["os.stat"].can_block_in(
            "langchain_core/_api/internal.py", "is_caller_internal"
        ).can_block_in(
            "langchain_core/runnables/base.py", "__repr__"
        )
        
        # Allow os.path.abspath in the same locations
        bb.functions["os.path.abspath"].can_block_in(
            "langchain_core/_api/internal.py", "is_caller_internal"
        ).can_block_in(
            "langchain_core/runnables/base.py", "__repr__"
        )
        
        # Allow specific I/O operations in langsmith client
        bb.functions["io.TextIOWrapper.read"].can_block_in(
            "langsmith/client.py", "_default_retry_config"
        )
        
        # Allow blocking in freezegun utility (time mocking library)
        for bb_function in bb.functions.values():
            bb_function.can_block_in(
                "freezegun/api.py", "_get_cached_module_attributes"
            )
        
        yield bb
```

**Behavior**: 
- Automatically applied to all tests (autouse=True)
- Tracks all blocking I/O operations (e.g., `os.stat`, `os.path.abspath`, file I/O)
- If a test hits blocking I/O outside permitted locations, it raises an error
- Error indicates the blocking function name and location, aiding debugging
- Chaining `.can_block_in()` calls allows multiple whitelisted locations per function

**Configuration**: Each entry in the fixture allows blocking at specific module file + function name combinations. This prevents unintended blocking operations from slipping into async tests while permitting necessary unavoidable operations.

### deterministic_uuids Fixture

**Location**: `repo://libs/core/tests/unit_tests/conftest.py`

Replaces random UUID generation with deterministic, sequential values for reproducible snapshot testing.

```python
@pytest.fixture
def deterministic_uuids(mocker: MockerFixture) -> MockerFixture:
    side_effect = (UUID(f"00000000-0000-4000-8000-{i:012}", version=4) for i in range(10000))
    return mocker.patch("uuid.uuid4", side_effect=side_effect)
```

**Usage**: Use in tests where UUIDs must be stable across runs (e.g., trace snapshots, message IDs):

```python
def test_trace_snapshot(deterministic_uuids, snapshot):
    # UUIDs are now predictable: 00000000-0000-4000-8000-000000000000, ...
    result = create_trace()
    assert result == snapshot
```

### pytest_collection_modifyitems Hook

**Location**: `repo://libs/core/tests/unit_tests/conftest.py`

Implements two custom markers and command-line options:

**`@pytest.mark.requires(package_name)`**: Auto-skips tests when optional dependencies are missing.

```python
@pytest.mark.requires("anthropic", "openai")
def test_multi_provider():
    # Test skipped if anthropic or openai not installed
    pass
```

**Command-line options**:
- `--only-extended`: Run only tests marked with `@pytest.mark.requires`; fail if dependencies missing
- `--only-core`: Run only non-extended tests (skip all `@pytest.mark.requires`)

### pytest_addoption Hook

**Location**: `repo://libs/core/tests/unit_tests/conftest.py`

Adds custom command-line options:

```python
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--only-extended",
        action="store_true",
        help="Only run extended tests",
    )
    parser.addoption(
        "--only-core",
        action="store_true",
        help="Only run core tests",
    )
```

## Checkpoint and Store Fixtures (Agent Testing)

**Location**: `repo://libs/langchain_v1/tests/unit_tests/agents/conftest.py`

Agent tests use parametrized fixtures to test across multiple storage backends. Control backend selection via `LANGGRAPH_TEST_FAST` environment variable.

### sync_checkpointer Fixture

Parametrized fixture yielding different checkpoint storage backends.

```python
@pytest.fixture(params=SYNC_CHECKPOINTER_PARAMS)
def sync_checkpointer(request: pytest.FixtureRequest) -> Iterator[BaseCheckpointSaver[str]]:
    """Provides checkpointer for multiple backends."""
    checkpointer_name = request.param
    if checkpointer_name == "memory":
        with _checkpointer_memory() as checkpointer:
            yield checkpointer
    elif checkpointer_name == "sqlite":
        with _checkpointer_sqlite() as checkpointer:
            yield checkpointer
    # ... more backends
```

**Available backends** (when `LANGGRAPH_TEST_FAST=true` or false):
- `memory` (always available)
- `sqlite`, `postgres`, `postgres_pipe`, `postgres_pool` (when `LANGGRAPH_TEST_FAST=false`)

**Usage**:

```python
def test_agent_checkpoint(sync_checkpointer):
    """Test runs once per backend."""
    agent = create_agent(model, [tool], checkpointer=sync_checkpointer)
    config = {"configurable": {"thread_id": "t1"}}
    result = agent.invoke({"messages": [HumanMessage("hi")]}, config)
```

### async_checkpointer Fixture

Async variant for async agent tests.

```python
@pytest.fixture(params=ASYNC_CHECKPOINTER_PARAMS)
async def async_checkpointer(request: pytest.FixtureRequest) -> AsyncIterator[BaseCheckpointSaver[str]]:
    """Provides checkpointer for multiple backends (async)."""
```

**Available backends**:
- `memory` (always available)
- `sqlite_aio`, `postgres_aio`, `postgres_aio_pipe`, `postgres_aio_pool` (when fast mode disabled)

### sync_store & async_store Fixtures

**Location**: `repo://libs/langchain_v1/tests/unit_tests/agents/conftest.py`

Parametrized fixtures for testing with different storage implementations.

```python
@pytest.fixture(params=SYNC_STORE_PARAMS)
def sync_store(request: pytest.FixtureRequest) -> Iterator[BaseStore | None]:
    """Provides store for multiple backends."""
```

**Available backends**:
- `in_memory` (always available)
- `postgres`, `postgres_pipe`, `postgres_pool` (when fast mode disabled)

### anyio_backend Fixture

**Location**: `repo://libs/langchain_v1/tests/unit_tests/agents/conftest.py`

Configures asyncio as the backend for async tests (pytest-anyio integration).

```python
@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
```

## Fake/Mock Chat Models

**Location**: `repo://libs/core/tests/unit_tests/fake/`

Mock implementations enable testing without API calls.

### FakeToolCallingModel

**Location**: `repo://libs/langchain_v1/tests/unit_tests/agents/model.py`

Mock chat model that returns scripted tool calls for testing agent behavior across multiple turns.

```python
class FakeToolCallingModel(BaseChatModel):
    tool_calls: list[list[ToolCall]] | list[list[dict[str, Any]]] | None = None
    structured_response: Any | None = None
    index: int = 0
    tool_style: Literal["openai", "anthropic"] = "openai"
```

**Parameters**:

- `tool_calls`: List of lists, where each inner list contains tool calls for that turn. The model cycles through or increments based on mode.
- `structured_response`: Response for structured output mode (BaseModel, dataclass, or dict).
- `index`: Internal counter; auto-increments after each invoke.
- `tool_style`: Format for bind_tools output ("openai" or "anthropic").

**Usage**:

```python
# Multi-turn tool calling sequence
model = FakeToolCallingModel(
    tool_calls=[
        [ToolCall(name="get_weather", args={"city": "Paris"}, id="call_1")],
        [],  # No tool call on second turn (agent finishes)
    ]
)

# With structured output
from pydantic import BaseModel

class WeatherResponse(BaseModel):
    city: str
    temperature: int

model = FakeToolCallingModel(
    structured_response=WeatherResponse(city="Paris", temperature=20)
)
result = model.invoke([...], response_format=...)
```

### GenericFakeChatModel

**Location**: `repo://libs/core/langchain_core/language_models/fake_chat_models.py`

Cycles through a sequence of AIMessage objects with full streaming support. Splits content into chunks (whitespace-delimited) and additional_kwargs piecewise for realistic streaming simulation.

```python
from itertools import cycle
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

# Simple message cycling
messages = cycle([AIMessage(content="response1"), AIMessage(content="response2")])
model = GenericFakeChatModel(messages=messages)

# Invoke returns next message
response = model.invoke("query")  # Returns AIMessage(content="response1")

# Stream breaks content into chunks
chunks = list(model.stream("query2"))  # Streams character-level chunks

# Streaming with additional_kwargs
message = AIMessage(
    content="",
    additional_kwargs={
        "function_call": {
            "name": "move_file",
            "arguments": '{"source": "a", "dest": "b"}'
        }
    }
)
model = GenericFakeChatModel(messages=cycle([message]))
chunks = list(model.stream("invoke"))
# Chunks break both content and function_call arguments piece by piece
```

**Features**:
- Automatically manages internal message iterator across invocations
- Streaming calls `on_llm_new_token` for each chunk
- Handles function call argument breakup for realistic streaming
- Sets `chunk_position="last"` for final chunk

### FakeListChatModel

**Location**: `repo://libs/core/langchain_core/language_models/fake_chat_models.py`

Cycles through a fixed list of string responses with streaming and optional error injection.

```python
from langchain_core.language_models import FakeListChatModel

model = FakeListChatModel(responses=["Hello", "Hi", "Hey"])
response = model.invoke("How are you?")
# Returns AIMessage(content="Hello")

response = model.invoke("What's up?")
# Returns AIMessage(content="Hi")

# With error injection on specific chunk
model = FakeListChatModel(
    responses=["Hello world"],
    error_on_chunk_number=5,  # Raise FakeListChatModelError on 6th chunk
    sleep=0.01  # Add delay between chunks (seconds)
)
chunks = list(model.stream("hi"))  # Raises FakeListChatModelError after 5 chunks
```

**Features**:
- Cycles through responses (loops back to start)
- Supports streaming with per-chunk delays
- Error injection for resilience testing
- Preserves batch ordering without concurrency

### FakeMessagesListChatModel

**Location**: `repo://libs/core/langchain_core/language_models/fake_chat_models.py`

Cycles through BaseMessage objects (not strings), useful for testing complex message flows.

```python
from langchain_core.language_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

responses = [
    AIMessage(content="First", additional_kwargs={"source": "api"}),
    AIMessage(content="Second"),
]
model = FakeMessagesListChatModel(responses=responses)

result = model.invoke(...)  # Returns messages[0]
result = model.invoke(...)  # Returns messages[1]
result = model.invoke(...)  # Returns messages[0] (cycles)
```

### ParrotFakeChatModel

**Location**: `repo://libs/core/langchain_core/language_models/fake_chat_models.py`

Echoes the input message back as an AIMessage.

```python
from langchain_core.language_models import ParrotFakeChatModel

model = ParrotFakeChatModel()
response = model.invoke([HumanMessage("Hello!")])
# Returns AIMessage(content="Hello!")
```

### FakeChatModel

Basic fake model that always returns "fake response". Useful for high-level workflow testing.

```python
from langchain_core.language_models import FakeChatModel

model = FakeChatModel()
response = model.invoke(...)
# Returns AIMessage(content="fake response")
```

### FakeEmbeddings

**Location**: Provided by langchain_core

Generates deterministic embeddings based on input hash.

```python
from langchain_core.embeddings import FakeEmbeddings

embeddings = FakeEmbeddings(model="fake-model", size=1536)

# Embed a single string
vector = embeddings.embed_query("hello")
# Returns list of 1536 float values (deterministic, same hash => same vector)

# Embed a batch
vectors = embeddings.embed_documents(["hello", "world"])
# Returns list of vectors, one per input (deterministic)

# Same input always produces same vector
vec1 = embeddings.embed_query("hello")
vec2 = embeddings.embed_query("hello")
assert vec1 == vec2  # True
```

## Callback Test Utilities

### FakeCallbackHandler

**Location**: `repo://libs/core/tests/unit_tests/fake/callbacks.py`

Tracks callback events for testing. Maintains counters for all lifecycle events.

```python
class FakeCallbackHandler(BaseCallbackHandler, BaseFakeCallbackHandlerMixin):
    """Fake callback handler for testing."""
    
    # Fine-grained counters
    starts: int = 0
    ends: int = 0
    errors: int = 0
    llm_starts: int = 0
    llm_ends: int = 0
    llm_streams: int = 0
    chain_starts: int = 0
    chain_ends: int = 0
    tool_starts: int = 0
    tool_ends: int = 0
    agent_actions: int = 0
    agent_ends: int = 0
    chat_model_starts: int = 0
    retriever_starts: int = 0
    retriever_ends: int = 0
    retriever_errors: int = 0
    retries: int = 0
```

**Usage**:

```python
from tests.unit_tests.fake.callbacks import FakeCallbackHandler

handler = FakeCallbackHandler()

# Invoke with callbacks
model.invoke("query", callbacks=[handler])

# Assert callback events
assert handler.llm_starts == 1
assert handler.llm_ends == 1
assert handler.starts == 1
assert handler.ends == 1
```

**Event Properties**:

- `ignore_llm`, `ignore_chain`, `ignore_agent`, `ignore_retriever`: Skip tracking for specific component types
- `errors_args`: Captured arguments from error callbacks
- `fake_id`: Optional identifier for comparing handlers (allows similar handlers to differ in equality)

## Message Testing Utilities

### AnyStr Helper

**Location**: `repo://libs/core/tests/unit_tests/stubs.py`

String subclass that matches any string value in equality comparisons. Useful for testing message IDs that are generated randomly.

```python
from tests.unit_tests.stubs import AnyStr

any_str = AnyStr()
assert any_str == "any_string_value"  # True
assert any_str == "different_value"   # True
```

### Message Factory Functions

**Location**: `repo://libs/core/tests/unit_tests/stubs.py`

Create messages with AnyStr IDs for content-based assertions independent of generated UUIDs.

```python
from tests.unit_tests.stubs import (
    _any_id_ai_message,
    _any_id_ai_message_chunk,
    _any_id_human_message,
    _any_id_document,
)

# Create messages with wildcard IDs
ai_msg = _any_id_ai_message(content="hello")
human_msg = _any_id_human_message(content="hi")
doc = _any_id_document(page_content="text")

# Usage in assertions
response = model.invoke("query")
assert response == ai_msg  # Matches content, ignores ID differences
```

## Pydantic Schema Utilities

**Location**: `repo://libs/core/tests/unit_tests/pydantic_utils.py`

Utilities for schema normalization across Pydantic v1 and v2.

### skip_if_no_pydantic_v1

Marker to skip tests on Python 3.14+ where pydantic.v1 namespace is unavailable.

```python
from tests.unit_tests.pydantic_utils import skip_if_no_pydantic_v1

@skip_if_no_pydantic_v1
def test_pydantic_v1_model():
    from pydantic.v1 import BaseModel
    # Test only runs on Python < 3.14
```

### _schema Function

Extracts and normalizes JSON schemas from Pydantic models.

```python
from tests.unit_tests.pydantic_utils import _schema
from pydantic import BaseModel

class MyModel(BaseModel):
    name: str
    age: int

schema = _schema(MyModel)
# Returns normalized JSON schema
```

### Schema Normalization Functions

- `replace_all_of_with_ref()`: Collapses single-element allOf into $ref
- `remove_all_none_default()`: Removes incorrect None defaults from v2 schemas
- `_remove_enum()`: Removes enum descriptions
- `_remove_additionalproperties()`: Removes additionalProperties: true from dict properties

## Network and Socket Testing

### Socket Restrictions

Unit tests are run with socket access disabled by default (`pytest-socket`) to prevent accidental network calls and to enforce deterministic, offline testing:

```python
# This test verifies socket blocking works
def test_socket_disabled() -> None:
    """Network calls are blocked in unit tests."""
    import requests
    with pytest.raises(pytest_socket.SocketBlockedError):
        requests.get("https://www.example.com", timeout=1)
```

Socket restrictions are configured in test execution via `make test` to ensure all unit tests remain offline and reproducible.

### VCR Cassettes for Recording HTTP

For integration tests or recorded network interactions, VCR is used to record and replay HTTP cassettes:

```python
# In langchain_v1 conftest.py
@pytest.fixture(scope="session")
def vcr_config() -> dict[str, Any]:
    """VCR configuration for recording API calls."""
    config = base_vcr_config()
    config["match_on"] = [m if m != "body" else "json_body" for m in config.get("match_on", [])]
    config["serializer"] = "yaml.gz"  # Store as compressed YAML
    config["before_record_request"] = remove_request_headers  # Redact auth headers
    config["before_record_response"] = remove_response_headers
    return config
```

Cassettes are stored in `__cassettes__/` directories and checked into version control, allowing tests to run offline against recorded responses.

## Environment and Mode Configuration

### LANGGRAPH_TEST_FAST

**Type**: Environment variable (boolean)

Controls which checkpoint and store backends are tested. Set to `true` (default) for fast iteration with only in-memory backends.

```bash
# Fast mode: only in-memory
LANGGRAPH_TEST_FAST=true pytest tests/

# Full mode: all backends
LANGGRAPH_TEST_FAST=false pytest tests/
```

**Default**: `true`

**Behavior**:
- When `true`: `sync_checkpointer` and `async_checkpointer` parametrize only over memory backends
- When `false`: Test against sqlite, postgres with various connection strategies (pipe, pool)

## Test Infrastructure Patterns

### Running Tests

From `repo://libs/core/Makefile`:

```bash
# Run all unit tests in parallel with socket restrictions
make test

# Run specific test file
make test TEST_FILE=tests/unit_tests/runnables/test_runnable.py

# Watch mode (auto-reruns and updates snapshots)
make test_watch

# Extended tests (requires optional dependencies)
make extended_tests
```

### Snapshot Testing

Tests use Syrupy for snapshot testing. Snapshots stored in `__snapshots__/*.ambr`.

```bash
# Update snapshots
pytest --snapshot-update

# Or via make
make test_watch  # Auto-updates on file changes
```

### Parametrization Patterns

#### Fixture Parametrization (Backends & Storage)

Agent and integration tests frequently parametrize fixtures to validate behavior across multiple storage backends:

```python
# In conftest.py
SYNC_CHECKPOINTER_PARAMS = ["memory"] if FAST_MODE else ["memory", "sqlite", "postgres"]

@pytest.fixture(params=SYNC_CHECKPOINTER_PARAMS)
def sync_checkpointer(request: pytest.FixtureRequest) -> Iterator[BaseCheckpointSaver[str]]:
    """Test runs once per backend."""
    if request.param == "memory":
        with _checkpointer_memory() as checkpointer:
            yield checkpointer
    elif request.param == "sqlite":
        with _checkpointer_sqlite() as checkpointer:
            yield checkpointer
    # ... more backends

# Usage: test automatically runs for each backend
def test_agent_state(sync_checkpointer):
    agent = create_agent(model, tools, checkpointer=sync_checkpointer)
    result = agent.invoke({"messages": [HumanMessage("hi")]})
    assert "messages" in result
```

#### Value Parametrization

For testing against multiple explicit values:

```python
@pytest.mark.parametrize("input,expected", [
    ("hello", 5),
    ("world", 5),
    ("", 0),
])
def test_length(input, expected):
    assert len(input) == expected
```

### Async Test Pattern

```python
# Using pytest-anyio with anyio_backend fixture
async def test_with_anyio():
    model = GenericFakeChatModel(messages=cycle([AIMessage(content="hi")]))
    result = await model.ainvoke("hello")
    assert result.content == "hi"
```

### Mocking and Spy Patterns

LangChain tests use `pytest-mock` for call tracking and function replacement:

#### Spying on Methods

Track method calls without replacing behavior:

```python
from pytest_mock import MockerFixture

def test_invoke_call_tracking(mocker: MockerFixture) -> None:
    model = FakeChatModel()
    spy = mocker.spy(model, "invoke")
    
    model.invoke("hello")
    model.invoke("world")
    
    # Verify calls
    assert spy.call_count == 2
    spy.assert_has_calls([
        mocker.call("hello"),
        mocker.call("world"),
    ])
```

#### Mocking Side Effects

Replace behavior and return custom values:

```python
def test_with_mock_side_effect(mocker: MockerFixture) -> None:
    # Create a mock with side_effect to simulate state
    mock_fn = mocker.Mock(side_effect=lambda x: x.upper())
    
    assert mock_fn("hello") == "HELLO"
    assert mock_fn("world") == "WORLD"
```

#### Patching Modules

Replace functions at module level:

```python
@pytest.fixture
def deterministic_uuids(mocker: MockerFixture) -> MockerFixture:
    side_effect = (UUID(f"00000000-0000-4000-8000-{i:012}", version=4) for i in range(10000))
    return mocker.patch("uuid.uuid4", side_effect=side_effect)
```

### Message and State Assertion Patterns

#### Message ID-Agnostic Assertions

Use `AnyStr` or factory functions to match message content while ignoring generated IDs:

```python
from tests.unit_tests.stubs import _any_id_ai_message, _any_id_human_message

def test_response_content():
    model = GenericFakeChatModel(messages=cycle([AIMessage(content="hello")]))
    response = model.invoke("query")
    
    # Assert content matches; ID is ignored
    assert response == _any_id_ai_message(content="hello")
```

#### Checkpoint State Assertions

Verify agent state snapshots including message history:

```python
def test_checkpoint_state(sync_checkpointer) -> None:
    agent = create_agent(model, tools, checkpointer=sync_checkpointer)
    config = {"configurable": {"thread_id": "t1"}}
    
    agent.invoke({"messages": [HumanMessage("hi")]}, config)
    
    # Retrieve and verify saved checkpoint
    saved = sync_checkpointer.get_tuple(config)
    assert saved is not None
    assert saved.checkpoint["channel_values"]["messages"] == [
        _any_id_human_message(content="hi"),
        AIMessage(content="hi", id="0"),
    ]
    assert saved.metadata["step"] == 1
```

#### Callback Event Assertions

Verify callback lifecycle with granular event counters:

```python
def test_callback_events():
    handler = FakeCallbackHandler()
    model = FakeListChatModel(responses=["response1", "response2"])
    
    model.invoke("query", callbacks=[handler])
    
    # Assert granular events
    assert handler.llm_starts == 1
    assert handler.llm_ends == 1
    assert handler.starts == 1
    assert handler.ends == 1
    assert handler.errors == 0
```

### Performance Benchmarking Patterns

Simple time-based benchmarks using `time.time()`:

```python
import time

def test_benchmark_model() -> None:
    """Verify model invocations complete within time threshold."""
    tic = time.time()
    
    model = GenericFakeChatModel(
        messages=cycle(["hello", "world", "!"]),
    )
    
    # Run 1000 invocations
    for _ in range(1_000):
        model.invoke("foo")
    
    toc = time.time()
    
    # Verify performance constraint
    assert (toc - tic) < 1  # Must complete in under 1 second
```

Benchmarks validate that test utilities themselves don't add unacceptable overhead (e.g., fake models remain fast enough for large-scale agent testing).

## Conftest Patterns and Fixtures

### Deterministic UUID Generation

For reproducible snapshot and message ID testing:

```python
# Inject deterministic_uuids fixture in test
def test_trace_snapshot(deterministic_uuids, snapshot):
    # All uuid.uuid4() calls now return: 00000000-0000-4000-8000-000000000000, ...
    agent = create_agent(model, tools)
    result = agent.invoke({"messages": [HumanMessage("hi")]})
    assert result == snapshot
```

### Checkpoint Immutability Assertions

Custom checkpoint savers can verify that stored checkpoint objects are not mutated:

```python
# From tests.unit_tests.agents.memory_assert
class MemorySaverAssertImmutable(InMemorySaver):
    """Checkpoint saver that asserts snapshots remain immutable."""
    
    def put(self, config, checkpoint, metadata, new_versions):
        # Verify saved checkpoint hasn't been modified
        if saved := self.get(config):
            assert self.serde.loads_typed(
                self.storage_for_copies[thread_id][checkpoint_ns][saved["id"]]
            ) == saved  # Must be identical
        # Store copy for future verification
        return super().put(config, checkpoint, metadata, new_versions)
```

This catches bugs where graph implementations accidentally mutate checkpoint state.

### Message Factory Functions (Agents)

Extended message factory functions support AnyId patterns that match any string or None:

```python
# From tests.unit_tests.agents.messages
from tests.unit_tests.agents.messages import _AnyIdHumanMessage, _AnyIdToolMessage

class _AnyId(AnyStr):
    """Matches any string id, or None (auto-generated id compares as None)."""
    def __eq__(self, other: object) -> bool:
        return other is None or super().__eq__(other)

# Use in assertions
assert saved_message == _AnyIdHumanMessage(content="hi")  # Matches any ID or None
```

### String Prefix Matching

Match message content that starts with a pattern:

```python
# From tests.unit_tests.agents.any_str
class AnyStr(str):
    def __init__(self, prefix: str | re.Pattern[str] = ""):
        self.prefix = prefix  # Prefix string or regex pattern
    
    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and (
            other.startswith(self.prefix) if isinstance(self.prefix, str)
            else self.prefix.match(other) is not None
        )

# Usage
expected_id = AnyStr(prefix="tc_")  # Matches "tc_1", "tc_abc", etc.
assert tool_call.id == expected_id
```

## Tool Call Scripting for Multi-Turn Testing

Comprehensive multi-turn agent testing requires scripted tool calls that model responses:

```python
from tests.unit_tests.agents.model import FakeToolCallingModel

# Define a multi-turn script
def _single_tool_call_script(name: str, **args) -> list[list[dict[str, Any]]]:
    """Script: one tool call on turn 0, finish on turn 1."""
    return [
        [{"name": name, "args": args, "id": "tc1"}],
        [],  # No tool call on second turn (agent finishes)
    ]

# Use in test
model = FakeToolCallingModel(tool_calls=_single_tool_call_script("echo", text="x"))
agent = create_agent(model, [echo])

result = agent.invoke({"messages": [HumanMessage("hi")]})
# Agent calls echo with text="x", then finishes
```

## Standard Test Classes

**Location**: `repo://libs/standard-tests/langchain_tests/`

Standard base test classes enforce consistent testing across integrations:

- `ChatModelUnitTests`: Base class for chat model implementations
- `EmbeddingsUnitTests`: Base class for embeddings implementations
- `ToolsUnitTests`: Base class for tool implementations

See `/openwiki/unit-tests.md` for detailed documentation on standard test class configuration and supported feature flags.
