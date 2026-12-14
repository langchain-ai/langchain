---
type: "Reference"
title: "Agent Factory and create_agent"
description: "The agent factory constructs state machines that orchestrate conversation flow between a language model, tool execution, and middleware layers. The create_agent function handles tool binding, structured output, state schema resolution, and graph compilation."
tags: [agents, factory, state-machine, middleware, langgraph]
sources:
  - id: openwiki-source-71e882e1ac9757ea8e959a7c
    resource: repo://libs/langchain_v1/langchain/agents/factory.py
  - id: openwiki-source-07e634f5cd5f00c636010306
    resource: repo://libs/langchain_v1/langchain/agents/middleware/__init__.py
  - id: openwiki-source-4ed5b553d7dea01d659161d1
    resource: repo://libs/langchain_v1/langchain/agents/middleware/_trace_policy.py
  - id: openwiki-source-03e8ca0eebe37feda8566793
    resource: repo://libs/langchain_v1/langchain/agents/middleware/types.py
generated: { by: "openwiki/0.5.0", at: "2026-12-14T08:21:57.770Z" }
verified:
  - by: openwiki/0.5.0
    at: 2026-12-14T08:21:57.770Z
---

## Overview

The **Agent Factory** is the foundational entry point for building LangChain agents. The `create_agent` function constructs a compiled LangGraph state machine that orchestrates conversation flow between a language model, tool execution, and pluggable middleware layers. It handles tool binding, structured output, state schema resolution, and middleware composition automatically, allowing developers to focus on business logic while the factory manages the complex graph construction and execution model.

## Quick Start

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

def check_weather(location: str) -> str:
    """Return the weather forecast for the specified location."""
    return f"It's sunny in {location}"

# Create a basic agent
agent = create_agent(
    model="openai:gpt-4o",
    tools=[check_weather],
    system_prompt="You are a helpful weather assistant."
)

# Stream responses
inputs = {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
for chunk in agent.stream(inputs, stream_mode="updates"):
    print(chunk)
```

## Agent Architecture

The agent factory constructs a **state machine graph** with nodes for model invocation, tool execution, and middleware hooks. The graph processes messages in a loop until a stopping condition is met.

```mermaid
flowchart TD
    START([START]) --> ENTRY["Entry Node<br/>(before_agent or before_model or model)"]
    ENTRY --> LOOP["Loop Entry<br/>(before_model or model)"]
    LOOP --> MODEL["Model Node<br/>(LLM Call)"]
    MODEL --> AFTER["After Model<br/>(after_model middleware)"]
    AFTER --> ROUTER{Has Tool Calls?}
    ROUTER -->|No| EXIT["Exit Node<br/>(after_agent or END)"]
    ROUTER -->|Yes| TOOLS["Tools Node<br/>(Execute Tools)"]
    TOOLS --> CHECK{Exit?}
    CHECK -->|return_direct or<br/>structured_output| EXIT
    CHECK -->|No| LOOP
    EXIT --> END([END])
```

Agent execution flow showing middleware hooks at each stage.

**Key Nodes:**

- **Entry Node**: Runs before_agent hooks once at start, then before_model hooks if present, else proceeds to model.
- **Loop Entry**: Marks the beginning of the model-tool iteration loop. Tools loop back here after execution (unless exit conditions are met).
- **Model Node**: Calls the language model with messages and system prompt. Handles structured output parsing.
- **After Model**: Runs after_model hooks after model output (runs each loop iteration).
- **Tools Node**: Executes tools returned by the model. Only added if tools are defined. Skipped if model returns no tool calls.
- **Exit Node**: Runs after_agent hooks once at end, then exits the graph.

## Core Concepts

### AgentState

The agent maintains a typed state dictionary that flows through the graph:

```python
class AgentState(TypedDict, Generic[ResponseT]):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue, PrivateStateAttr]]
    structured_response: NotRequired[Annotated[ResponseT, OmitFromInput]]
```

**Reducers and Aggregation:**
- `messages` uses `add_messages` reducer: new messages are merged with existing ones, with duplicates by `id` being replaced.
- `jump_to` is ephemeral (cleared each step), set by middleware to override default routing (destinations: `"model"`, `"tools"`, `"end"`).
- `structured_response` is cleared each iteration unless explicitly set, preventing stale values after checkpointing. Only appears in output schema when `response_format` is set.

### Input and Output Schemas

The factory derives input and output schemas from the base `AgentState` and any middleware-provided schemas:

```python
class InputAgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage | dict[str, Any]], add_messages]]

class OutputAgentState(TypedDict, Generic[ResponseT]):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    structured_response: NotRequired[ResponseT]  # Only if response_format is set
```

Middleware can extend state by declaring a `state_schema` attribute (a `TypedDict`), which is merged during graph construction. The user-provided `state_schema` parameter (if any) wins on field conflicts.

### ModelRequest and ModelResponse

All middleware hooks operate on structured request/response objects:

**ModelRequest** encapsulates everything needed for a model call:
- `model`: The `BaseChatModel` instance
- `messages`: Current conversation (excluding system message)
- `system_message`: Optional system prompt
- `tools`: Available tools to bind
- `response_format`: Structured output spec (if enabled)
- `state`: Current agent state
- `runtime`: LangGraph `Runtime` for accessing context
- `tool_choice`: Override tool selection behavior
- `model_settings`: Extra kwargs to pass to `model.bind()`

Middleware can call `request.override(**changes)` to create a new request immutably, enabling request transformation before the model is invoked. The deprecated direct attribute assignment pattern (e.g., `request.tools = [...]`) raises a `DeprecationWarning`.

**ModelResponse** carries the result:
- `result`: List of messages (usually one `AIMessage`, sometimes with `ToolMessage` for structured output)
- `structured_response`: Parsed structured output (if `response_format` was set and parsing succeeded)

### Model Binding and Structured Output

The factory handles three structured-output strategies:

1. **ProviderStrategy**: Uses the model's native structured output (e.g., OpenAI's `response_format` param). Auto-detected for models with profile data indicating support.
2. **ToolStrategy**: Uses a special tool call to capture structured output. Tools are registered upfront; the model is forced to call the structured output tool to complete the turn.
3. **AutoStrategy**: Raw Pydantic schema that the factory auto-detects — converts to `ProviderStrategy` if the model supports it, otherwise `ToolStrategy`.

When `response_format` is set, the factory:
- Creates `OutputToolBinding` instances wrapping the schema(s)
- Adds them as synthetic tools to the model binding
- After model output, parses tool calls matching the schema and extracts the structured response
- Prevents further tool execution if a structured output tool was called (exit condition)

## Entry Point: create_agent

The `create_agent(model, tools, ...)` function is the primary factory. Full signature:

```python
def create_agent(
    model: str | BaseChatModel,
    tools: Sequence[BaseTool | Callable | dict] | None = None,
    *,
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware] = (),
    response_format: ResponseFormat | type | dict | None = None,
    state_schema: type[AgentState] | None = None,
    context_schema: type[ContextT] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
    transformers: Sequence[TransformerFactory] | None = None,
) -> CompiledStateGraph[AgentState, ContextT, InputAgentState, OutputAgentState]
```

The function supports overloads to provide precise type inference for `response_format`:
- When `response_format` is `None`, `OutputAgentState` has no `structured_response` field
- When `response_format` is a dict, `structured_response` is `dict[str, Any]`
- When `response_format` is a Pydantic model or `ResponseFormat[T]`, `structured_response` is `T`

**Arguments:**

- **model**: Model string (e.g., `"openai:gpt-4o"`) or `BaseChatModel` instance. String models are resolved via `init_chat_model`.
- **tools**: List of `BaseTool` instances, raw callables, or dict-based provider tools. `None` or empty creates a model-only agent.
- **system_prompt**: String or `SystemMessage` prepended to every model call.
- **middleware**: Ordered sequence of `AgentMiddleware` instances. Composing happens in list order (first = outermost).
- **response_format**: Structured output spec. Can be a Pydantic model, `ResponseFormat` subclass, or raw `dict` schema.
- **state_schema**: Custom state base class extending `AgentState`. Merged with middleware schemas; user's schema wins on conflicts.
- **context_schema**: Optional schema for runtime context passed to middleware.
- **checkpointer**: Thread-level persistence (e.g., chat memory across turns).
- **store**: Cross-thread persistence (e.g., user profiles, document stores).
- **interrupt_before**: Node names to suspend execution for user intervention (before node runs).
- **interrupt_after**: Node names to suspend execution for user intervention (after node runs).
- **debug**: Enable verbose logging.
- **name**: Graph name; used in LangSmith tracing and subgraph imports.
- **cache**: Execution cache (LangGraph feature).
- **transformers**: Additional stream transformer factories (e.g., for custom event filtering). The final order is: `ToolCallTransformer`, then middleware-declared transformers, then user-supplied transformers.

## Middleware Composition

Middleware extend agent behavior without modifying the core logic. They are composed into stacks at each intercept point.

### Middleware Hooks

Each `AgentMiddleware` can implement up to six hook methods:

```python
class MyMiddleware(AgentMiddleware):
    # Sync hooks (default)
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Runs once at start before any model calls."""
        return {"key": "value"}  # Optional state updates
    
    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Runs before each model call."""
        return None
    
    def wrap_model_call(
        self, request: ModelRequest, handler: Callable
    ) -> ModelResponse | AIMessage | ExtendedModelResponse:
        """Wraps the model invocation itself (retry, fallback, caching, etc.)."""
        return handler(request)  # Call inner layer
    
    def after_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Runs after each model call."""
        return None
    
    def wrap_tool_call(
        self, request: ToolCallRequest, execute: Callable
    ) -> ToolMessage | Command:
        """Wraps tool execution (validation, retry, auth, etc.)."""
        return execute(request)  # Call inner layer

    def after_agent(self, state: AgentState, runtime: Runtime) -> dict | None:
        """Runs once at the end after all iterations."""
        return None
```

**Async Versions**: Prefix with `a` (e.g., `abefore_agent`, `awrap_model_call`). If only async is defined, sync invocation raises `NotImplementedError`; if only sync is defined, async falls back.

### Middleware Composition Rules

- **Hook Chaining**: Each hook type (e.g., `before_model`) from all middleware is chained sequentially.
- **Order**: First middleware in the list becomes the outermost layer.
  - Example: `middleware=[A, B, C]` → `A.before_model → B.before_model → C.before_model`
  - For `wrap_*` hooks (outermost matters for retry/caching): `A.wrap_model_call(request, B.wrap_model_call(request, C.wrap_model_call(request, execute)))`
- **Sync/Async**: Sync and async paths are kept separate. Each hook can choose to implement sync, async, or both. The factory selects the appropriate variant at runtime.
- **Commands**: Middleware can return `Command` objects from `wrap_model_call` to update state (e.g., add synthetic tool messages). Commands accumulate inner-first and are applied after the model response via graph reducers.

### Request/Response Immutability

Middleware should use immutable patterns:

```python
def wrap_model_call(self, request, handler):
    # DON'T: request.tools = new_tools  (deprecated, will warn)
    # DO:
    new_request = request.override(tools=new_tools)
    return handler(new_request)
```

### Jump To Control Flow

Middleware node hooks can override routing via the `jump_to` state field:

```python
def before_model(self, state, runtime):
    if should_skip_model_call():
        return {"jump_to": "end"}  # Skip to end
    return None
```

Valid destinations: `"model"`, `"tools"`, `"end"`. The hook method must declare `@before_model(can_jump_to=["end"])` to enable conditional routing.

### Jump-Capable Hooks

The following hook decorators support optional `can_jump_to` parameter:
- `@before_agent(can_jump_to=[...])`
- `@before_model(can_jump_to=[...])`
- `@after_model(can_jump_to=[...])`

When declared, middleware returning `{"jump_to": "end"}` or other destinations will override the default graph edge routing.

## Core Middleware

The factory ships with a comprehensive middleware library:

### Retry and Error Handling

- **ModelRetryMiddleware**: Automatically retry failed model calls with exponential backoff. Configure max retries, exception types, and backoff factor.
- **ToolRetryMiddleware**: Retry failed tool executions. Supports custom failure policies (propagate, suppress, replace with error message).
- **ToolErrorMiddleware**: Convert selected tool exceptions to error `ToolMessage`s returned to the model (graceful error handling).

### Model Variants and Fallback

- **ModelFallbackMiddleware**: Fallback to alternate models on failure. Useful for resilience (e.g., try GPT-4o, fall back to Claude).
- **ModelRouterMiddleware**: Route between multiple models based on custom criteria.
- **ModelRefusalMiddleware**: Handle model refusals and safety guardrails.

### Tool-Related

- **ToolCallLimitMiddleware**: Enforce maximum tool calls per turn or per agent run.
- **LLMToolSelectorMiddleware**: Use an LLM to pre-filter available tools based on the user query (reduce token cost and model confusion).
- **ToolSearchMiddleware**: Search for tools using BM25 or semantic embeddings. Supports `BM25ToolRetriever` and `EmbeddingToolRetriever` for relevance-based tool filtering.
- **LLMToolEmulator**: Emulate tool calls without executing them (e.g., for testing or policy enforcement).
- **ProviderToolSearchMiddleware**: Automatically search for and register provider-native tools.

### Execution and Sandbox

- **ShellToolMiddleware**: Execute shell commands safely. Supports multiple execution policies: `HostExecutionPolicy` (local shell), `DockerExecutionPolicy` (containerized), `CodexSandboxExecutionPolicy` (remote sandbox).

### Search and File Access

- **FilesystemFileSearchMiddleware**: Search for files on the filesystem and return matches to the model.

### Conversational Quality

- **HumanInTheLoopMiddleware**: Pause execution to collect human feedback or approval before critical actions.
- **SummarizationMiddleware**: Automatically summarize long conversation histories to manage context length.
- **AutoModeMiddleware**: Automatically switch agent mode based on the conversation context.

### Data Protection

- **PIIMiddleware**: Detect and redact personally identifiable information (PII). Configurable redaction rules; supports email, phone, SSN, API keys, and custom patterns.

### Advanced

- **ModelCallLimitMiddleware**: Limit total model invocations to prevent runaway loops.
- **ContextEditingMiddleware**: Edit or clear tool usage records in state (for context management).
- **TodoListMiddleware**: Maintain a persistent todo list across the conversation (custom state extension).

## Tool Handling

### Tool Registration

Tools are registered at agent creation. Supported formats:

1. **BaseTool instances** (preferred): Full control over execution, caching, and metadata.
   ```python
   from langchain_core.tools import tool
   
   @tool
   def search(query: str) -> str:
       """Search the web."""
       return ...
   ```

2. **Raw callables**: Automatically wrapped into `BaseTool` instances.
   ```python
   def search(query: str) -> str:
       """Search the web."""
       return ...
   ```

3. **Dict-based provider tools**: Native tools from the model's provider (e.g., OpenAI's code interpreter). Not executed client-side; the provider handles them.

### Tool Execution Flow

1. Model returns `AIMessage` with `tool_calls` list.
2. Conditional routing checks for pending tool calls (not yet executed).
3. **ToolNode** batches pending calls and executes them in parallel (or sequentially, depending on config).
4. Execution results are wrapped in `ToolMessage`s and added to state.
5. Loop back to loop_entry node unless:
   - All executed tools have `return_direct=True`
   - A structured output tool was executed
   - No pending tool calls remain

### Dynamic Tools

Middleware can add tools dynamically via `request.override(tools=[...])` in `wrap_model_call`. However, client-side execution requires either:
1. Tools registered upfront at agent creation, OR
2. Middleware implementing `wrap_tool_call` to execute dynamic tools

If a tool is in the model's binding but not in the `ToolNode`, the factory raises `ValueError` with guidance.

## Structured Output Integration

Structured output allows agents to return typed data alongside messages. The factory integrates three strategies:

### ProviderStrategy (Preferred)

Uses the model's native structured output (e.g., OpenAI's `response_format`):

```python
from pydantic import BaseModel

class WeatherReport(BaseModel):
    location: str
    temperature: int
    conditions: str

agent = create_agent(
    model="openai:gpt-4o",
    tools=[get_weather_tool],
    response_format=WeatherReport,
)
```

The model is asked to return JSON matching the schema directly. Requires model support (auto-detected via profile or fallback patterns).

### ToolStrategy

Uses a special tool call to capture structure:

```python
agent = create_agent(
    model="anthropic:claude-sonnet-4-5",
    tools=[get_weather_tool],
    response_format=WeatherReport,
)
```

The factory creates a synthetic tool named after the schema (e.g., `WeatherReport`) and forces the model to call it with the desired data. The tool's arguments are parsed as the structured response.

### AutoStrategy

Automatically detects the best strategy:

```python
agent = create_agent(
    model=my_model,
    response_format=WeatherReport,
    # or response_format={"type": "object", ...}
)
```

If `response_format` is a raw Pydantic class or dict, the factory wraps it in `AutoStrategy`, which:
1. Checks the model's profile for native structured output support
2. If supported, converts to `ProviderStrategy`
3. Otherwise, uses `ToolStrategy`

This conversion happens at model binding time, so middleware can override it by setting a different `ResponseFormat` in `wrap_model_call`.

## State Schema Resolution

The factory merges state schemas in this order:

1. Middleware `state_schema`s (in registration order)
2. User-provided `state_schema` (if any)

The user's schema wins on field conflicts. This allows:
- Middleware to extend state without forcing the user to know about it
- User to override middleware state field definitions (e.g., replace a field's reducer)

Example:

```python
class CustomState(AgentState):
    user_id: str  # Add custom field

agent = create_agent(
    model, tools,
    state_schema=CustomState,
    middleware=[SomeMiddleware()],  # SomeMiddleware also extends state
)
```

The final graph uses a merged schema with all fields.

## Graph Construction Details

### Schema Resolution

The factory calls `_resolve_schemas(state_schemas)` to merge middleware and user schemas, respecting field annotations like `OmitFromInput` and `OmitFromOutput`. This generates three schemas:
- **State schema**: All fields (used internally for graph state)
- **Input schema**: Accepts `list[AnyMessage | dict]` for messages; omits fields marked `OmitFromInput`
- **Output schema**: Returns `list[AnyMessage]` and optional `structured_response`; omits fields marked `OmitFromOutput`

### Nodes and Edges

The factory constructs nodes for:
1. **Model node**: Wrapped with both sync and async implementations via `RunnableCallable`
2. **Tools node** (optional): Only if tools are defined or middleware has wrap_tool_call
3. **Middleware nodes**: For each middleware implementing before_agent, before_model, after_model, or after_agent

Edges are added based on:
- Presence of tools
- Presence of structured output tools
- Middleware hook configuration
- Tool return_direct flags

Conditional edges use routing functions:
- `model_to_tools`: Routes from model/after_model to tools or end based on tool_calls, structured output, and jump_to
- `tools_to_model`: Routes from tools back to loop_entry or end based on return_direct, structured output, and remaining tool calls

### Middleware Node Integration

Each middleware hook becomes a graph node named `{middleware.name}.{hook_name}` (e.g., `RetryMiddleware.before_model`). Middleware hooks are chained:
- **before_agent chain**: First middleware before_agent → next middleware before_agent → ... → loop_entry_node
- **before_model chain**: First middleware before_model → next before_model → ... → model
- **after_model chain**: First middleware after_model → next after_model → ... (conditional routing based on tools)
- **after_agent chain**: model/tools → first after_agent → next after_agent → ... → END

## Graph Compilation and Execution

Once the factory constructs the graph, it compiles it with LangGraph's `StateGraph.compile()`. This:

- **Validates** node and edge definitions
- **Freezes** the schema and topology
- **Prepares** for execution (checkpointing, interrupts, etc.)
- **Returns** a `CompiledStateGraph` object

### Execution Modes

```python
# Synchronous streaming
for chunk in agent.stream({"messages": [...]}, stream_mode="updates"):
    print(chunk)

# Asynchronous streaming
async for chunk in agent.astream({"messages": [...]}):
    print(chunk)

# Blocking invocation
result = agent.invoke({"messages": [...]})
```

### Checkpointing and Persistence

Checkpointers persist state at each node boundary, enabling:
- **Chat memory**: Resume a conversation from any point
- **Human-in-the-loop**: Interrupt, inspect, and resume
- **Debugging**: Replay execution with modified state

```python
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string(":memory:")
agent = create_agent(
    model, tools,
    checkpointer=checkpointer,
    interrupt_before=["model"],  # Pause before model calls
)

# Invoke with a thread ID to save state
config = {"configurable": {"thread_id": "user_123"}}
result = agent.invoke({"messages": [...]}, config=config)

# Resume later
result = agent.invoke({"messages": [...]}, config=config)  # Resumes from checkpoint
```

## Tracing and Observability

The factory integrates with LangSmith for tracing:

- Each middleware hook is traced as a separate span
- Model calls are traced with inputs/outputs
- Tool executions are recorded
- Trace policies can filter sensitive data

### Custom Trace Policies

Middleware can declare a `trace_policy` to shape what is recorded:

```python
from langchain.agents.middleware import TracePolicy, omit_payload

class MyMiddleware(AgentMiddleware):
    trace_policy = TracePolicy(process_inputs=omit_payload)
    
    def wrap_model_call(self, request, handler):
        return handler(request)
```

Trace policies control what `process_inputs` and `process_outputs` functions record. They are resolved at **call time**, allowing `configure_trace_policy` to set process-wide defaults that apply even to already-built agents.

### Global Trace Defaults

```python
from langchain.agents.middleware import configure_trace_policy, TracePolicy, omit_payload

# Set once at startup
configure_trace_policy(TracePolicy(process_inputs=omit_payload))

# All agents built before or after this call inherit the default
agent = create_agent(model, tools)
```

Middleware `trace_policy` takes precedence over the global default.

## Error Handling

### Dynamic Tool Validation

If middleware adds tools to `request.tools` in `wrap_model_call` that aren't registered upfront, the factory raises `ValueError` unless `wrap_tool_call` is defined (which can handle dynamic tools). The error message lists available tool names and guidance.

### Structured Output Errors

- **MultipleStructuredOutputsError**: Raised when model returns multiple structured output tool calls when only one is expected.
- **StructuredOutputValidationError**: Raised when structured output tool call arguments fail to parse according to the schema.

Middleware can implement custom error handling in `wrap_model_call` or via error messages in `ToolMessage` responses.

## Extension Points

### Custom Middleware

Extend `AgentMiddleware` and implement any combination of hooks. Declare `state_schema` to extend state, `tools` to register tools, or `trace_policy` to customize tracing.

### Custom Transformers

Pass `transformers` to `create_agent` to register stream transformers that filter or enrich event streams. Transformers are scope-aware factories invoked at each stream invocation.

### Custom State

Pass `state_schema` to extend `AgentState` with custom fields. Middleware also define state extensions, merged in order with user schema winning on conflicts.

### Hook Decorators

The `@before_agent`, `@before_model`, `@after_model`, `@after_agent`, `@wrap_model_call`, and `@wrap_tool_call` decorators enable functional middleware composition outside of class definitions (useful for standalone functions or simpler patterns).
