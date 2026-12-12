---
type: Architecture
title: Agent Execution API
description: Reference documentation for invoking and streaming LangChain agents, including compiled graph methods, state input/output, error handling, and event structures.
tags: [agent-execution, control-flow, middleware, streaming, error-handling]
verified:
  - by: openwiki/0.5.0
    at: 2026-12-12T08:18:11.243Z
sources:
  - id: openwiki-source-71e882e1ac9757ea8e959a7c
    resource: repo://libs/langchain_v1/langchain/agents/factory.py
  - id: openwiki-source-03e8ca0eebe37feda8566793
    resource: repo://libs/langchain_v1/langchain/agents/middleware/types.py
generated: { by: "openwiki/0.5.0", at: "2026-12-12T08:18:11.243Z" }
---

## Overview

The LangChain agent system returns a compiled `CompiledStateGraph` from `create_agent()` that orchestrates a structured state-driven execution loop. This compiled graph is a LangGraph runnable that supports both synchronous and asynchronous invocation patterns. Callers invoke agents using standard LangGraph methods (`invoke()`, `ainvoke()`, `stream()`, `astream()`) with input state containing messages, and receive final state containing processed messages and optional structured responses.

The agent execution model processes user input through a sequence of nodes: initialization hooks, model invocation, tool dispatch, and termination logic, all mediated by pluggable middleware. The loop operates as a state machine with conditional edges that determine whether to invoke tools, retry the model, jump to alternative nodes, or terminate based on tool results and structured output.

## Compiled Graph Return Type

The `create_agent()` function returns a `CompiledStateGraph[AgentState[ResponseT], ContextT, InputAgentState, OutputAgentState[ResponseT]]` where:

- **StateT** = `AgentState[ResponseT]`: The full runtime state containing messages, structured_response, and jump_to.
- **ContextT**: The optional runtime context type (defaults to `None` if not specified).
- **InputAgentState**: The input schema (messages only).
- **OutputAgentState[ResponseT]**: The output schema (messages + optional structured_response).

This compiled graph is a Runnable and supports all standard LangGraph invocation methods.

## Invocation Methods

### invoke(input, config=None, **kwargs)

Synchronously invokes the agent with the given input.

**Input State:**
```python
{
    "messages": [
        {"role": "user", "content": "..."},
        # or HumanMessage(), AIMessage(), ToolMessage(), etc.
    ]
}
```

**Output State:**
```python
{
    "messages": [...],  # Full message history
    "structured_response": {...}  # Only if response_format was provided
}
```

**Configuration (via config parameter):**
```python
{
    "configurable": {
        "thread_id": "thread-123",  # For multi-turn persistence with checkpointer
    },
    "recursion_limit": 9999,  # Default, controls max loop iterations
    "stream_mode": "updates",  # Allowed in stream(), not invoke()
}
```

**Example:**
```python
graph = create_agent(model="openai:gpt-4", tools=[...])
result = graph.invoke(
    {"messages": [{"role": "user", "content": "What is 2+2?"}]},
    config={"configurable": {"thread_id": "user-123"}}
)
print(result["messages"][-1].content)
print(result.get("structured_response"))  # None if no response_format
```

### ainvoke(input, config=None, **kwargs)

Asynchronous version of `invoke()`. Identical interface but returns an awaitable.

```python
async def run_agent():
    graph = create_agent(model="openai:gpt-4", tools=[...])
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "..."}]},
    )
    return result
```

### stream(input, config=None, stream_mode="updates", **kwargs)

Streams output from the agent in real-time. Useful for displaying progress or intermediate results.

**stream_mode options:**

- **"updates"** (default): Yields `{node_name: state_updates}` for each node execution.
  ```python
  for chunk in graph.stream({"messages": [...]}):
      # chunk = {"model": {"messages": [AIMessage(...)]}}
      # chunk = {"tools": {"messages": [ToolMessage(...)]}}
      print(chunk)
  ```

- **"values"**: Yields the full state after each node.
  ```python
  for chunk in graph.stream({"messages": [...]}, stream_mode="values"):
      # chunk = {"messages": [...], "structured_response": ...}
      print(chunk)
  ```

- **"events"** or **"messages"**: Deprecated stream modes for LangSmith event tracing.

**Example with streaming:**
```python
graph = create_agent(model="openai:gpt-4", tools=[...])
for chunk in graph.stream(
    {"messages": [{"role": "user", "content": "Who won the 2024 election?"}]},
    stream_mode="updates"
):
    print(chunk)
    # Output:
    # {"model": {"messages": [AIMessage(...)]}}
    # {"tools": {"messages": [ToolMessage(...)]}}
    # {"model": {"messages": [AIMessage(...)]}}
```

### astream(input, config=None, stream_mode="updates", **kwargs)

Asynchronous version of `stream()`. Yields values via async iteration.

```python
async def run_streaming():
    graph = create_agent(model="openai:gpt-4", tools=[...])
    async for chunk in graph.astream(
        {"messages": [{"role": "user", "content": "..."}]},
        stream_mode="updates"
    ):
        print(chunk)
```

## Agent State and Schema

The agent maintains an `AgentState` with three core fields:

- **`messages`** – The conversation history, reduced via `add_messages` to accumulate messages across loop iterations. Each message is either a `UserMessage`, `AIMessage`, `ToolMessage`, or `SystemMessage`. **Always present in input and output.**
- **`structured_response`** – Optional parsed output when `response_format` is specified; **omitted from input schema but included in output schema when response_format is configured.**
- **`jump_to`** – Ephemeral internal field for middleware to request jumping to specific nodes (`"model"`, `"tools"`, or `"end"`). Cleared each step.

Middleware can extend this base schema by defining their own `state_schema` typed dict. All schemas are merged during agent creation, with the explicit `state_schema` parameter winning conflicts.

### Input Schema (InputAgentState)

```python
class InputAgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage | dict[str, Any]], add_messages]]
```

Accepts messages as LangChain message objects or dicts with `role` and `content`.

### Output Schema (OutputAgentState[ResponseT])

```python
class OutputAgentState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    structured_response: NotRequired[ResponseT]  # Only if response_format is set
```

The output always includes full messages history. Structured response is only present if `response_format` was provided during agent creation.

## Core Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant Agent as Agent Graph
    participant Model as Model Node
    participant Tools as Tools Node
    participant Middleware as Middleware Hooks

    User->>Agent: invoke with messages
    activate Agent
    
    Agent->>Middleware: before_agent (once)
    Middleware-->>Agent: state updates
    
    loop Until termination
        Agent->>Middleware: before_model
        Middleware-->>Agent: state updates
        
        Agent->>Model: invoke model
        activate Model
        Model->>Model: bind tools, add system message
        Model->>Model: call LLM
        Model->>Model: parse structured output if needed
        Model-->>Agent: AIMessage with tool_calls
        deactivate Model
        
        Agent->>Middleware: after_model
        Middleware-->>Agent: state updates or jump_to
        
        alt No tool calls or explicit termination
            Agent->>Agent: conditional edge to exit
        else Has pending tool calls
            Agent->>Tools: dispatch tool calls
            activate Tools
            Tools->>Middleware: wrap_tool_call (per tool)
            Middleware-->>Tools: result or override
            Tools-->>Agent: ToolMessage with results
            deactivate Tools
        end
    end
    
    Agent->>Middleware: after_agent (once)
    Middleware-->>Agent: state updates
    
    Agent->>User: return final messages + structured_response
    deactivate Agent
```

## Execution Phases

### 1. Entry Initialization (`before_agent`)

When the graph is invoked, the first node runs any middleware `before_agent` hooks in sequence (if declared). Each hook:
- Receives the current state and runtime context.
- Returns optional state updates (e.g., prepending system context, adjusting message format).
- Runs exactly once per agent invocation.

If no `before_agent` hook is defined, the agent skips directly to `before_model` or `model`.

### 2. Model Invocation

The model node prepares a `ModelRequest` with:
- The language model instance.
- Messages from state (after patching invalid tool calls).
- System message (if provided at creation time).
- Available tools list.
- Current response format (structured output specification).
- Runtime context.

**Middleware wrapping:** If any middleware implements `wrap_model_call` (sync) or `awrap_model_call` (async), the handlers compose into a middleware stack (first declared = outermost layer). Each middleware can:
- Retry the model by calling the handler multiple times.
- Short-circuit by returning a cached result without calling the handler.
- Modify the request before passing to the handler.
- Transform the response (e.g., rewrite content, inject structured data).

**Model execution:** The composed handler invokes the actual model:
1. Binds tools and response format to the model instance.
2. Calls the model's `invoke` or `ainvoke` with the message history.
3. Processes the output:
   - For **provider-native structured output** (ProviderStrategy), parses the structured response directly from the model output.
   - For **tool-based structured output** (ToolStrategy), checks if the model called a structured output tool and parses its arguments.
   - For standard tool calls, returns the `AIMessage` with tool_calls intact.
4. Returns a `ModelResponse` containing the messages and optional structured response.

**Pre-model hooks:** Before the model is called, any `before_model` middleware hooks run, allowing final adjustments to messages or request state.

**Post-model hooks:** After the model returns, any `after_model` hooks run, receiving the updated state with the model's response. They can update state or set `jump_to` to override the default routing logic.

### 3. Conditional Routing (Model to Next)

After the model responds, the graph uses the `loop_exit_node` (typically `after_model` if defined, else `model`) to decide what happens next:

- **Explicit jump_to:** If a `before_model` or `after_model` hook sets `state["jump_to"]` to `"model"`, `"tools"`, or `"end"`, that destination is used.
- **Structured output produced:** If `state["structured_response"]` is not None (fresh from this call), exit to `end_destination`.
- **Tool calls with pending executions:** If the AIMessage has `tool_calls` and some are not yet answered (no matching `ToolMessage` exists), send each pending tool call to the tools node.
- **Synthetic tool messages:** If the AIMessage has tool_calls but no pending calls remain (middleware injected `ToolMessage`s), loop back to `model` for reprocessing.
- **No tool calls:** If the AIMessage has no `tool_calls`, exit to the end node.

### 4. Tool Execution

The tools node runs when there are pending tool calls:

1. **Tool lookup:** For each pending tool call, find the corresponding `BaseTool` in the `ToolNode`.
2. **Middleware wrapping:** If any middleware implements `wrap_tool_call` (sync) or `awrap_tool_call` (async), compose the wrappers (first = outermost). Each wrapper can:
   - Retry the tool.
   - Short-circuit with a cached or fallback result.
   - Redirect execution to a different tool.
   - Log or audit the call.
3. **Execution:** Call the tool with the provided arguments.
4. **Result:** Return a `ToolMessage` containing the output, or a `Command` for more complex state updates.

Tools node also handles return_direct: if all executed tools have `return_direct=True`, routing exits the loop after tool execution.

### 5. Loop Back or Exit

After tools execute, the `tools_to_model_edge` decides:

- **return_direct on all tools:** Exit to end.
- **Structured output tool executed:** Exit to end (structured response is complete).
- **Otherwise:** Loop back to `before_model` (or `model` if no `before_model` hook) to process results.

### 6. Exit Finalization (`after_agent`)

After the loop terminates, any `after_agent` hooks run in reverse order (last declared = first to run). These hooks:
- Receive the final state.
- Can perform cleanup, logging, or final state mutations.
- Run exactly once at the very end, before the graph returns.

## Middleware Integration

Middleware is registered when calling `create_agent(middleware=[...])`. Each middleware instance is a subclass of `AgentMiddleware` and can define:

- **Lifecycle hooks** – `before_agent`, `abefore_agent`, `before_model`, `abefore_model`, `after_model`, `aafter_model`, `after_agent`, `aafter_agent`.
- **Model call wrapping** – `wrap_model_call`, `awrap_model_call` for retry, caching, or fallback logic.
- **Tool call wrapping** – `wrap_tool_call`, `awrap_tool_call` for audit, retry, or redirection.
- **State extension** – `state_schema` to add custom fields to the agent state.
- **Tools** – Additional tools made available to the model via the middleware.
- **Transformers** – Stream transformers for observability or message transformation.
- **Trace policy** – Optional policy to control what is logged to LangSmith.

### Middleware Composition

- **Multiple middleware:** Middleware instances are composed in registration order (first = outermost layer).
- **before_agent chain:** Run in order; each passes to the next.
- **before_model chain:** Run in order; each passes to the next; the last feeds to `model`.
- **after_model chain:** Run in reverse order (last = first to execute).
- **after_agent chain:** Run in reverse order (last = first to execute).

Each hook node can return state updates or set `jump_to` to redirect the flow.

## Structured Output Handling

When `response_format` is provided to `create_agent`, the agent supports two strategies:

### ProviderStrategy

The model natively supports structured output (e.g., OpenAI's `response_format`, Claude's `tool_choice`). The model is bound with the response format, and the model's output is parsed directly to extract the structured response.

### ToolStrategy

The structured output is represented as a tool the model can call. When the model invokes the structured output tool:
1. The tool's arguments are parsed as the structured response.
2. A `ToolMessage` confirms the tool call.
3. The loop exits.

### Auto-Detection

When a raw Pydantic model or dict schema is passed as `response_format`, the agent auto-detects the best strategy based on model capabilities at runtime. Provider-native support is checked first; if unavailable, `ToolStrategy` is used.

## Error Handling and Validation

### Invalid Tool Calls

If the model produces malformed tool calls (truncated or invalid arguments), they are patched before the next model invocation. A synthetic `ToolMessage` explains the error, allowing the model to retry.

### Structured Output Validation

If parsing a structured output schema fails:
- The error is caught and handled according to `response_format.handle_errors`.
- If configured to retry, a `ToolMessage` with the error is added; the loop repeats.
- If not configured to retry, the validation error is raised.

**Error Handling Options:**
```python
# Retry on all errors
response_format = ToolStrategy(schema=MySchema, handle_errors=True)

# Retry on specific error types
response_format = ToolStrategy(
    schema=MySchema, 
    handle_errors=(ValueError, ValidationError)
)

# Custom error message
response_format = ToolStrategy(
    schema=MySchema,
    handle_errors="Please provide valid data matching the required format."
)

# No retry
response_format = ToolStrategy(schema=MySchema, handle_errors=False)
```

### Dynamic Tool Errors

If middleware adds tools via `wrap_model_call` that weren't registered upfront, a `ValueError` is raised with guidance:

```
Middleware added tools that the agent doesn't know how to execute.

Unknown tools: [...]
Registered tools: [...]

This happens when middleware modifies `request.tools` in `wrap_model_call` to include
tools that weren't passed to `create_agent()`.

Option 1: Register tools at agent creation
    Pass tools to `create_agent(tools=[...])` or set them on middleware.tools

Option 2: Handle dynamic tools in middleware
    Implement `wrap_tool_call` to execute tools added dynamically
```

## Graph Structure

The compiled graph includes:

- **model** node – Invokes the language model, returns Commands with updated messages and structured_response.
- **tools** node – Executes pending tool calls (if tools exist).
- **Middleware nodes** – One per hook per middleware: `{middleware.name}.before_agent`, `{middleware.name}.before_model`, `{middleware.name}.after_model`, `{middleware.name}.after_agent`.
- **START** – Entry point, connects to the first middleware or `model` node.
- **END** – Exit point, reached after the loop terminates.

### Conditional Edges

- **model → tools/exit** – Decided by `_make_model_to_tools_edge`: routes based on pending tool calls and structured output completion.
- **tools → model/exit** – Decided by `_make_tools_to_model_edge`: routes based on return_direct and tool execution success.
- **Middleware jump edges** – If a middleware hook declares `can_jump_to` targets, the graph adds conditional edges to enable middleware to redirect flow.

### Recursion and Limits

The graph is compiled with `recursion_limit=9_999` to support long agentic loops without premature cutoff.

## Request and Response Types

### ModelRequest

Contains all information needed to invoke the model:
- **model** – The `BaseChatModel` instance.
- **messages** – Conversation history (excludes system message).
- **system_message** – Optional `SystemMessage` to prepend.
- **tools** – List of available `BaseTool` instances and built-in tool dicts.
- **tool_choice** – Optional tool choice constraint.
- **response_format** – Optional structured output specification.
- **state** – The full agent state.
- **runtime** – LangGraph `Runtime` for access to context and store.
- **model_settings** – Additional kwargs to pass to `model.bind()`.

Middleware can use `request.override()` to create a new request with selective modifications (immutable pattern).

### ModelResponse

The result of model invocation:
- **result** – List of messages (typically a single `AIMessage`, or `AIMessage` + `ToolMessage` for tool-based structured output).
- **structured_response** – Parsed structured data if `response_format` was specified and successfully parsed.

### ExtendedModelResponse

Used in `wrap_model_call` to return a model response alongside an optional `Command` for additional state updates. Commands may not use `goto`, `resume`, or `graph` (not yet supported).

## Execution Variants

### Sync vs. Async

- **Sync execution** – Graph uses `model_node` and sync middleware hooks (`before_agent`, `before_model`, etc.). Tools node executes synchronously.
- **Async execution** – Graph uses `amodel_node` and async hooks (`abefore_agent`, `abefore_model`, etc.). Tools node executes asynchronously.

The framework automatically picks sync or async based on which hooks and methods are implemented. If only async is defined but sync is used, a `NotImplementedError` is raised with guidance to implement the sync version or use async invocation.

### No Tools

If no tools are provided and no middleware adds tools, the graph consists of just the model node and exit. The loop terminates immediately after the first model invocation.

## Configuration and Operations

### Parameters to create_agent

- **model** – String identifier or `BaseChatModel` instance.
- **tools** – Optional list of `BaseTool`, callable, or tool dict.
- **system_prompt** – Optional system message content.
- **middleware** – Sequence of `AgentMiddleware` instances.
- **response_format** – Optional `ToolStrategy`, `ProviderStrategy`, or Pydantic schema.
- **state_schema** – Optional custom state schema extending `AgentState`.
- **context_schema** – Optional runtime context schema.
- **checkpointer** – Optional checkpoint saver for persistence.
- **store** – Optional cross-thread data store.
- **interrupt_before/interrupt_after** – Optional node names to interrupt at.
- **debug** – Enable verbose logging.
- **cache** – Optional execution cache.
- **transformers** – Optional stream transformer factories.

### Checkpointing and Persistence

When a `checkpointer` is provided, the graph persists state to disk or a remote store. Each invocation with a `thread_id` in the config retrieves the prior state and resumes from there, enabling multi-turn conversations and pause-resume workflows.

**Example with checkpointing:**
```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
graph = create_agent(
    model="openai:gpt-4",
    tools=[...],
    checkpointer=checkpointer
)

# First turn
result1 = graph.invoke(
    {"messages": [{"role": "user", "content": "My name is Alice"}]},
    config={"configurable": {"thread_id": "user-1"}}
)

# Second turn - state is restored from checkpoint
result2 = graph.invoke(
    {"messages": [{"role": "user", "content": "What is my name?"}]},
    config={"configurable": {"thread_id": "user-1"}}
)
```

### Observability and Tracing

- Each middleware hook is wrapped with `@traceable` from LangSmith, capturing inputs, outputs, duration, and errors.
- Trace policies on middleware can filter what is recorded (e.g., `omit_payload` to redact message content).
- Built-in stream transformers (e.g., `ToolCallTransformer`) provide finer-grained observability.

## Extension Points

1. **Custom middleware** – Subclass `AgentMiddleware` and implement any hooks or wrappers.
2. **State extensions** – Define a custom `state_schema` TypedDict and merge it via middleware or pass directly to `create_agent`.
3. **Tool wrapping** – Use `wrap_tool_call` to intercept, retry, or redirect tool execution.
4. **Model wrapping** – Use `wrap_model_call` for caching, fallback, or retrying model invocations.
5. **Stream transformers** – Register custom transformer factories to reshape or filter stream output (deprecated for new code).
6. **Conditional edges** – Middleware can return `jump_to` to override default routing logic.
7. **Dynamic tools** – Middleware can return tools in `wrap_model_call` if `wrap_tool_call` is defined to handle them.

## Testing and Debugging

- **debug=True** – Enable verbose logging to trace node execution and state transitions.
- **Model simulation** – Use `AIMessage` mocks in tests to simulate model responses without calling the actual LLM.
- **Middleware isolation** – Test individual middleware hooks in isolation by calling them with mock `state` and `runtime`.
- **Graph inspection** – Use `graph.get_graph()` to inspect the compiled graph structure and edges.

**Example test:**
```python
from langchain_core.messages import AIMessage, HumanMessage

def test_agent():
    # Create agent without actual LLM for testing
    graph = create_agent(
        model=FakeModel(),  # Mock model that returns fixed response
        tools=[...],
    )
    
    result = graph.invoke({
        "messages": [HumanMessage(content="test")]
    })
    
    assert len(result["messages"]) > 1
    assert any(isinstance(m, AIMessage) for m in result["messages"])
```
