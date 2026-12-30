
# 18. Agent Middleware and Customization

## 1. Introduction to Agent Middleware

Middleware is an extensibility mechanism that allows developers to intercept, inspect, modify, and control an agent's execution lifecycle without rewriting the complete agent implementation.

In LangChain v1, middleware provides hooks around important execution stages, including:

- Agent initialization.
- Model invocation.
- Model response processing.
- Tool execution.
- Agent completion.

Middleware allows developers to implement cross-cutting capabilities such as:

- Dynamic system prompts.
- Model selection and routing.
- Tool authorization.
- Input and output validation.
- PII detection and redaction.
- Request logging.
- Token and execution limits.
- Retry and fallback behavior.
- Conversation summarization.
- Human approval.
- Custom state management.
- Performance monitoring.

### 1.1 Why middleware is important

Without middleware, developers often place the same logic inside multiple agents.

For example:

```text
Agent A
  - Authentication
  - Logging
  - Retry
  - PII filtering
  - Tool execution

Agent B
  - Authentication
  - Logging
  - Retry
  - PII filtering
  - Tool execution

Agent C
  - Authentication
  - Logging
  - Retry
  - PII filtering
  - Tool execution
```

This creates duplicated code and inconsistent behavior.

With middleware:

```text
                 Shared Middleware
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
        Agent A       Agent B       Agent C
          |             |             |
          +-------------+-------------+
                        |
                 Agent Execution
```

Each agent can reuse the same middleware components.

### 1.2 Middleware versus tools

| Middleware                            | Tool                                    |
| ------------------------------------- | --------------------------------------- |
| Controls agent execution              | Performs a specific operation           |
| Runs at lifecycle hooks               | Runs when invoked                       |
| Can intercept model calls             | Usually called by the model or workflow |
| Can intercept tool calls              | Implements the tool's functionality     |
| Handles cross-cutting concerns        | Handles task-specific operations        |
| Usually invisible as a model decision | Often exposed to the model              |

Example:

- A database search tool retrieves records.
- Middleware verifies that the current user is authorized before that tool executes.

### 1.3 Middleware versus callbacks

Callbacks are commonly used for events such as logging, tracing, and observing execution.

Middleware provides a more direct mechanism for controlling execution:

- Modify requests.
- Modify responses.
- Block operations.
- Retry operations.
- Change available tools.
- Update agent state.
- Control execution flow.

Middleware is therefore useful when observation alone is insufficient.

---

## 2. LangChain Middleware Architecture

In LangChain v1, middleware is integrated with agent creation through the `middleware` argument of `create_agent`.

### 2.1 Installation

```bash
pip install -U langchain langchain-openai
```

Example setup:

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="YOUR_SUPPORTED_MODEL"
)

agent = create_agent(
    model=model,
    tools=[],
    middleware=[]
)
```

The example uses an empty middleware list because individual middleware components are introduced in the following sections.

### 2.2 High-level execution architecture

```text
                 User Input
                      |
                      v
                 Agent Runtime
                      |
                      v
              before_agent hooks
                      |
                      v
                Agent Loop
                      |
              +-------+-------+
              |               |
              v               v
        before_model     Tool Execution
              |               |
              v               v
         Model Call       Tool Call
              |               |
              v               v
        wrap_model_call  wrap_tool_call
              |               |
              v               v
         after_model      Tool Result
              |               |
              +-------+-------+
                      |
                      v
                 Next Step
                      |
                      v
              after_agent hooks
                      |
                      v
                  Response
```

This is a conceptual overview. Exact hook invocation and control-flow details depend on the middleware type and execution path.

### 2.3 Middleware execution categories

LangChain middleware provides two major hook styles:

1. Node-style hooks.
2. Wrap-style hooks.

| Category   | Purpose                                    | Main hooks                                                           |
| ---------- | ------------------------------------------ | -------------------------------------------------------------------- |
| Node-style | Execute logic at specific lifecycle points | `before_agent`, `before_model`, `after_model`, `after_agent` |
| Wrap-style | Intercept an operation through a handler   | `wrap_model_call`, `wrap_tool_call`                              |

---

## 3. Understanding Middleware Lifecycle Hooks

A hook is a function or method executed at a particular stage of agent execution.

### 3.1 Complete hook reference

| Hook                | Execution timing             | Common use cases                        |
| ------------------- | ---------------------------- | --------------------------------------- |
| `before_agent`    | Once before agent execution  | Input validation, initialization        |
| `before_model`    | Before each model invocation | Context modification, message filtering |
| `after_model`     | After each model response    | Response inspection, state updates      |
| `after_agent`     | Once after agent completion  | Cleanup, persistence, final logging     |
| `wrap_model_call` | Around each model invocation | Retry, fallback, model routing          |
| `wrap_tool_call`  | Around each tool invocation  | Authorization, auditing, retry          |

### 3.2 Node-style hook execution

Node-style hooks execute at a specific point in the agent lifecycle.

They are suitable for:

- Logging.
- Validation.
- State updates.
- Context preparation.
- Message processing.
- Execution checks.

Example:

```python
from typing import Any

from langchain.agents.middleware import (
    before_agent,
    after_agent,
    AgentState,
)
from langgraph.runtime import Runtime


@before_agent
def initialize_agent(
    state: AgentState,
    runtime: Runtime
) -> dict[str, Any] | None:

    print("Agent execution started")

    return None


@after_agent
def finish_agent(
    state: AgentState,
    runtime: Runtime
) -> dict[str, Any] | None:

    print("Agent execution completed")

    return None
```

The returned dictionary represents state updates. Returning `None` means no state update is required.

### 3.3 `before_agent`

Runs once before an agent invocation.

Typical responsibilities:

- Validate initial input.
- Initialize request metadata.
- Load permitted context.
- Prepare external resources.
- Initialize execution tracking.
- Reject invalid requests.

Example:

```python
from langchain.agents.middleware import (
    before_agent,
    AgentState,
)
from langgraph.runtime import Runtime


@before_agent
def validate_initial_state(
    state: AgentState,
    runtime: Runtime
):
    if not state.get("messages"):
        raise ValueError(
            "At least one message is required."
        )

    return None
```

Do not use this hook as the only authorization boundary for individual tools. Authorization must also be enforced when sensitive operations execute.

### 3.4 `before_model`

Runs before each model call.

Useful for:

- Modifying messages.
- Applying context policies.
- Checking conversation length.
- Removing unnecessary context.
- Preparing dynamic instructions.
- Enforcing model-call policies.

Example:

```python
from langchain.agents.middleware import (
    before_model,
    AgentState,
)
from langgraph.runtime import Runtime


@before_model
def inspect_messages(
    state: AgentState,
    runtime: Runtime
):
    message_count = len(state["messages"])

    print(
        f"Messages before model call: {message_count}"
    )

    return None
```

### 3.5 `after_model`

Runs after the model returns a response.

Useful for:

- Inspecting model output.
- Recording response metadata.
- Updating state.
- Detecting invalid responses.
- Applying post-generation policies.

Example:

```python
from langchain.agents.middleware import (
    after_model,
    AgentState,
)
from langgraph.runtime import Runtime


@after_model
def inspect_model_response(
    state: AgentState,
    runtime: Runtime
):
    if state["messages"]:
        last_message = state["messages"][-1]

        print(
            "Model response received:",
            last_message.type
        )

    return None
```

### 3.6 `after_agent`

Runs after agent execution completes.

Useful for:

- Saving execution summaries.
- Recording metrics.
- Releasing resources.
- Updating application records.
- Sending completion notifications.

Example:

```python
from langchain.agents.middleware import (
    after_agent,
    AgentState,
)
from langgraph.runtime import Runtime


@after_agent
def record_completion(
    state: AgentState,
    runtime: Runtime
):
    print(
        "Final message count:",
        len(state["messages"])
    )

    return None
```

Cleanup operations should be designed carefully. If a cleanup operation fails, determine whether it should fail the entire request or be reported separately.

---

## 4. Wrap-Style Middleware

Wrap-style middleware intercepts an operation through a handler callback.

Unlike node-style hooks, wrap-style middleware controls when and how the underlying operation executes.

The middleware can:

1. Call the handler once for normal execution.
2. Call it multiple times for retries.
3. Avoid calling it to short-circuit execution.
4. Modify the request before passing it to the handler.
5. Inspect or transform the returned result.

### 4.1 `wrap_model_call`

Intercepts model execution.

Common applications:

- Model selection.
- Model fallback.
- Retry policies.
- Request modification.
- Response inspection.
- Model-call caching.
- Model-call metrics.

Example:

```python
from typing import Callable

from langchain.agents.middleware import (
    wrap_model_call,
    ModelRequest,
    ModelResponse,
)


@wrap_model_call
def model_monitoring(
    request: ModelRequest,
    handler: Callable[
        [ModelRequest],
        ModelResponse
    ],
) -> ModelResponse:

    print("Model call started")

    response = handler(request)

    print("Model call completed")

    return response
```

The handler performs the actual model invocation.

### 4.2 `wrap_tool_call`

Intercepts tool execution.

Common applications:

- Permission checks.
- Tool-call logging.
- Retry policies.
- Input inspection.
- Output transformation.
- Execution timing.
- Security auditing.

Example:

```python
from typing import Callable

from langchain.agents.middleware import (
    wrap_tool_call,
    ToolCallRequest,
)
from langchain.messages import ToolMessage


@wrap_tool_call
def monitor_tool_execution(
    request: ToolCallRequest,
    handler: Callable
):

    tool_name = request.tool_call["name"]

    print(
        f"Executing tool: {tool_name}"
    )

    result = handler(request)

    print(
        f"Tool completed: {tool_name}"
    )

    return result
```

A tool handler may return a `ToolMessage` or a `Command`, depending on the execution operation.

### 4.3 Short-circuiting

Middleware can prevent an operation from executing.

Conceptual example:

```python
@wrap_tool_call
def block_unauthorized_tool(
    request,
    handler
):
    tool_name = request.tool_call["name"]

    if tool_name == "delete_database":
        raise PermissionError(
            "This operation is not permitted."
        )

    return handler(request)
```

This example demonstrates the interception point. In a production agent, use a deliberate error-handling policy so that the exception is either safely surfaced or terminates execution as intended.

### 4.4 Handler invocation rules

| Handler behavior               | Meaning                     |
| ------------------------------ | --------------------------- |
| Call once                      | Normal execution            |
| Call multiple times            | Retry or repeated execution |
| Do not call                    | Short-circuit               |
| Modify request then call       | Request transformation      |
| Inspect response after calling | Response monitoring         |

Never retry a non-idempotent tool operation without first determining whether the previous attempt completed.

---

## 5. Decorator-Based Middleware

LangChain provides decorators for creating middleware without defining a complete class.

Decorators are useful when:

- Middleware logic is small.
- A single hook is required.
- The implementation is function-oriented.
- The behavior does not require a complex reusable object.

### 5.1 Available decorators

| Decorator            | Purpose                                        |
| -------------------- | ---------------------------------------------- |
| `@before_agent`    | Execute logic before agent invocation          |
| `@before_model`    | Execute logic before each model call           |
| `@after_model`     | Execute logic after each model response        |
| `@after_agent`     | Execute logic after agent completion           |
| `@wrap_model_call` | Intercept model execution                      |
| `@wrap_tool_call`  | Intercept tool execution                       |
| `@dynamic_prompt`  | Generate dynamic system prompts                |
| `@hook_config`     | Configure supported hook control-flow behavior |

### 5.2 Registering decorator middleware

```python
from langchain.agents import create_agent

from langchain.agents.middleware import (
    before_agent,
    before_model,
    after_model,
    after_agent,
)


@before_agent
def start_logging(state, runtime):
    print("Starting agent")


@before_model
def before_llm(state, runtime):
    print("Preparing model request")


@after_model
def after_llm(state, runtime):
    print("Model response received")


@after_agent
def finish_logging(state, runtime):
    print("Agent completed")


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    middleware=[
        start_logging,
        before_llm,
        after_llm,
        finish_logging,
    ],
)
```

The decorated functions produce middleware instances that can be supplied to the agent.

### 5.3 When to use decorators

Use decorators for:

- Request validation.
- Simple logging.
- Message inspection.
- Small state updates.
- Lightweight model interception.

Use a custom class when the middleware needs:

- Configuration.
- Multiple related hooks.
- Shared internal state.
- Reusable policies.
- Custom state schemas.
- Complex lifecycle behavior.

---

## 6. Custom Middleware Classes

A custom middleware class provides a structured way to implement reusable agent behavior.

The base class is:

```python
from langchain.agents.middleware import AgentMiddleware
```

### 6.1 Basic custom middleware

```python
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
)

from langgraph.runtime import Runtime


class LoggingMiddleware(AgentMiddleware):

    def before_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        print("Agent started")

        return None

    def before_model(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        print("Model invocation")

        return None

    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        print("Agent finished")

        return None
```

Register it:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    middleware=[
        LoggingMiddleware()
    ],
)
```

### 6.2 Configurable middleware

A middleware class can accept constructor parameters.

```python
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
)

from langgraph.runtime import Runtime


class MessageCountMiddleware(AgentMiddleware):

    def __init__(
        self,
        max_messages: int = 40
    ):
        super().__init__()

        self.max_messages = max_messages

    def before_model(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        count = len(state["messages"])

        print(
            f"Current messages: {count}"
        )

        if count > self.max_messages:
            print(
                "Conversation is above the configured limit."
            )

        return None
```

Register:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    middleware=[
        MessageCountMiddleware(
            max_messages=30
        )
    ],
)
```

This example observes the message count. It does not automatically truncate messages.

### 6.3 Class versus decorator

| Requirement                   | Decorator     | Class     |
| ----------------------------- | ------------- | --------- |
| One small hook                | Excellent     | Possible  |
| Multiple related hooks        | Possible      | Better    |
| Constructor configuration     | Limited       | Excellent |
| Shared internal configuration | Limited       | Excellent |
| Reusable policy object        | Possible      | Better    |
| Complex middleware            | Less suitable | Better    |

---

## 7. Custom State Schemas

Middleware can use custom state schemas when an agent needs additional execution fields.

Examples:

- Request identifiers.
- User metadata.
- Execution counters.
- Validation status.
- Custom workflow information.
- Application-specific state.

### 7.1 Define a custom schema

```python
from typing import TypedDict

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
)


class CustomAgentState(AgentState):
    request_id: str
    execution_count: int
    validation_status: str
```

### 7.2 Create middleware with custom state

```python
from langgraph.runtime import Runtime


class ExecutionTrackingMiddleware(
    AgentMiddleware
):
    state_schema = CustomAgentState

    def before_agent(
        self,
        state: CustomAgentState,
        runtime: Runtime
    ):
        print(
            "Request:",
            state.get("request_id")
        )

        return {
            "execution_count": 1,
            "validation_status": "started",
        }

    def after_agent(
        self,
        state: CustomAgentState,
        runtime: Runtime
    ):
        return {
            "validation_status": "completed"
        }
```

### 7.3 State update behavior

Node-style hooks can return dictionaries that update the agent state.

Example:

```python
return {
    "execution_count": 5,
    "validation_status": "validated"
}
```

The state update is applied according to the graph's state reducers.

Important considerations:

- Use a compatible state schema.
- Avoid overwriting fields accidentally.
- Use reducers for fields that need aggregation.
- Keep request-specific data isolated.
- Do not store secrets unnecessarily.
- Validate external values before inserting them into state.

For stateful and complex workflows, see:

`23-langgraph-integration-for-langchain.md`

---

## 8. Dynamic Prompt Middleware

Dynamic prompts allow the system to modify the instructions provided to the model according to runtime context.

This is useful when the same agent serves different users, roles, tasks, or execution environments.

### 8.1 Why dynamic prompts?

A support agent may need different instructions depending on the user's role.

```text
                  User Context
                       |
                       v
                 Prompt Selector
                       |
            +----------+----------+
            |                     |
            v                     v
        Customer               Admin
            |                     |
            v                     v
      Customer Prompt        Admin Prompt
            |                     |
            +----------+----------+
                       |
                       v
                      LLM
```

### 8.2 Using `@dynamic_prompt`

```python
from langchain.agents.middleware import (
    dynamic_prompt,
)

from langchain.agents import AgentState
from langchain.messages import SystemMessage


@dynamic_prompt
def generate_system_prompt(
    state: AgentState
):
    return SystemMessage(
        content=(
            "You are a technical support assistant. "
            "Give accurate, concise, and practical answers."
        )
    )
```

Register:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    middleware=[
        generate_system_prompt
    ],
)
```

### 8.3 Context-aware dynamic prompts

A prompt can use trusted runtime context.

```python
from langchain.agents.middleware import (
    dynamic_prompt,
)

from langchain.messages import SystemMessage


@dynamic_prompt
def role_based_prompt(
    state,
    runtime
):
    user_role = runtime.context.user_role

    if user_role == "admin":
        instructions = (
            "You are an administrative assistant. "
            "Follow the application's administrative policies."
        )

    else:
        instructions = (
            "You are a general support assistant. "
            "Provide user-level support only."
        )

    return SystemMessage(
        content=instructions
    )
```

This example assumes the application supplies a context object with a `user_role` field.

The role must be established by trusted application authentication. Never allow the user to become an administrator simply by writing "I am an admin" in a prompt.

### 8.4 Dynamic prompt best practices

- Keep trusted system instructions separate from user input.
- Use authenticated runtime context.
- Avoid embedding secrets in prompts.
- Keep role-specific policies explicit.
- Avoid unnecessarily long instructions.
- Test every prompt variant.
- Version prompts independently.
- Validate the resulting behavior.

Dynamic prompts change instructions; they do not replace authorization enforcement.

---

## 9. Dynamic Model Selection

Different tasks may require different models.

Examples:

- Simple questions: lower-cost model.
- Complex reasoning: more capable model.
- Structured extraction: model with suitable structured-output support.
- Large context: model with sufficient context capacity.

Middleware can inspect a model request and select an appropriate model.

### 9.1 Dynamic model selection architecture

```text
                 Agent Request
                       |
                       v
                Model Middleware
                       |
               Task Classification
                       |
             +---------+---------+
             |                   |
             v                   v
        Simple Task         Complex Task
             |                   |
             v                   v
         Model A             Model B
             |                   |
             +---------+---------+
                       |
                       v
                 Model Response
```

### 9.2 Example with `wrap_model_call`

```python
from langchain.agents.middleware import (
    wrap_model_call,
)


@wrap_model_call
def select_model(
    request,
    handler
):
    message_count = len(
        request.state["messages"]
    )

    if message_count > 20:
        model = advanced_model
    else:
        model = economical_model

    updated_request = request.override(
        model=model
    )

    return handler(updated_request)
```

This is an illustrative routing strategy based on message count. A production router should use meaningful task signals, model capability requirements, and measured cost/latency policies.

### 9.3 Model routing considerations

| Factor              | Routing decision                           |
| ------------------- | ------------------------------------------ |
| Task complexity     | More capable model when needed             |
| Latency requirement | Faster model for time-sensitive tasks      |
| Cost budget         | Economical model where sufficient          |
| Context length      | Model with suitable context capacity       |
| Structured output   | Model with required output support         |
| Tool calling        | Model with compatible tool-calling support |
| Availability        | Fallback when primary model is unavailable |

### 9.4 Model fallback versus model routing

| Model routing                    | Model fallback                 |
| -------------------------------- | ------------------------------ |
| Selects a model based on request | Switches model after failure   |
| Usually happens before execution | Usually happens after an error |
| Optimizes cost and capability    | Improves availability          |
| May be task-dependent            | Usually failure-dependent      |

LangChain also provides prebuilt model fallback middleware, discussed later in this chapter.

---

## 10. Tool Call Interception and Authorization

One of the most important middleware use cases is enforcing application policies around tool execution.

### 10.1 Why tool interception matters

An LLM may generate a tool call that is:

- Invalid.
- Unauthorized.
- Outside the user's role.
- Too expensive.
- Destructive.
- Inconsistent with business rules.

Middleware allows the application to inspect the tool call before executing it.

### 10.2 Authorization architecture

```text
               Model Tool Call
                      |
                      v
               Tool Middleware
                      |
                      v
              Identify Tool Name
                      |
                      v
              Validate Arguments
                      |
                      v
             Check User Permission
                      |
              +-------+-------+
              |               |
              v               v
            Allow            Deny
              |               |
              v               v
        Execute Tool       Reject Call
```

### 10.3 Example authorization middleware

```python
from langchain.agents.middleware import (
    wrap_tool_call,
)


@wrap_tool_call
def enforce_tool_policy(
    request,
    handler
):
    tool_name = request.tool_call["name"]

    runtime = request.runtime

    permissions = (
        runtime.context.permissions
    )

    protected_tools = {
        "delete_customer",
        "update_billing",
    }

    if (
        tool_name in protected_tools
        and "admin:write" not in permissions
    ):
        raise PermissionError(
            "User is not authorized for this operation."
        )

    return handler(request)
```

The example assumes that the runtime context contains trusted permissions.

### 10.4 Important security rule

Tool visibility is not authorization.

Even if a tool is hidden from the model, the underlying service must still verify the user's permissions.

Enforce authorization at multiple levels:

1. Application authentication.
2. Middleware interception.
3. Tool-level validation.
4. Service-level authorization.
5. Database or resource-level access control.

### 10.5 Tool argument validation

Use schemas and deterministic validation.

For example:

```python
from pydantic import BaseModel, Field


class CustomerLookupInput(BaseModel):
    customer_id: str = Field(
        min_length=3,
        max_length=50
    )
```

The tool should validate the identifier and verify that the current user can access the requested customer.

---

## 11. Middleware for Logging and Monitoring

Middleware can record agent behavior without placing logging code inside every tool or model integration.

### 11.1 Important metrics

| Metric             | Purpose                               |
| ------------------ | ------------------------------------- |
| Model call count   | Measures model usage                  |
| Tool call count    | Measures agent activity               |
| Model latency      | Measures provider response time       |
| Tool latency       | Measures external service performance |
| Execution duration | Measures total request time           |
| Error count        | Measures reliability                  |
| Retry count        | Measures transient failures           |
| Token usage        | Measures consumption                  |
| Cost estimate      | Supports budget management            |

### 11.2 Tool execution timing

```python
import time

from langchain.agents.middleware import (
    wrap_tool_call,
)


@wrap_tool_call
def measure_tool_latency(
    request,
    handler
):
    start = time.perf_counter()

    try:
        return handler(request)

    finally:
        elapsed = (
            time.perf_counter() - start
        )

        tool_name = request.tool_call["name"]

        print({
            "tool": tool_name,
            "duration_seconds": elapsed,
        })
```

For production systems, use a metrics or tracing backend rather than relying on `print`.

### 11.3 Logging versus tracing

| Logging                        | Tracing                                         |
| ------------------------------ | ----------------------------------------------- |
| Records individual events      | Connects related execution operations           |
| Often text-oriented            | Structured spans and parent-child relationships |
| Useful for error investigation | Useful for end-to-end latency analysis          |
| May lack execution context     | Tracks execution relationships                  |

For comprehensive observability, combine structured logging, distributed tracing, and metrics.

---

## 12. Middleware for Input and Output Guardrails

Guardrails are policies that inspect or constrain data entering and leaving the model or tools.

### 12.1 Input guardrails

Examples:

- Validate input size.
- Detect prohibited content.
- Identify PII.
- Enforce allowed request categories.
- Reject malformed requests.
- Check application-specific policies.

### 12.2 Output guardrails

Examples:

- Validate structured output.
- Detect sensitive information.
- Enforce response format.
- Reject unsupported claims.
- Remove prohibited content.
- Check required fields.

### 12.3 Guardrail pipeline

```text
User Input
    |
    v
Input Validation
    |
    v
PII Detection
    |
    v
Prompt Construction
    |
    v
LLM Execution
    |
    v
Output Validation
    |
    v
Policy Enforcement
    |
    v
Final Response
```

### 12.4 Guardrail implementation principles

- Use deterministic validators for deterministic requirements.
- Avoid relying exclusively on another LLM to validate an LLM.
- Do not expose sensitive values in error messages.
- Record policy violations.
- Define whether a violation blocks, redacts, or escalates.
- Test false positives and false negatives.

For a full security discussion, see:

`26-langchain-security-and-guardrails.md`

---

## 13. Prebuilt Middleware in LangChain

LangChain provides built-in middleware for common production use cases.

These components reduce the amount of custom code required.

### 13.1 Middleware categories

| Middleware                             | Main purpose                                   |
| -------------------------------------- | ---------------------------------------------- |
| `SummarizationMiddleware`            | Manage long conversation history               |
| `HumanInTheLoopMiddleware`           | Pause for human review                         |
| `ModelCallLimitMiddleware`           | Limit model invocations                        |
| `ToolCallLimitMiddleware`            | Limit tool invocations                         |
| `ModelFallbackMiddleware`            | Switch to fallback models                      |
| `PIIMiddleware`                      | Detect and handle PII                          |
| `ToolRetryMiddleware`                | Retry failed tool calls                        |
| `ModelRetryMiddleware`               | Retry failed model calls                       |
| `ToolErrorMiddleware`                | Handle tool execution errors                   |
| `ToolEmulator` / `LLMToolEmulator` | Emulate tool execution for testing             |
| `TodoListMiddleware`                 | Provide task planning and tracking             |
| `LLMToolSelectorMiddleware`          | Select relevant tools                          |
| `ContextEditingMiddleware`           | Manage conversation context                    |
| `ShellToolMiddleware`                | Provide shell execution capabilities           |
| `FilesystemFileSearchMiddleware`     | Search filesystem files                        |
| `ProviderToolSearchMiddleware`       | Discover provider-hosted tools where supported |

Availability and exact behavior can change between LangChain releases. Check the installed package's reference documentation before using a particular component.

### 13.2 Registering built-in middleware

```python
from langchain.agents import create_agent

from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    SummarizationMiddleware,
)


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    middleware=[
        ModelCallLimitMiddleware(
            run_limit=10
        ),
        ToolCallLimitMiddleware(
            tool_name="search",
            run_limit=5
        ),
        SummarizationMiddleware(
            model="YOUR_SUPPORTED_MODEL"
        ),
    ],
)
```

The example illustrates composition. Confirm the supported constructor arguments for your installed LangChain version, especially when using limits or summarization configuration.

---

## 14. Summarization Middleware

Long conversations can exceed model context limits.

Summarization middleware manages conversation history by summarizing older content when configured thresholds are reached.

### 14.1 Why summarization is necessary

Without context management:

```text
Conversation
   |
   +-- Message 1
   +-- Message 2
   +-- Message 3
   +-- ...
   +-- Message 500
```

The context becomes increasingly expensive and may exceed the model's input limit.

With summarization:

```text
Older Messages
      |
      v
Summarization
      |
      v
Compact Context
      |
      +-- Recent Messages
      |
      v
Model Input
```

### 14.2 Configuration concept

```python
from langchain.agents.middleware import (
    SummarizationMiddleware,
)

summarization = SummarizationMiddleware(
    model="YOUR_SUPPORTED_MODEL"
)
```

A production configuration should define:

- Trigger threshold.
- Retained recent messages.
- Summary model.
- Summary quality requirements.
- Sensitive-data handling.
- Recovery behavior if summarization fails.

Do not summarize away information required for authorization, safety, or accurate task execution.

---

## 15. Human-in-the-Loop Middleware

Human-in-the-loop middleware pauses execution so a person can approve, edit, reject, or respond to selected tool calls.

### 15.1 Why human approval is required

Examples:

- Sending an email.
- Deleting records.
- Publishing content.
- Making a payment.
- Modifying production data.
- Changing account permissions.

### 15.2 Using `HumanInTheLoopMiddleware`

```python
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
)

approval_middleware = (
    HumanInTheLoopMiddleware(
        interrupt_on={
            "send_email": True,
            "delete_record": True,
            "search_documents": False,
        }
    )
)
```

Register it:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=tools,
    middleware=[
        approval_middleware
    ],
)
```

A checkpointer and an appropriate resume workflow are required to support persistent interruption and continuation.

### 15.3 Allowed decisions

Depending on configuration, the human reviewer can:

- Approve the operation.
- Edit its arguments.
- Reject the operation.
- Respond with additional guidance.

### 15.4 Approval design

An approval should be bound to the exact operation.

For example:

```text
Action:
Send email

Recipient:
customer@example.com

Subject:
Account update

Message:
Approved message content

Decision:
Awaiting approval
```

If the recipient, content, or other material parameters change, request approval again.

### 15.5 Per-turn versus per-call approval

Human-in-the-loop middleware supports different interruption modes.

- Per-turn review can group relevant tool calls from a model turn.
- Per-call review can interrupt separately for each tool call.

Choose the behavior based on risk and the required review experience.

For multiple simultaneous tool calls, validate each review decision carefully before resuming execution. Do not assume that a batch of approval decisions behaves like an atomic transaction.

---

## 16. Retry and Error Handling Middleware

External services can fail because of timeouts, network errors, rate limits, and temporary unavailability.

Middleware provides reusable recovery mechanisms.

### 16.1 Tool retry middleware

```python
from langchain.agents.middleware import (
    ToolRetryMiddleware,
)

retry_middleware = ToolRetryMiddleware(
    max_retries=3,
    initial_delay=1.0,
    backoff_factor=2.0,
)
```

This configures bounded retries with exponential backoff.

### 16.2 Exponential backoff

A common delay strategy is:

\[
d_n = \min(d_{\max}, d_0 \times b^n)
\]

Where:

- \(d_n\) = delay for retry \(n\).
- \(d_0\) = initial delay.
- \(b\) = backoff factor.
- \(d_{\max}\) = maximum delay.

Jitter can be added to reduce synchronized retry bursts.

### 16.3 Model retry middleware

```python
from langchain.agents.middleware import (
    ModelRetryMiddleware,
)

model_retry = ModelRetryMiddleware(
    max_retries=3
)
```

Check the installed version for additional supported configuration options.

### 16.4 Tool error middleware

Tool error middleware can convert selected exceptions into controlled error messages that the model can observe.

```python
from langchain.agents.middleware import (
    ToolErrorMiddleware,
)


def handle_tool_error(
    exception,
    request
):
    if isinstance(exception, ValueError):
        return (
            "The tool received invalid input. "
            "Review the arguments and try again."
        )

    return None


tool_error = ToolErrorMiddleware(
    on_error=handle_tool_error
)
```

Returning `None` allows the exception to propagate rather than converting it into a model-visible error message.

### 16.5 Retry versus error handling

| Retry middleware                             | Error middleware                                   |
| -------------------------------------------- | -------------------------------------------------- |
| Repeats an operation after eligible failures | Converts selected failures into controlled results |
| Handles transient problems                   | Handles error communication                        |
| Can use backoff                              | Can sanitize error details                         |
| May eventually stop execution                | May allow the agent to continue                    |

### 16.6 Middleware ordering

Middleware order matters when components wrap the same operation.

For example:

```text
Tool Error Middleware
          |
          v
Tool Retry Middleware
          |
          v
Actual Tool
```

The outer error middleware can handle an exception after the inner retry middleware exhausts its attempts, provided the retry middleware is configured to re-raise on failure.

Always inspect the documented composition order and failure behavior of the installed version.

---

## 17. Model Fallback Middleware

Model fallback middleware provides an alternative model when the primary model fails.

### 17.1 Architecture

```text
             Agent Request
                   |
                   v
              Primary Model
                   |
             +-----+-----+
             |           |
             v           v
          Success      Failure
             |           |
             v           v
          Response   Fallback Model
                         |
                    +----+----+
                    |         |
                    v         v
                 Success   Failure
                    |         |
                    v         v
                 Response  Error
```

### 17.2 Configuration

```python
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
)

fallback_middleware = (
    ModelFallbackMiddleware(
        fallback_model
    )
)
```

The fallback model must be compatible with the expected agent behavior.

Validate:

- Tool-calling support.
- Structured output support.
- Message compatibility.
- Context-window requirements.
- Provider-specific features.
- Privacy and data-handling requirements.

Fallback should not silently bypass security or output validation.

---

## 18. PII Middleware

Personally Identifiable Information (PII) middleware can detect and handle sensitive information.

Examples of PII:

- Email addresses.
- Phone numbers.
- Government identifiers.
- Financial identifiers.
- Personal addresses.

### 18.1 PII handling strategies

| Strategy        | Behavior                         |
| --------------- | -------------------------------- |
| Redact          | Replace detected values          |
| Mask            | Hide part of the value           |
| Block           | Reject the message               |
| Detect          | Record a match                   |
| Custom handling | Apply application-specific logic |

### 18.2 Example configuration

```python
from langchain.agents.middleware import (
    PIIMiddleware,
)

pii_middleware = PIIMiddleware(
    "email",
    strategy="redact"
)
```

Exact supported PII types and strategy options should be verified against the installed version.

### 18.3 PII design considerations

- Identify which data categories must be protected.
- Decide whether redaction happens before model invocation.
- Avoid logging raw sensitive values.
- Define retention policies.
- Test detection accuracy.
- Consider false positives.
- Protect data returned by tools as well as user input.

PII middleware does not replace a complete privacy and data-governance program.

---

## 19. Tool Selection Middleware

When an agent has many tools, sending every tool definition to the model can increase context usage and make tool selection harder.

Tool selection middleware can identify relevant tools and reduce the available set.

### 19.1 Tool selection architecture

```text
              User Request
                    |
                    v
             Tool Selection
                    |
                    v
             Relevant Tools
                    |
                    v
              Main Model
                    |
                    v
             Tool Execution
```

### 19.2 LLM tool selector

LangChain provides `LLMToolSelectorMiddleware` for selecting relevant tools using an LLM-based selection process.

Conceptual registration:

```python
from langchain.agents.middleware import (
    LLMToolSelectorMiddleware,
)

selector = LLMToolSelectorMiddleware(
    model="YOUR_SUPPORTED_MODEL"
)
```

Check the installed version for the required tool-selection configuration and constructor arguments.

### 19.3 Tool selection benefits

- Reduced tool-schema context.
- Better focus on relevant tools.
- Easier management of large tool catalogs.
- Potential reduction in unnecessary tool calls.

### 19.4 Important security limitation

Tool selection is an optimization mechanism, not an authorization mechanism.

The application must still enforce permission checks when a tool executes.

---

## 20. Context Editing Middleware

Context editing middleware manages conversation context and tool-use history.

It is useful when an agent has:

- Long conversations.
- Large tool outputs.
- Repeated observations.
- Large document retrieval results.
- Context-window constraints.

### 20.1 Context editing strategies

- Remove unnecessary tool messages.
- Trim older content.
- Clear selected tool outputs.
- Preserve important recent messages.
- Retain task-critical information.

### 20.2 Context management architecture

```text
              Full Conversation
                     |
                     v
              Context Editor
                     |
           +---------+---------+
           |                   |
           v                   v
      Keep Relevant       Remove Excess
           |                   |
           +---------+---------+
                     |
                     v
               Model Context
```

Do not remove tool outputs or messages that are necessary to interpret later tool calls or maintain the correctness of the workflow.

---

## 21. Middleware Composition and Execution Order

Production agents usually combine multiple middleware components.

Example:

```python
middleware = [
    logging_middleware,
    authorization_middleware,
    pii_middleware,
    retry_middleware,
    human_approval_middleware,
]
```

The exact behavior depends on the middleware hooks involved and their composition rules.

### 21.1 Composition principles

1. Register security checks at the correct execution boundary.
2. Ensure authorization runs before sensitive tool execution.
3. Place retry and error handling according to their intended exception flow.
4. Avoid side effects before an interrupt that may resume the same operation.
5. Avoid multiple middleware components modifying the same state field without a clear reducer policy.
6. Test the actual execution order.
7. Document dependencies between middleware components.

### 21.2 Wrap-style composition

For wrap-style middleware, the first middleware in the list is generally the outermost wrapper.

Conceptually:

```text
Middleware A
    |
    v
Middleware B
    |
    v
Middleware C
    |
    v
Actual Handler
```

The request passes inward, and the response returns outward.

### 21.3 Example production composition

```python
from langchain.agents import create_agent

from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
    HumanInTheLoopMiddleware,
)


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=tools,
    middleware=[
        ModelCallLimitMiddleware(
            run_limit=15
        ),

        ToolCallLimitMiddleware(
            run_limit=20
        ),

        ToolRetryMiddleware(
            max_retries=2
        ),

        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email": True,
                "delete_record": True,
            }
        ),
    ],
)
```

This is an architectural example. Configure the middleware order, persistence, and failure policies for the specific application.

---

## 22. Middleware State and Control Flow

Middleware can do more than inspect requests. Supported hooks can update state or influence graph execution.

### 22.1 State updates

Node-style hooks return a dictionary.

```python
return {
    "validation_status": "passed"
}
```

### 22.2 Control-flow updates

Some hooks support configured jump destinations.

For example, `before_model` can be configured with `can_jump_to` to allow a supported transition.

```python
from langchain.agents.middleware import (
    before_model,
    AgentState,
)

from langchain.messages import AIMessage


@before_model(
    can_jump_to=["end"]
)
def enforce_message_limit(
    state: AgentState,
    runtime
):
    if len(state["messages"]) >= 50:
        return {
            "messages": [
                AIMessage(
                    content="Conversation limit reached."
                )
            ],
            "jump_to": "end",
        }

    return None
```

This example demonstrates a supported control-flow pattern. Use the actual destinations allowed by the hook and installed version.

### 22.3 `hook_config`

Custom middleware classes can use `hook_config` to configure supported hook behavior.

```python
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    hook_config,
)

from langchain.messages import AIMessage


class MessageLimitMiddleware(
    AgentMiddleware
):

    @hook_config(
        can_jump_to=["end"]
    )
    def before_model(
        self,
        state: AgentState,
        runtime
    ):
        if len(state["messages"]) >= 50:
            return {
                "messages": [
                    AIMessage(
                        content="Message limit reached."
                    )
                ],
                "jump_to": "end",
            }

        return None
```

Control-flow changes should be deliberate and tested. An incorrect jump destination can interrupt normal agent execution.

### 22.4 State updates from wrap-style hooks

Wrap-style hooks may need to return specialized response or command objects when updating graph state.

Do not assume that every wrap-style hook can return a plain dictionary as a state update.

For advanced cases, consult the installed version's `ModelResponse`, `ExtendedModelResponse`, and `Command` interfaces.

---

## 23. Async Middleware

Applications using asynchronous agent execution must consider asynchronous middleware implementations.

### 23.1 Why async middleware matters

An agent may call:

```python
await agent.ainvoke(...)
```

or:

```python
async for event in agent.astream(...):
    ...
```

If middleware performs asynchronous operations, it should use the corresponding async hook.

### 23.2 Async hook names

| Synchronous hook    | Asynchronous hook    |
| ------------------- | -------------------- |
| `before_agent`    | `abefore_agent`    |
| `before_model`    | `abefore_model`    |
| `after_model`     | `aafter_model`     |
| `after_agent`     | `aafter_agent`     |
| `wrap_model_call` | `awrap_model_call` |
| `wrap_tool_call`  | `awrap_tool_call`  |

### 23.3 Async middleware example

```python
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
)

from langgraph.runtime import Runtime


class AsyncAuditMiddleware(
    AgentMiddleware
):

    async def abefore_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        await save_audit_event(
            event="agent_started"
        )

        return None

    async def aafter_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ):
        await save_audit_event(
            event="agent_completed"
        )

        return None
```

`save_audit_event` represents an application-defined asynchronous function.

### 23.4 Important async rules

- Do not block the event loop with long synchronous operations.
- Use asynchronous clients where available.
- Apply timeouts.
- Propagate cancellation.
- Avoid unbounded concurrent tasks.
- Ensure async wrapper methods are implemented when required.
- Test both synchronous and asynchronous execution paths if the application supports both.

Defining only a synchronous wrap hook and then invoking the agent asynchronously may produce an unsupported-operation error.

---

## 24. Custom Middleware Design Patterns

### 24.1 Authentication middleware

Purpose:

- Validate request identity.
- Load trusted user context.
- Reject unauthenticated execution.

Authentication should normally be established by the application before agent invocation. Middleware can inspect trusted context and enforce agent-level policies.

### 24.2 Authorization middleware

Purpose:

- Check permissions.
- Restrict tools.
- Enforce tenant boundaries.
- Reject unauthorized operations.

### 24.3 Observability middleware

Purpose:

- Record model execution.
- Record tool calls.
- Track latency.
- Track errors.
- Attach request identifiers.

### 24.4 Cost-control middleware

Purpose:

- Limit model calls.
- Enforce request budgets.
- Track usage.
- Stop excessive execution.

### 24.5 Context-management middleware

Purpose:

- Summarize older messages.
- Remove unnecessary tool outputs.
- Preserve important context.
- Control context-window usage.

### 24.6 Reliability middleware

Purpose:

- Retry transient failures.
- Use fallback models.
- Handle tool errors.
- Protect external dependencies.

### 24.7 Human-approval middleware

Purpose:

- Pause sensitive tool calls.
- Collect approval.
- Allow argument editing.
- Resume or reject execution.

---

## 25. Production Middleware Architecture

A production agent should use a deliberate middleware stack.

```text
                   Application
                        |
                        v
                 Authentication
                        |
                        v
                  Agent Creation
                        |
                        v
               Middleware Pipeline
                        |
       +----------------+----------------+
       |                |                |
       v                v                v
   Security          Reliability       Context
   Middleware        Middleware       Middleware
       |                |                |
       +----------------+----------------+
                        |
                        v
                   Agent Runtime
                        |
             +----------+----------+
             |                     |
             v                     v
         Model Calls           Tool Calls
             |                     |
             v                     v
       Model Middleware      Tool Middleware
             |                     |
             v                     v
         LLM Provider        External Services
             |                     |
             +----------+----------+
                        |
                        v
                 Observability
                        |
                        v
                   Final Output
```

### 25.1 Recommended middleware responsibilities

| Layer           | Responsibilities                            |
| --------------- | ------------------------------------------- |
| Authentication  | Establish trusted identity                  |
| Security        | Validate access and enforce policies        |
| Context         | Manage messages and runtime context         |
| Model           | Route, retry, and monitor model calls       |
| Tool            | Authorize, validate, and monitor tool calls |
| Reliability     | Handle transient failures                   |
| Human oversight | Require approvals                           |
| Observability   | Record execution and metrics                |
| Finalization    | Validate and persist results                |

### 25.2 Middleware configuration management

Keep middleware configuration separate from business logic.

Example:

```python
MIDDLEWARE_CONFIG = {
    "max_model_calls": 15,
    "max_tool_calls": 25,
    "max_tool_retries": 3,
    "require_email_approval": True,
    "require_delete_approval": True,
    "enable_pii_detection": True,
}
```

Configuration should be validated at application startup.

Avoid allowing untrusted users to modify security-critical middleware settings.

---

## 26. Testing Custom Middleware

Middleware must be tested independently and as part of the complete agent.

### 26.1 Unit tests

Test:

- Hook execution.
- Input validation.
- State updates.
- Authorization rules.
- Error handling.
- Retry conditions.
- Request modification.
- Response transformation.

### 26.2 Integration tests

Verify:

- Middleware registration.
- Hook execution order.
- Model invocation behavior.
- Tool interception.
- State persistence.
- Interrupt behavior.
- Async compatibility.

### 26.3 Security tests

Test:

- Unauthorized tool execution.
- Cross-tenant access.
- Forged runtime context.
- Invalid tool arguments.
- Prompt injection attempts.
- Sensitive information in logs.
- Approval bypass attempts.

### 26.4 Failure tests

Simulate:

- Model timeouts.
- Tool failures.
- Retry exhaustion.
- Database disconnection.
- Invalid structured output.
- Human rejection.
- Cancellation during execution.

### 26.5 Example unit test

```python
def test_tool_permission_policy():
    permissions = ["document:read"]

    assert (
        "document:read" in permissions
    )

    assert (
        "document:delete" not in permissions
    )
```

This tests a simple policy condition. In a real system, test the middleware and the service-level authorization implementation independently.

### 26.6 Middleware testing checklist

- [ ] Each hook executes at the expected stage.
- [ ] State updates preserve required fields.
- [ ] Middleware ordering is correct.
- [ ] Exceptions follow the intended policy.
- [ ] Retries are bounded.
- [ ] Side effects are not duplicated.
- [ ] Async behavior works.
- [ ] Sensitive values are not logged.
- [ ] Human approval cannot be bypassed.
- [ ] Performance overhead is measured.

---

## 27. Common Middleware Anti-Patterns

### 27.1 Putting all application logic in middleware

**Problem:** Middleware becomes difficult to understand and maintain.

**Better:** Keep business logic in dedicated services and use middleware for cross-cutting execution policies.

### 27.2 Treating tool filtering as authorization

**Problem:** A hidden tool may still be invoked through another execution path.

**Better:** Enforce permissions at the tool and service boundaries.

### 27.3 Retrying every exception

**Problem:** Invalid requests and non-idempotent operations may be repeated.

**Better:** Classify exceptions and retry only eligible failures.

### 27.4 Excessive logging

**Problem:** Sensitive data may leak into logs, and observability costs may increase.

**Better:** Use structured, redacted, purpose-driven logging.

### 27.5 Middleware with hidden side effects

**Problem:** A middleware may be executed again after interruption or retry.

**Better:** Make middleware operations idempotent or isolate side effects behind controlled application services.

### 27.6 Overlapping responsibilities

**Problem:** Multiple middleware components may modify the same field or apply conflicting policies.

**Better:** Define clear ownership and composition rules.

### 27.7 Blocking async execution

**Problem:** Synchronous operations can block the event loop.

**Better:** Use async hooks and asynchronous I/O.

### 27.8 Treating middleware as a replacement for application architecture

**Problem:** Middleware becomes responsible for database transactions, business rules, and domain workflows.

**Better:** Keep domain services independent and use middleware to integrate execution policies.

---

## 28. Advanced Practical Project: Enterprise Agent Middleware Stack

Build a reusable middleware package for an enterprise AI assistant.

### 28.1 Project requirements

The agent should support:

1. Authentication-aware runtime context.
2. Role-based tool authorization.
3. Dynamic prompts.
4. PII detection.
5. Model-call limits.
6. Tool-call limits.
7. Tool retries.
8. Model fallback.
9. Human approval for sensitive operations.
10. Conversation summarization.
11. Structured logging.
12. Execution metrics.

### 28.2 Suggested project structure

```text
enterprise-agent/
│
├── app/
│   ├── main.py
│   │
│   ├── agents/
│   │   ├── assistant.py
│   │   └── tools.py
│   │
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── authentication.py
│   │   ├── authorization.py
│   │   ├── dynamic_prompt.py
│   │   ├── logging.py
│   │   ├── pii.py
│   │   ├── retry.py
│   │   ├── cost_control.py
│   │   └── approval.py
│   │
│   ├── services/
│   │   ├── user_service.py
│   │   ├── audit_service.py
│   │   └── permission_service.py
│   │
│   ├── schemas/
│   │   ├── context.py
│   │   └── state.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   └── tests/
│       ├── test_authorization.py
│       ├── test_dynamic_prompt.py
│       ├── test_pii.py
│       ├── test_retry.py
│       ├── test_approval.py
│       └── test_agent.py
│
├── .env.example
├── requirements.txt
└── README.md
```

### 28.3 Implementation milestones

| Phase | Deliverable                        |
| ----- | ---------------------------------- |
| 1     | Create base agent                  |
| 2     | Implement runtime context          |
| 3     | Implement logging middleware       |
| 4     | Implement authorization middleware |
| 5     | Implement dynamic prompts          |
| 6     | Add PII handling                   |
| 7     | Add model and tool limits          |
| 8     | Add retry and fallback             |
| 9     | Add human approval                 |
| 10    | Add context management             |
| 11    | Add tracing and metrics            |
| 12    | Write middleware tests             |
| 13    | Perform security testing           |
| 14    | Deploy and monitor                 |

### 28.4 Acceptance criteria

- Unauthorized users cannot execute protected tools.
- Sensitive operations require approval.
- Tool retries are bounded.
- Model calls respect configured limits.
- PII handling follows the configured policy.
- Dynamic prompts use trusted runtime context.
- Logs do not expose secrets.
- Async execution works correctly.
- Middleware failures are handled predictably.
- The complete agent can be evaluated and monitored.

---

## 29. Middleware Interview Questions and Answers

### Q1. What is middleware in LangChain?

Middleware is an extensibility mechanism that intercepts and customizes agent execution at lifecycle stages such as before model calls, after model responses, and around tool execution.

### Q2. Why use middleware instead of modifying an agent directly?

Middleware allows reusable cross-cutting policies without duplicating logic across agents. It also separates execution concerns from task-specific agent behavior.

### Q3. What are node-style hooks?

Node-style hooks execute at specific lifecycle points, such as `before_agent`, `before_model`, `after_model`, and `after_agent`.

### Q4. What are wrap-style hooks?

Wrap-style hooks intercept operations through a handler callback. They are useful for retries, request transformation, response inspection, and short-circuiting.

### Q5. What is the difference between `before_model` and `wrap_model_call`?

`before_model` executes before a model invocation as a lifecycle hook. `wrap_model_call` surrounds the model invocation and can control how the underlying handler executes.

### Q6. What is the difference between `after_model` and `after_agent`?

`after_model` runs after individual model responses. `after_agent` runs after the agent invocation completes.

### Q7. What is `AgentMiddleware`?

It is the base class for creating custom middleware with one or more lifecycle hooks.

### Q8. When should you use a decorator instead of a class?

Use a decorator for small, focused middleware logic. Use a class when configuration, multiple hooks, shared behavior, or complex policies are required.

### Q9. What is dynamic prompt middleware?

It generates system instructions according to runtime context, user role, task type, or other application-controlled information.

### Q10. What is `wrap_tool_call` used for?

It intercepts tool execution and can implement authorization checks, logging, retries, validation, and response handling.

### Q11. Can middleware stop a tool call?

Yes. Wrap-style middleware can short-circuit execution rather than calling the handler. It can also enforce policies that reject operations.

### Q12. Is hiding a tool enough to secure an agent?

No. Tool visibility is not an authorization boundary. Permissions must be enforced by the application and the underlying service.

### Q13. What is the purpose of `hook_config`?

It configures supported hook behavior, including permitted control-flow destinations for hooks that support jumps.

### Q14. What is `HumanInTheLoopMiddleware`?

It pauses selected tool calls so a human can approve, edit, reject, or respond before execution continues.

### Q15. What is the difference between tool retry and tool error middleware?

Tool retry repeats eligible failed operations. Tool error middleware converts selected exceptions into controlled tool error messages or allows them to propagate.

### Q16. Why does middleware order matter?

Middleware composition affects which component receives a request first, which component handles an exception, and whether operations are repeated or intercepted.

### Q17. What is dynamic model selection?

It selects a model according to task requirements, runtime context, capability, cost, or latency.

### Q18. What is PII middleware?

It detects and handles personally identifiable information according to configured strategies such as redaction or blocking.

### Q19. What is the difference between middleware and callbacks?

Callbacks commonly observe execution events. Middleware can additionally intercept and control the execution process.

### Q20. How should async middleware be implemented?

Use the appropriate asynchronous hooks and avoid blocking I/O. Test asynchronous model and tool execution separately.

### Q21. Can middleware modify agent state?

Yes. Node-style hooks can return state updates. Wrap-style hooks use their supported response or command mechanisms when state updates are required.

### Q22. What is summarization middleware?

It manages conversation history by summarizing older messages when configured context thresholds are reached.

### Q23. How do you test custom middleware?

Use unit tests for hook logic, integration tests for execution order and state behavior, and security and failure tests for production scenarios.

### Q24. Does middleware replace LangGraph?

No. LangChain middleware customizes agent execution. LangGraph provides lower-level graph orchestration, stateful execution, persistence, and control-flow capabilities.

### Q25. What makes production middleware reliable?

Clear responsibilities, bounded execution, deterministic authorization, safe error handling, correct async behavior, observability, testing, and explicit composition rules.

---

## 30. Practical Exercises

### Beginner

1. Create a `before_agent` hook that validates incoming messages.
2. Create an `after_agent` hook that records completion.
3. Implement a `before_model` hook that counts messages.
4. Implement a `wrap_model_call` hook that records model latency.
5. Implement a `wrap_tool_call` hook that logs tool names.

### Intermediate

6. Build a configurable middleware class.
7. Create a custom state schema.
8. Implement dynamic prompts based on trusted runtime context.
9. Add tool authorization middleware.
10. Add input validation and PII handling.
11. Configure model-call and tool-call limits.
12. Add a retry policy for transient tool errors.
13. Implement a model fallback strategy.

### Advanced

14. Build a human approval workflow for destructive operations.
15. Create a middleware stack for a multi-tenant assistant.
16. Implement asynchronous audit logging.
17. Add structured metrics and distributed tracing.
18. Test middleware composition order.
19. Implement safe error sanitization.
20. Build a reusable middleware package for multiple agents.

### Expert-level challenges

21. Design a middleware stack with separate policies for different agent roles.
22. Implement dynamic model routing based on task complexity and cost budgets.
23. Build an approval system that binds human decisions to exact tool arguments.
24. Design middleware that safely handles interruptions and retries without duplicating side effects.
25. Create a complete middleware evaluation suite that measures reliability, security, latency, and cost.

---

## 31. Official Documentation and References

Use the official documentation and API reference for current signatures and version-specific behavior.

1. [LangChain Middleware Overview](https://docs.langchain.com/oss/python/langchain/middleware)
2. [Custom Middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
3. [Prebuilt Middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
4. [LangChain Agent Documentation](https://docs.langchain.com/oss/python/langchain/agents)
5. [LangChain Middleware API Reference](https://reference.langchain.com/python/langchain/agents/middleware)
6. [AgentMiddleware API](https://reference.langchain.com/python/langchain/agents/middleware/types/AgentMiddleware)
7. [HumanInTheLoopMiddleware API](https://reference.langchain.com/python/langchain/agents/middleware/human_in_the_loop/HumanInTheLoopMiddleware)
8. [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)

---

## 32. Final Revision Summary

LangChain middleware provides a structured way to customize and control agent execution.

The most important concepts are:

1. Middleware architecture and lifecycle.
2. Node-style hooks and wrap-style hooks.
3. `before_agent`, `before_model`, `after_model`, and `after_agent`.
4. `wrap_model_call` and `wrap_tool_call`.
5. Decorator-based middleware.
6. Custom `AgentMiddleware` classes.
7. Custom state schemas and state updates.
8. Dynamic prompt generation.
9. Dynamic model selection.
10. Tool interception and authorization.
11. Logging, tracing, and metrics.
12. Input and output guardrails.
13. Prebuilt middleware.
14. Summarization and context editing.
15. Human-in-the-loop approval.
16. Retry, fallback, and error handling.
17. PII detection and handling.
18. Tool selection middleware.
19. Middleware composition and ordering.
20. Async middleware.
21. Testing and production architecture.

**Expert principle:** Middleware should make agent behavior more consistent, secure, observable, and maintainable. Keep business rules in deterministic application services, enforce permissions at execution boundaries, and use middleware to apply reusable policies across the agent lifecycle.
