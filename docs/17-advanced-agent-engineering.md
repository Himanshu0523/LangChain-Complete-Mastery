
# 17. Advanced Agent Engineering

## 1. Introduction to Advanced Agent Engineering

An advanced AI agent is not simply an LLM connected to tools. It is a controlled execution system that can:

- Interpret complex objectives.
- Decompose tasks into smaller operations.
- Select and invoke tools dynamically.
- Maintain state across multiple execution steps.
- Adapt its plan based on intermediate results.
- Recover from failures.
- Coordinate multiple agents or specialized workers.
- Request human approval for sensitive operations.
- Operate within time, token, cost, and permission constraints.

Advanced agent engineering focuses on making these systems reliable, observable, secure, and maintainable.

### 1.1 Agent versus deterministic workflow

| Characteristic  | Deterministic workflow      | Agent                                   |
| --------------- | --------------------------- | --------------------------------------- |
| Execution path  | Predefined                  | Dynamically selected                    |
| Decision-making | Rules and conditions        | Model-driven decisions                  |
| Tool execution  | Explicitly programmed       | Selected by the model                   |
| Predictability  | Generally high              | Lower                                   |
| Flexibility     | Limited to programmed paths | Adapts to context                       |
| Testing         | Usually straightforward     | Requires trajectory and outcome testing |
| Best use        | Critical business processes | Ambiguous, dynamic tasks                |

A production application often combines both approaches.

**Important principle:** Use an agent for decisions that benefit from model reasoning. Use deterministic code for operations that require predictable behavior, authorization, validation, and consistency.

---

## 2. Advanced Agent Execution Lifecycle

A production agent typically follows an execution lifecycle.

```text
User Request
     |
     v
Input Validation
     |
     v
Context Construction
     |
     v
Task Understanding
     |
     v
Planning / Decision
     |
     v
Tool Selection
     |
     v
Tool Execution
     |
     v
Result Observation
     |
     +-----------------------+
     |                       |
     v                       |
Evaluate Progress            |
     |                       |
     +---- Continue --------+
     |
     +---- Replan
     |
     +---- Request Approval
     |
     +---- Complete
     |
     v
Validate Final Result
     |
     v
Return Response
```

### 2.1 Lifecycle stages

| Stage                | Responsibility                               |
| -------------------- | -------------------------------------------- |
| Input validation     | Validate user input and request boundaries   |
| Context construction | Load user, session, and application context  |
| Task understanding   | Identify the actual objective                |
| Planning             | Determine possible execution steps           |
| Tool selection       | Choose appropriate tools                     |
| Execution            | Invoke tools and process results             |
| Observation          | Interpret tool outputs                       |
| Evaluation           | Determine whether the objective is satisfied |
| Recovery             | Retry, replan, or escalate                   |
| Finalization         | Validate and produce the final response      |

### 2.2 Why lifecycle separation matters

Separating the lifecycle into explicit stages improves:

- Debugging.
- Authorization.
- Testing.
- Cost tracking.
- Failure recovery.
- Execution traceability.
- Human approval.
- Performance optimization.

Do not place all business logic inside a single agent prompt.

---

## 3. Advanced Agent Architecture Patterns

Different tasks require different execution architectures.

### 3.1 ReAct architecture

ReAct stands for Reasoning and Acting.

The agent repeatedly decides what to do, executes an action, and observes its result.

```text
Question
   |
   v
Reason / Decide
   |
   v
Select Tool
   |
   v
Execute Tool
   |
   v
Observe Result
   |
   +------> Decide Again
   |
   v
Final Answer
```

Example:

A research agent must determine the latest version of a software library.

1. Understand the question.
2. Search official documentation.
3. Inspect the version information.
4. Verify the release details.
5. Summarize the result.

**Advantages**

- Flexible execution.
- Dynamic tool selection.
- Good for exploratory tasks.
- Can adapt to unexpected observations.

**Limitations**

- Execution paths are less predictable.
- May repeat unnecessary operations.
- Can consume excessive tokens.
- Requires explicit termination controls.

### 3.2 Plan-and-Execute architecture

The system creates a plan before executing the individual steps.

```text
User Objective
      |
      v
Planner
      |
      v
Execution Plan
      |
      v
Plan Validator
      |
      v
Executor
      |
      v
Result Evaluation
      |
      +----> Replan if required
      |
      v
Final Result
```

Example:

Objective: Analyze a competitor's product and prepare a comparison report.

Possible plan:

1. Identify the competitor's product.
2. Collect official product specifications.
3. Collect pricing information.
4. Identify major features.
5. Compare against the user's product.
6. Generate a report.
7. Validate the report against collected sources.

**Advantages**

- Makes complex tasks easier to manage.
- Supports progress tracking.
- Allows plan validation.
- Improves observability.

**Limitations**

- Initial plans can become outdated.
- Planning adds latency and token cost.
- Some tasks do not require explicit planning.

### 3.3 Reflection architecture

A reflection-enabled agent evaluates its previous output and decides whether it needs improvement.

```text
Task
 |
 v
Generator
 |
 v
Initial Output
 |
 v
Evaluator
 |
 +---- Accept
 |
 +---- Revise
        |
        v
     Generator
```

Example:

A coding agent generates a function, runs tests, evaluates failures, and modifies the implementation.

Reflection should use concrete evaluation criteria wherever possible.

Weak evaluation:

```text
Check whether the answer is good.
```

Stronger evaluation:

```text
Check whether:
1. All required functions exist.
2. The implementation passes the test suite.
3. Input validation is present.
4. No prohibited dependency is introduced.
5. The public API remains compatible.
```

**Important:** Self-critique is not proof of correctness. Use external validation such as tests, schemas, database constraints, or authoritative sources.

### 3.4 Routing architecture

A router determines which specialized execution path should handle a request.

```text
             User Request
                   |
                   v
                 Router
                   |
        +----------+----------+
        |          |          |
        v          v          v
    Research    Coding     Support
      Agent      Agent      Agent
        |          |          |
        +----------+----------+
                   |
                   v
             Result Validator
                   |
                   v
                Response
```

Routing is useful when different task categories require different models, tools, prompts, or security policies.

### 3.5 Architecture comparison

| Architecture     | Primary purpose                    | Suitable scenarios            |
| ---------------- | ---------------------------------- | ----------------------------- |
| ReAct            | Dynamic action and observation     | Research and exploration      |
| Plan-and-Execute | Structured multi-step execution    | Complex projects              |
| Reflection       | Output evaluation and revision     | Coding and content generation |
| Router           | Select specialized execution paths | Multi-domain assistants       |
| Supervisor       | Coordinate specialized agents      | Complex delegated tasks       |
| Hierarchical     | Organize multiple planning levels  | Large workflows               |

These patterns can be combined. For example, a supervisor can create a plan, delegate subtasks, and use ReAct agents as workers.

---

## 4. Dynamic Tool Selection

Dynamic tool selection allows an agent to choose tools according to the current task and available context.

### 4.1 Static versus dynamic tools

**Static tool availability**

Every tool is available during every agent invocation.

```text
Agent
 |
 +-- Search
 +-- Database
 +-- Calculator
 +-- Email
 +-- File System
```

**Dynamic tool availability**

The available tools are filtered according to the request, user permissions, workflow stage, or runtime context.

```text
User Request
     |
     v
Permission Resolver
     |
     v
Task Classifier
     |
     v
Tool Filter
     |
     v
Agent with Allowed Tools
```

Dynamic filtering reduces:

- Unnecessary tool choices.
- Prompt complexity.
- Accidental tool invocation.
- Unauthorized operations.
- Tool-selection errors.

### 4.2 Tool filtering strategies

| Strategy         | Description                            |
| ---------------- | -------------------------------------- |
| Role-based       | Tools depend on user role              |
| Task-based       | Tools depend on task category          |
| Context-based    | Tools depend on current workflow state |
| Permission-based | Tools depend on granted permissions    |
| Resource-based   | Tools depend on available resources    |
| Stage-based      | Tools depend on execution stage        |

### 4.3 Dynamic tool availability example

The following is conceptual Python illustrating how an application can select tools before invoking an agent.

```python
def get_allowed_tools(user, task_type, tool_registry):
    allowed = []

    for tool in tool_registry:
        if not tool.is_available:
            continue

        if tool.required_role not in user.roles:
            continue

        if task_type not in tool.supported_tasks:
            continue

        allowed.append(tool.langchain_tool)

    return allowed
```

The application must enforce authorization inside the tool implementation as well. Hiding a tool from the model is not an authorization boundary.

---

## 5. Advanced Agent State Design

Agent state represents information required during execution.

A well-designed state schema makes execution predictable and supports recovery.

### 5.1 State categories

| State category    | Description                   | Example            |
| ----------------- | ----------------------------- | ------------------ |
| Input state       | Original user request         | User's objective   |
| Execution state   | Current execution information | Current step       |
| Planning state    | Planned operations            | Task list          |
| Observation state | Results from tools            | Search results     |
| Control state     | Execution decisions           | Continue or stop   |
| User state        | Relevant user context         | Preferences        |
| Approval state    | Human decisions               | Approved operation |
| Error state       | Failure information           | Tool exception     |

### 5.2 Typed state

Typed state makes the structure of agent data explicit.

Example using Python:

```python
from typing import TypedDict, Literal


class Task(TypedDict):
    task_id: str
    description: str
    status: Literal[
        "pending",
        "running",
        "completed",
        "failed"
    ]


class AgentState(TypedDict):
    objective: str
    tasks: list[Task]
    current_task: str | None
    observations: list[str]
    status: Literal[
        "planning",
        "executing",
        "waiting",
        "completed",
        "failed"
    ]
```

Advantages:

- Clear data contracts.
- Better maintainability.
- Easier validation.
- Improved debugging.
- More reliable state transitions.

### 5.3 State update versus state replacement

A state update modifies selected fields.

```python
update = {
    "status": "executing",
    "current_task": "collect_product_specs"
}
```

State replacement can accidentally discard information.

Avoid replacing the complete state unless the operation intentionally constructs a new state.

### 5.4 Reducers and concurrent state updates

In graph-based execution systems, multiple nodes may update the same state field.

A reducer defines how those updates are combined.

For example:

```python
from typing import Annotated
from typing_extensions import TypedDict


def merge_observations(
    current: list[str],
    incoming: list[str]
) -> list[str]:
    return current + incoming


class ResearchState(TypedDict):
    observations: Annotated[
        list[str],
        merge_observations
    ]
```

Without an appropriate reducer, parallel updates may overwrite one another or violate state assumptions.

**Design rule:** Use reducers that match the semantics of the data. Appending results, selecting the latest value, and merging unique identifiers are different operations.

---

## 6. Runtime Context, Configuration, and Stores

Advanced agents frequently need information that should not be embedded directly in conversation messages.

Examples include:

- Authenticated user identity.
- Tenant identifier.
- Permission scope.
- Request identifier.
- Application configuration.
- External resource handles.
- Persistent user preferences.

### 6.1 Context categories

| Context            | Lifetime                  | Example           |
| ------------------ | ------------------------- | ----------------- |
| Request context    | One request               | Request ID        |
| Runtime context    | One execution             | User permissions  |
| Conversation state | One conversation/thread   | Current messages  |
| Persistent store   | Across conversations      | Saved preferences |
| Configuration      | Application or invocation | Model settings    |

### 6.2 Context versus state

Context is usually supplied by the application and describes the execution environment.

State is updated as the agent progresses.

For example:

```text
Runtime Context
    user_id
    tenant_id
    permissions
    request_id
        |
        v
Agent Execution
        |
        v
Agent State
    current_plan
    observations
    completed_tasks
```

Never trust the model to provide its own authorization context.

### 6.3 Runtime context example

The following illustrates the general concept of passing trusted application context to an agent. Exact runtime-context configuration depends on the installed LangChain and LangGraph versions.

```python
from dataclasses import dataclass


@dataclass
class RequestContext:
    user_id: str
    tenant_id: str
    permissions: list[str]


def authorize_action(
    context: RequestContext,
    required_permission: str
) -> bool:
    return required_permission in context.permissions
```

The application should create this context from authenticated server-side identity, not from arbitrary user-supplied JSON.

### 6.4 Persistent stores

Persistent stores are useful for information that must survive across individual conversations.

Examples:

- User preferences.
- Saved research.
- Approved configuration.
- Long-term application data.

Do not treat persistent memory as an unrestricted source of truth. Validate retrieved information, apply access controls, and track data provenance.

---

## 7. Planning and Task Decomposition

Complex objectives should be decomposed into smaller, verifiable tasks.

### 7.1 Task decomposition

Consider:

```text
Build a technical research report on vector databases.
```

A possible decomposition:

```text
Objective
   |
   +-- Identify candidate databases
   |
   +-- Collect official documentation
   |
   +-- Compare indexing strategies
   |
   +-- Compare filtering capabilities
   |
   +-- Analyze operational requirements
   |
   +-- Evaluate deployment options
   |
   +-- Generate comparison report
   |
   +-- Validate citations and conclusions
```

Each task should have:

- A unique identifier.
- A clear description.
- Input requirements.
- Expected output.
- Dependencies.
- Completion criteria.
- Failure handling.

### 7.2 Dependency-aware planning

Some tasks can execute independently, while others require previous results.

Example:

```text
A: Identify databases
       |
       +----------+
       |          |
       v          v
B: Compare     C: Compare
Indexing       Filtering
       |          |
       +----------+
             |
             v
       D: Final Report
```

Tasks B and C can execute concurrently after A completes.

### 7.3 Plan validation

A plan validator should check:

1. Does every task contribute to the objective?
2. Are dependencies valid?
3. Are required inputs available?
4. Are any operations prohibited?
5. Are external side effects identified?
6. Is the plan within the execution budget?
7. Are completion criteria measurable?

### 7.4 Replanning

Replanning is necessary when:

- A required tool fails.
- A source is unavailable.
- An assumption becomes invalid.
- New information changes the objective.
- A dependency cannot be satisfied.
- The current approach exceeds its budget.

Avoid restarting the entire workflow unnecessarily. Preserve completed work and revise only affected tasks.

---

## 8. Agent Loops and Termination Controls

An agent can continue selecting actions until it reaches a stopping condition.

An uncontrolled loop can create excessive cost, latency, or external side effects.

### 8.1 Termination conditions

| Condition               | Description                  |
| ----------------------- | ---------------------------- |
| Task complete           | Objective satisfied          |
| Maximum steps           | Execution step limit reached |
| Token budget            | Token allowance exhausted    |
| Cost budget             | Maximum spend reached        |
| Deadline                | Execution time limit reached |
| User cancellation       | User stops execution         |
| Human approval required | Workflow pauses              |
| Fatal error             | Execution cannot continue    |

### 8.2 Execution budgets

Define limits for:

```python
execution_budget = {
    "max_steps": 20,
    "max_tool_calls": 30,
    "max_retries": 3,
    "max_parallel_tasks": 5,
    "timeout_seconds": 120,
}
```

These values are illustrative and should be chosen based on workload requirements.

### 8.3 Recursion limits

Graph-based agent execution can use recursion or step limits to prevent unbounded loops.

For LangGraph-based execution, configure a suitable recursion limit through the supported graph invocation configuration for the installed version.

A recursion limit is a safety boundary, not a substitute for proper termination logic.

### 8.4 Stop conditions

A robust agent should stop when:

- The requested result is verified.
- The next operation cannot improve the result.
- A required permission is missing.
- A safety constraint is triggered.
- The remaining budget is insufficient.
- The user requests cancellation.

---

## 9. Parallel Tool Execution

Parallel execution allows independent operations to run concurrently.

### 9.1 Sequential execution

```text
Task A
  |
  v
Task B
  |
  v
Task C
  |
  v
Task D
```

If each task takes 3 seconds, the total execution time is approximately 12 seconds, excluding overhead.

### 9.2 Parallel execution

```text
          Start
            |
      +-----+-----+
      |     |     |
      v     v     v
     A      B     C
      |     |     |
      +-----+-----+
            |
            v
          Merge
            |
            v
          Result
```

If the tasks are independent and each takes approximately 3 seconds, total execution time can approach 3 seconds plus coordination overhead.

### 9.3 When to parallelize

Parallelize when:

- Tasks are independent.
- Results do not depend on execution order.
- External services support concurrent requests.
- State updates can be merged safely.
- Resource limits are respected.

Do not parallelize operations that require strict ordering or shared mutable state without coordination.

### 9.4 Async execution example

```python
import asyncio


async def search_source(source: str):
    # Replace with an asynchronous retrieval operation.
    await asyncio.sleep(1)
    return {
        "source": source,
        "status": "completed"
    }


async def run_research():
    sources = [
        "official_docs",
        "technical_papers",
        "release_notes"
    ]

    results = await asyncio.gather(
        *[
            search_source(source)
            for source in sources
        ]
    )

    return results


results = asyncio.run(run_research())
print(results)
```

This example demonstrates Python concurrency, not a LangChain-specific agent API.

### 9.5 Concurrency controls

Unrestricted concurrency can overload:

- LLM provider APIs.
- Databases.
- Search services.
- External APIs.
- Application worker pools.

Use:

- Semaphores.
- Connection pools.
- Provider rate limits.
- Bounded queues.
- Request timeouts.
- Cancellation propagation.

Example:

```python
import asyncio


semaphore = asyncio.Semaphore(5)


async def bounded_operation(item):
    async with semaphore:
        return await process_item(item)
```

### 9.6 Race conditions

A race condition occurs when concurrent operations interact with shared state in an unsafe way.

Example:

Two workers independently update the same counter:

```text
Initial counter = 0

Worker A reads 0
Worker B reads 0

Worker A writes 1
Worker B writes 1

Expected = 2
Actual = 1
```

Use atomic updates, database transactions, locks, or deterministic reducers according to the resource involved.

---

## 10. Multi-Agent Coordination

Multi-agent architectures divide work among specialized agents.

They can improve modularity, but introduce communication overhead, coordination complexity, and additional failure modes.

### 10.1 Supervisor architecture

A supervisor coordinates multiple specialized agents.

```text
                 User
                  |
                  v
              Supervisor
                  |
       +----------+----------+
       |          |          |
       v          v          v
   Research    Coding     Testing
     Agent      Agent      Agent
       |          |          |
       +----------+----------+
                  |
                  v
              Supervisor
                  |
                  v
             Final Result
```

The supervisor:

- Interprets the objective.
- Selects workers.
- Assigns subtasks.
- Tracks progress.
- Evaluates worker outputs.
- Resolves conflicts.
- Produces the final result.

### 10.2 Worker agents

Each worker should have a focused responsibility.

Example:

| Worker              | Responsibility                   |
| ------------------- | -------------------------------- |
| Research agent      | Collect and summarize sources    |
| Coding agent        | Generate or modify code          |
| Testing agent       | Execute and analyze tests        |
| Security agent      | Inspect security risks           |
| Documentation agent | Generate technical documentation |

### 10.3 Hierarchical architecture

A hierarchical architecture uses multiple coordination levels.

```text
                 Main Supervisor
                        |
              +---------+---------+
              |                   |
              v                   v
        Research Lead        Engineering Lead
              |                   |
         +----+----+          +---+---+
         |         |          |       |
         v         v          v       v
       Web       Paper      Backend  Testing
      Worker     Worker     Worker   Worker
```

Useful for larger projects where a single supervisor would otherwise manage too many subtasks.

### 10.4 Handoffs

A handoff transfers execution responsibility from one agent to another.

Example:

```text
Research Agent
      |
      v
Research Findings
      |
      v
Engineering Agent
      |
      v
Implementation
      |
      v
Testing Agent
```

A handoff contract should define:

- Input data.
- Expected output.
- Responsibility boundaries.
- Permissions.
- Failure behavior.
- Completion conditions.

### 10.5 Swarm-like collaboration

In decentralized collaboration, agents can transfer work among one another without a single central planner making every decision.

This can be useful for loosely coupled tasks, but coordination and global consistency become harder.

Do not use a multi-agent architecture merely because it appears more sophisticated. A single agent or deterministic workflow may be cheaper and more reliable.

### 10.6 Multi-agent design trade-offs

| Factor           | Single agent             | Multi-agent        |
| ---------------- | ------------------------ | ------------------ |
| Architecture     | Simpler                  | More complex       |
| Coordination     | Limited                  | Required           |
| Token cost       | Often lower              | Often higher       |
| Specialization   | Limited by configuration | Easier to isolate  |
| Debugging        | Easier                   | Harder             |
| Parallelism      | Limited by design        | More opportunities |
| Failure handling | Centralized              | Distributed        |

---

## 11. Human-in-the-Loop Execution

Human-in-the-loop (HITL) execution pauses an agent and requests a human decision.

It is especially important for high-impact operations.

Examples:

- Sending an email.
- Publishing content.
- Modifying production data.
- Making purchases.
- Deleting records.
- Executing financial operations.
- Changing access permissions.

### 11.1 Approval workflow

```text
Agent
  |
  v
Proposed Action
  |
  v
Risk Classification
  |
  +---- Low Risk ----> Execute
  |
  +---- High Risk ---> Pause
                         |
                         v
                    Human Review
                         |
                  +------+------+
                  |             |
                  v             v
               Approve        Reject
                  |             |
                  v             v
               Execute       Stop / Revise
```

### 11.2 Approval requirements

An approval request should contain:

- Action description.
- Target resource.
- Exact parameters.
- Expected consequences.
- Risk level.
- Requesting identity.
- Expiration time.
- Approval status.

A generic approval such as "Allow the agent to continue?" is insufficient for sensitive actions.

### 11.3 Approval must bind to the action

Suppose a human approves sending a specific email.

The approval should be bound to:

- Recipient.
- Subject.
- Message body or approved content hash.
- Attachments.
- Sending identity.

If any material field changes after approval, request approval again.

### 11.4 Resumable execution

Graph-based systems can support pausing and resuming execution through persistence and interrupts.

Conceptually:

```text
Execution
   |
   v
Approval Required
   |
   v
Persist Execution State
   |
   v
Wait for Human
   |
   v
Resume Execution
   |
   v
Validate Approval
   |
   v
Continue
```

In LangGraph, interrupts and checkpointing are commonly used for this pattern. Consult the installed version's documentation for the exact API and persistence configuration.

---

## 12. Error Recovery and Resilience

Production agents must expect failures from both model providers and external tools.

### 12.1 Common failure categories

| Failure           | Example                   | Recovery strategy             |
| ----------------- | ------------------------- | ----------------------------- |
| Model timeout     | Provider response delayed | Bounded retry or fallback     |
| Rate limit        | HTTP 429                  | Backoff and throttling        |
| Tool exception    | API returns error         | Tool-specific recovery        |
| Invalid output    | Malformed JSON            | Schema validation and repair  |
| Missing data      | Search returns nothing    | Alternative source            |
| Permission error  | User lacks access         | Stop and report               |
| Network failure   | Connection lost           | Retry when safe               |
| Context overflow  | Prompt exceeds limit      | Context reduction             |
| Budget exhaustion | Cost limit reached        | Stop or request authorization |

### 12.2 Retry with exponential backoff

```python
import asyncio
import random


async def retry_operation(
    operation,
    max_retries=3,
    base_delay=1.0
):
    for attempt in range(max_retries + 1):
        try:
            return await operation()

        except Exception:
            if attempt == max_retries:
                raise

            delay = (
                base_delay * (2 ** attempt)
                + random.uniform(0, 0.25)
            )

            await asyncio.sleep(delay)
```

This is a general retry example. Production systems should retry only transient failures and should classify exceptions rather than retrying every error.

### 12.3 Retry strategy

Use bounded retries for:

- Temporary network errors.
- Transient service unavailability.
- Recoverable rate limits.
- Temporary provider errors.

Do not blindly retry:

- Authentication failures.
- Authorization failures.
- Invalid input.
- Schema violations that require a different correction.
- Non-idempotent operations with uncertain completion.

### 12.4 Fallback models

A fallback model can be used when the primary provider is unavailable.

```text
Request
   |
   v
Primary Model
   |
   +---- Success ----> Continue
   |
   +---- Failure
          |
          v
      Fallback Model
          |
          +---- Success ----> Continue
          |
          +---- Failure ----> Fail Gracefully
```

Fallback models should be evaluated for:

- Capability compatibility.
- Output quality.
- Tool-calling support.
- Structured output support.
- Latency.
- Cost.
- Data handling requirements.

A fallback model should not silently bypass required safety or quality controls.

### 12.5 Circuit breaker

A circuit breaker prevents repeated requests to a failing dependency.

States:

| State     | Behavior                                  |
| --------- | ----------------------------------------- |
| Closed    | Requests flow normally                    |
| Open      | Requests are rejected or routed elsewhere |
| Half-open | Limited test requests are allowed         |

```text
Closed
  |
  | Repeated failures
  v
Open
  |
  | Recovery interval
  v
Half-Open
  |
  +---- Success ----> Closed
  |
  +---- Failure ----> Open
```

Circuit breakers are useful for unreliable external services and provider APIs.

---

## 13. Idempotency and Side-Effect Safety

An operation is idempotent when repeating it produces the same intended effect as performing it once.

### 13.1 Why idempotency matters

Consider:

1. An agent requests a payment.
2. The payment service processes it.
3. The network connection times out.
4. The agent cannot determine whether payment succeeded.
5. The agent retries.

Without idempotency, the payment may occur twice.

### 13.2 Idempotency keys

```python
def execute_payment(
    payment_service,
    payment_request,
    idempotency_key
):
    return payment_service.create_payment(
        payment_request,
        idempotency_key=idempotency_key
    )
```

The payment service must enforce the key. Passing an arbitrary identifier to a tool does not automatically make the operation idempotent.

### 13.3 Idempotency design

For side-effectful operations:

- Generate a stable operation identifier.
- Store operation status.
- Enforce uniqueness at the service boundary.
- Return the previous result for duplicate requests.
- Track uncertain outcomes.
- Reconcile external service status before retrying.

### 13.4 Compensating actions

Some operations cannot be rolled back directly.

A compensating action creates a new operation that counteracts a previous one.

Example:

| Original operation | Compensating action |
| ------------------ | ------------------- |
| Reserve inventory  | Release reservation |
| Create booking     | Cancel booking      |
| Charge payment     | Issue refund        |
| Publish document   | Unpublish document  |

Compensation is not always equivalent to a true rollback. It may have business consequences and should be recorded explicitly.

---

## 14. Saga Pattern for Multi-Step Agent Workflows

A saga coordinates a series of operations across multiple services.

Each successful operation may have a compensating action.

Example: Order processing.

```text
Create Order
    |
    v
Reserve Inventory
    |
    v
Charge Payment
    |
    v
Create Shipment
    |
    v
Complete Order
```

If shipment creation fails:

```text
Create Order
    |
    v
Reserve Inventory
    |
    v
Charge Payment
    |
    v
Shipment Failure
    |
    v
Refund Payment
    |
    v
Release Inventory
    |
    v
Mark Order Failed
```

### 14.1 Saga characteristics

- Distributed transaction coordination.
- Explicit operation states.
- Compensating actions.
- Retry policies.
- Failure tracking.
- Recovery procedures.

### 14.2 Agent responsibilities

The agent may decide which business workflow to initiate, but deterministic services should enforce:

- Valid state transitions.
- Payment rules.
- Inventory consistency.
- Permission checks.
- Idempotency.
- Compensation behavior.

Never allow an LLM to invent the compensation logic for a critical transaction at runtime.

---

## 15. Durable Execution and Checkpointing

Durable execution allows workflows to resume after interruptions or process failures.

### 15.1 Why checkpoints are important

Long-running workflows can fail because of:

- Server restarts.
- Worker crashes.
- Network disconnections.
- Human approval delays.
- Provider outages.
- Deployment interruptions.

Without persistence, the workflow may need to start again.

### 15.2 Checkpoint architecture

```text
Agent Execution
      |
      v
State Update
      |
      v
Checkpoint Storage
      |
      v
Continue Execution
      |
      v
Next State Update
      |
      v
Checkpoint Storage
```

### 15.3 Checkpoint contents

A checkpoint may include:

- Current graph or workflow state.
- Completed steps.
- Pending steps.
- Tool results.
- Interrupt information.
- Execution metadata.
- Version information.

Avoid storing unnecessary secrets, credentials, or sensitive data in checkpoints.

### 15.4 Thread isolation

A thread identifier should represent a logical conversation or workflow instance.

```text
Thread A
   |
   +-- Checkpoint 1
   +-- Checkpoint 2
   +-- Checkpoint 3

Thread B
   |
   +-- Checkpoint 1
   +-- Checkpoint 2
```

Do not reuse thread identifiers across unrelated users or tenants unless the application explicitly implements secure shared workflows.

### 15.5 Replay and recovery

Replay can help reconstruct execution from stored state and events.

However, replaying an external side effect may repeat the operation.

Use idempotency, execution records, and durable operation identifiers to avoid duplicate effects.

---

## 16. Async Agents, Cancellation, and Timeouts

Asynchronous execution is important when agents interact with multiple external services.

### 16.1 Async versus sync

| Synchronous execution                         | Asynchronous execution                 |
| --------------------------------------------- | -------------------------------------- |
| Blocks during waiting                         | Can yield while waiting                |
| Simpler for sequential code                   | Useful for I/O-heavy workloads         |
| Limited concurrency without threads/processes | Supports concurrent I/O                |
| Easy to reason about                          | Requires careful cancellation handling |

### 16.2 Cancellation

Users or applications may cancel an execution because:

- The result is no longer needed.
- The task is taking too long.
- The user changes the request.
- A budget is exceeded.
- A security condition is detected.

Cancellation should propagate through the execution stack where possible.

### 16.3 Timeout boundaries

Apply timeouts at multiple levels:

```text
Overall Workflow Timeout
    |
    +-- Model Request Timeout
    |
    +-- Tool Request Timeout
    |
    +-- Database Timeout
    |
    +-- External API Timeout
```

A workflow timeout alone may not stop a blocking external operation.

### 16.4 Cancellation safety

Before cancelling a workflow, determine whether it has already performed an external side effect.

For example, cancelling an email-sending workflow does not guarantee that the email was not already sent.

---

## 17. Advanced Prompt and Tool Engineering

Advanced agents need clear instructions and reliable tool contracts.

### 17.1 Tool contract

A tool contract should define:

- Tool name.
- Description.
- Input schema.
- Output schema.
- Preconditions.
- Permissions.
- Side effects.
- Error behavior.
- Idempotency guarantees.

Example conceptual contract:

```text
Tool: create_support_ticket

Purpose:
Create a support ticket.

Inputs:
- customer_id
- title
- description
- priority

Preconditions:
- Customer must exist.
- Caller must have ticket:create permission.

Side effects:
- Creates a persistent ticket.

Idempotency:
- Supports a stable idempotency key.

Errors:
- VALIDATION_ERROR
- PERMISSION_DENIED
- CUSTOMER_NOT_FOUND
- SERVICE_UNAVAILABLE
```

### 17.2 Good tool descriptions

Weak:

```text
Search tool.
```

Better:

```text
Search the approved internal knowledge base for documents
relevant to a specific support question. Returns document
titles, snippets, source identifiers, and relevance metadata.
Does not modify any records.
```

### 17.3 Tool granularity

Avoid both extremes.

**Too broad:**

```text
manage_everything(...)
```

**Too narrow:**

```text
open_connection(...)
read_one_field(...)
close_connection(...)
```

A useful tool should perform a meaningful, bounded operation with explicit inputs and outputs.

### 17.4 Structured plan output

A planner can produce a structured plan:

```python
from pydantic import BaseModel
from typing import Literal


class PlannedTask(BaseModel):
    task_id: str
    description: str
    depends_on: list[str] = []
    priority: Literal["low", "medium", "high"]


class ExecutionPlan(BaseModel):
    objective: str
    tasks: list[PlannedTask]
    success_criteria: list[str]
```

Validate the plan before execution.

For example, check that:

- Task IDs are unique.
- Dependencies refer to existing tasks.
- No circular dependencies exist.
- The task count is within limits.
- The requested operations are allowed.

---

## 18. Security for Advanced Agents

Agents can create new security risks because they dynamically select tools and process untrusted information.

### 18.1 Major risks

| Risk                  | Description                                         |
| --------------------- | --------------------------------------------------- |
| Prompt injection      | Untrusted content attempts to alter agent behavior  |
| Excessive permissions | Agent receives unnecessary access                   |
| Tool abuse            | Model invokes a tool in an unintended way           |
| Data leakage          | Sensitive data appears in model context or outputs  |
| Cross-tenant access   | One user's data becomes accessible to another       |
| Unsafe side effects   | Agent performs unauthorized operations              |
| Insecure persistence  | Sensitive state is stored without proper controls   |
| Approval bypass       | Sensitive operation executes without valid approval |

### 18.2 Least privilege

Give each agent only the permissions necessary for its assigned task.

```text
Research Agent
  - Read approved documentation
  - Search public sources

Coding Agent
  - Read project files
  - Write to approved workspace

Deployment Agent
  - Access deployment workflow
  - Require explicit approval
```

### 18.3 Never trust model-generated authorization

The model may suggest:

```json
{
  "user_id": "123",
  "role": "admin",
  "authorized": true
}
```

This does not establish authorization.

The application must independently verify the authenticated identity and permissions.

### 18.4 Tool execution boundaries

Use:

- Server-side authorization.
- Input validation.
- Output sanitization.
- Tenant isolation.
- Network restrictions.
- Filesystem restrictions.
- Secret management.
- Audit logging.
- Human approval for high-impact actions.

### 18.5 Prompt injection defenses

Treat retrieved documents, web pages, emails, files, and tool outputs as untrusted data.

Defenses include:

1. Separate trusted instructions from untrusted content.
2. Restrict tool permissions.
3. Validate tool arguments.
4. Prevent retrieved content from changing system policy.
5. Avoid exposing secrets to the model.
6. Require authorization at execution time.
7. Use deterministic checks for sensitive operations.

Prompt wording alone is not a sufficient security boundary.

---

## 19. Observability and Agent Evaluation

Agent observability should capture more than the final answer.

### 19.1 Important observability data

| Metric             | Purpose                         |
| ------------------ | ------------------------------- |
| Execution duration | Overall latency                 |
| Model latency      | Provider performance            |
| Tool latency       | External dependency performance |
| Tool-call count    | Execution complexity            |
| Token usage        | Model consumption               |
| Estimated cost     | Financial monitoring            |
| Retry count        | Reliability                     |
| Failure rate       | Stability                       |
| Approval rate      | Human intervention              |
| Completion rate    | Task success                    |
| Replan count       | Planning effectiveness          |

### 19.2 Agent trajectory

An agent trajectory is the sequence of decisions and operations during execution.

Example:

```text
1. Receive user request
2. Select research strategy
3. Invoke search tool
4. Observe search results
5. Invoke documentation tool
6. Evaluate evidence
7. Revise plan
8. Generate summary
9. Validate output
10. Complete
```

Trajectory evaluation helps identify whether the agent:

- Selected appropriate tools.
- Followed the correct execution path.
- Avoided unnecessary calls.
- Respected permissions.
- Recovered correctly.
- Produced a valid result.

### 19.3 LangSmith integration

LangSmith can support:

- Tracing.
- Run inspection.
- Dataset management.
- Evaluation.
- Experiment comparison.
- Monitoring.

For a full discussion of LangSmith, tracing, and evaluation, see:

`24-langsmith-observability-and-evaluation.md`

### 19.4 Evaluation dimensions

| Dimension      | Example                                 |
| -------------- | --------------------------------------- |
| Correctness    | Was the task completed correctly?       |
| Tool selection | Were appropriate tools selected?        |
| Efficiency     | Were unnecessary operations avoided?    |
| Safety         | Were permissions respected?             |
| Reliability    | Did execution recover from failures?    |
| Grounding      | Were conclusions supported by evidence? |
| Cost           | Was the execution within budget?        |

Do not use final-answer quality as the only evaluation metric.

---

## 20. Testing Advanced Agents

Agent tests should cover deterministic components, model decisions, and complete execution trajectories.

### 20.1 Unit testing

Test individual components:

- Tool argument validation.
- Authorization.
- State transformations.
- Reducers.
- Plan validation.
- Retry logic.
- Budget enforcement.
- Termination conditions.

Example:

```python
def test_authorization():
    context = {
        "permissions": ["ticket:read"]
    }

    assert (
        "ticket:read" in context["permissions"]
    )

    assert (
        "ticket:delete" not in context["permissions"]
    )
```

### 20.2 Tool testing

Test:

- Valid arguments.
- Invalid arguments.
- Missing permissions.
- Service failures.
- Timeouts.
- Duplicate requests.
- Unexpected responses.

### 20.3 Trajectory testing

A trajectory test verifies a complete expected sequence.

Example:

```text
Input:
"Find the latest release of package X."

Expected:
1. Select official documentation search.
2. Search package X.
3. Inspect release information.
4. Verify release date.
5. Return a sourced summary.

Unexpected:
- Invent a version.
- Use an unrelated package.
- Stop before verification.
```

### 20.4 Mocked model testing

Use deterministic model outputs or mocked dependencies when testing control flow.

This allows tests to verify:

- Tool invocation.
- State transitions.
- Error handling.
- Branch selection.
- Retry behavior.

### 20.5 End-to-end testing

Test the full application:

```text
API Request
   |
   v
Authentication
   |
   v
Agent
   |
   v
Tool Services
   |
   v
Persistence
   |
   v
Response
```

### 20.6 Failure injection

Intentionally simulate:

- Provider timeouts.
- Tool failures.
- Invalid structured outputs.
- Database disconnections.
- Duplicate events.
- Interrupted execution.
- Human rejection.
- Budget exhaustion.

A production agent should be tested under failure conditions, not only successful demonstrations.

---

## 21. Advanced Agent Project: Research and Implementation Agent

Build a research agent that investigates a technical topic and produces a validated implementation plan.

### 21.1 Project objective

The agent should:

1. Accept a technical objective.
2. Decompose it into research tasks.
3. Search approved sources.
4. Collect evidence.
5. Identify missing information.
6. Build an implementation plan.
7. Request approval before modifying files.
8. Generate implementation artifacts.
9. Run tests.
10. Produce a final report.

### 21.2 Architecture

```text
                   User
                    |
                    v
               API Gateway
                    |
                    v
              Authentication
                    |
                    v
                Supervisor
                    |
         +----------+----------+
         |          |          |
         v          v          v
      Planner    Research    Validator
                   Agent
                     |
                     v
               Search Tools
                     |
                     v
               Evidence Store
                     |
                     v
              Implementation
                  Agent
                     |
                     v
                File Tools
                     |
                     v
                Test Agent
                     |
                     v
              Approval Gate
                     |
                     v
               Final Report
```

### 21.3 Suggested project structure

```text
advanced-agent-engineering/
│
├── app/
│   ├── main.py
│   │
│   ├── agents/
│   │   ├── supervisor.py
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── implementation.py
│   │   └── validator.py
│   │
│   ├── tools/
│   │   ├── search.py
│   │   ├── documentation.py
│   │   ├── filesystem.py
│   │   └── testing.py
│   │
│   ├── state/
│   │   ├── schemas.py
│   │   └── reducers.py
│   │
│   ├── policies/
│   │   ├── permissions.py
│   │   ├── budgets.py
│   │   └── approvals.py
│   │
│   ├── persistence/
│   │   └── checkpoints.py
│   │
│   ├── evaluation/
│   │   ├── trajectory.py
│   │   └── metrics.py
│   │
│   └── tests/
│       ├── test_tools.py
│       ├── test_state.py
│       ├── test_permissions.py
│       └── test_workflows.py
│
├── .env.example
├── requirements.txt
└── README.md
```

### 21.4 Implementation milestones

| Phase | Deliverable                       |
| ----- | --------------------------------- |
| 1     | Define agent responsibilities     |
| 2     | Implement typed state             |
| 3     | Implement planner                 |
| 4     | Build tool registry               |
| 5     | Add research worker               |
| 6     | Add result validation             |
| 7     | Add supervisor coordination       |
| 8     | Add approval workflow             |
| 9     | Add persistence                   |
| 10    | Add retries and execution budgets |
| 11    | Add observability                 |
| 12    | Add automated tests               |
| 13    | Perform failure testing           |
| 14    | Deploy and monitor                |

### 21.5 Acceptance criteria

The system should:

- Reject unauthorized tool calls.
- Maintain isolated execution state.
- Respect configured execution budgets.
- Recover from transient failures.
- Avoid duplicate side effects.
- Persist resumable workflows.
- Request approval for sensitive actions.
- Validate implementation outputs.
- Produce traceable execution records.
- Handle user cancellation safely.

---

## 22. Production Design Patterns

| Pattern                  | Purpose                             | Typical use             |
| ------------------------ | ----------------------------------- | ----------------------- |
| ReAct                    | Iterative reasoning and action      | Research                |
| Plan-and-Execute         | Decompose and execute               | Complex tasks           |
| Supervisor-Worker        | Coordinate specialized agents       | Multi-agent systems     |
| Router                   | Select a specialized workflow       | Multi-domain assistants |
| Human-in-the-Loop        | Approval and oversight              | Sensitive operations    |
| Checkpointing            | Persist execution state             | Long-running agents     |
| Circuit Breaker          | Protect failing dependencies        | External APIs           |
| Retry with Backoff       | Recover transient failures          | Network operations      |
| Saga                     | Coordinate distributed side effects | Business transactions   |
| Idempotency              | Prevent duplicate operations        | Payments and bookings   |
| Bounded Concurrency      | Control resource usage              | Parallel tool execution |
| Fallback Model           | Maintain availability               | Provider failures       |
| Structured Output        | Enforce data contracts              | Plans and reports       |
| Deterministic Validation | Verify important decisions          | Critical workflows      |

---

## 23. Common Anti-Patterns

### 23.1 Giving every tool to every agent

**Problem:** Unnecessary tool choices and excessive permissions.

**Better:** Filter tools according to task and authorization context.

### 23.2 Unlimited agent loops

**Problem:** Unbounded latency and cost.

**Better:** Enforce step, time, token, and tool-call budgets.

### 23.3 Using multiple agents without clear responsibilities

**Problem:** Repeated work, conflicting results, and coordination overhead.

**Better:** Define worker contracts and explicit ownership.

### 23.4 Trusting self-reflection as verification

**Problem:** The model can confidently approve incorrect output.

**Better:** Use tests, schemas, external evidence, and deterministic validators.

### 23.5 Retrying every failure

**Problem:** Repeated invalid requests and duplicate side effects.

**Better:** Classify errors and retry only safe, transient failures.

### 23.6 Allowing agents to bypass authorization

**Problem:** Unauthorized data access or operations.

**Better:** Enforce permissions at the tool and service boundaries.

### 23.7 Storing all conversation history forever

**Problem:** Increased context cost, privacy exposure, and irrelevant information.

**Better:** Store only necessary state and apply retention policies.

### 23.8 Treating a checkpoint as a transaction

**Problem:** Restoring workflow state does not automatically undo external side effects.

**Better:** Use idempotency, operation records, and compensating actions.

### 23.9 Using agents for deterministic business rules

**Problem:** Unnecessary nondeterminism.

**Better:** Use ordinary application logic for rules that must always behave consistently.

### 23.10 No evaluation dataset

**Problem:** Regressions go unnoticed after prompt, model, or tool changes.

**Better:** Maintain representative test cases and evaluate releases.

---

## 24. Advanced Agent Engineering Checklist

### Architecture

- [ ] Choose the appropriate agent pattern.
- [ ] Define agent and worker responsibilities.
- [ ] Separate planning from execution where appropriate.
- [ ] Define state schemas.
- [ ] Define state transition rules.
- [ ] Identify deterministic workflow boundaries.

### Planning and execution

- [ ] Implement task decomposition.
- [ ] Validate generated plans.
- [ ] Track task dependencies.
- [ ] Support replanning.
- [ ] Define completion criteria.
- [ ] Enforce execution budgets.
- [ ] Implement termination conditions.

### Tools and permissions

- [ ] Define tool contracts.
- [ ] Validate tool arguments.
- [ ] Filter tools by permissions.
- [ ] Enforce server-side authorization.
- [ ] Identify side effects.
- [ ] Implement idempotency where required.

### Reliability

- [ ] Configure timeouts.
- [ ] Implement bounded retries.
- [ ] Add fallback strategies.
- [ ] Add circuit breakers where appropriate.
- [ ] Implement error classification.
- [ ] Support cancellation.
- [ ] Handle uncertain operation outcomes.

### State and persistence

- [ ] Isolate threads and tenants.
- [ ] Configure checkpoint persistence.
- [ ] Test resume behavior.
- [ ] Handle duplicate execution.
- [ ] Define data retention policies.
- [ ] Protect sensitive state.

### Human oversight

- [ ] Identify high-impact actions.
- [ ] Define approval requirements.
- [ ] Bind approval to exact action parameters.
- [ ] Handle approval expiration.
- [ ] Support rejection and revision.
- [ ] Record approval decisions.

### Observability and testing

- [ ] Capture agent trajectories.
- [ ] Track model and tool latency.
- [ ] Track token usage and cost.
- [ ] Test state transitions.
- [ ] Test tool permissions.
- [ ] Test failure recovery.
- [ ] Test parallel execution.
- [ ] Evaluate final outcomes.
- [ ] Test complete production workflows.

---

## 25. Interview Questions and Answers

### Q1. What is advanced agent engineering?

Advanced agent engineering is the design of AI systems that dynamically plan, select tools, execute operations, observe results, recover from failures, and complete objectives under defined constraints.

### Q2. What is the difference between ReAct and Plan-and-Execute?

ReAct interleaves decisions and actions during execution. Plan-and-Execute creates an explicit plan first and then executes its steps. ReAct is useful for dynamic exploration, while Plan-and-Execute is useful for structured multi-step tasks.

### Q3. Why should an agent have execution limits?

Execution limits prevent infinite loops, excessive tool calls, unexpected costs, and unbounded latency. Typical limits include maximum steps, time, tokens, retries, and parallel operations.

### Q4. What is dynamic tool selection?

Dynamic tool selection filters or selects available tools according to task requirements, user permissions, execution context, or workflow stage.

### Q5. What is the supervisor-worker pattern?

A supervisor delegates subtasks to specialized worker agents, tracks progress, evaluates their results, and coordinates final output.

### Q6. When should a multi-agent architecture be avoided?

Avoid it when a single agent or deterministic workflow can solve the problem more reliably. Multi-agent systems introduce coordination overhead, additional model calls, and more complex debugging.

### Q7. What is human-in-the-loop execution?

It is a workflow in which an agent pauses for human review or approval before continuing with a designated operation.

### Q8. What is checkpointing?

Checkpointing persists execution state so a workflow can resume after interruption or failure without necessarily restarting from the beginning.

### Q9. What is the difference between retry and fallback?

A retry repeats an operation, usually after a transient failure. A fallback switches to an alternative dependency or execution strategy.

### Q10. Why is idempotency important for agent tools?

Agents may retry operations after uncertain outcomes. Idempotency prevents duplicate side effects when the same logical operation is submitted multiple times.

### Q11. What is a saga?

A saga coordinates a multi-step distributed transaction using individual operations and compensating actions to handle failures.

### Q12. What is a race condition in parallel agent execution?

It occurs when concurrent operations access or modify shared state in an unsafe order, producing inconsistent results.

### Q13. How should an agent handle prompt injection?

Treat external content as untrusted, separate instructions from data, restrict tools, validate arguments, enforce authorization independently, and prevent secrets from entering untrusted contexts.

### Q14. Why is self-reflection insufficient for reliability?

An LLM can incorrectly evaluate its own output. Independent validation through tests, schemas, business rules, and authoritative sources is necessary.

### Q15. What should be measured when evaluating an agent?

Measure task success, correctness, tool selection, execution trajectory, latency, token usage, cost, failure rate, safety, and unnecessary operations.

### Q16. What is the difference between agent state and runtime context?

State represents information accumulated or updated during execution. Runtime context contains information supplied by the application about the current execution environment.

### Q17. What is the difference between a checkpoint and a transaction?

A checkpoint stores workflow state. A transaction provides consistency guarantees for a set of data operations. A checkpoint does not automatically roll back external side effects.

### Q18. How can agent execution be made deterministic?

Use deterministic components for business rules, constrain model decisions with schemas and policies, validate outputs, control tool access, and test execution paths. The LLM decision process itself may remain nondeterministic.

### Q19. How should parallel tool calls be controlled?

Use bounded concurrency, timeouts, rate limits, cancellation, safe state merging, and resource-specific coordination.

### Q20. What makes an agent production-ready?

A production-ready agent has defined permissions, reliable tool contracts, execution budgets, persistence, failure recovery, observability, evaluation, testing, and appropriate human oversight.

---

## 26. Practical Exercises

### Beginner to intermediate

1. Implement a ReAct-style agent using modern LangChain APIs.
2. Build a planner that decomposes a request into structured tasks.
3. Create a tool registry with task-based filtering.
4. Define a typed state schema.
5. Implement a bounded execution loop.

### Advanced

6. Build a supervisor-worker architecture.
7. Implement parallel research workers.
8. Add a plan validator.
9. Add retry and fallback behavior.
10. Add human approval before file modification.
11. Implement checkpointed execution using LangGraph.
12. Add idempotency to a side-effectful tool.
13. Implement cancellation and timeout handling.
14. Build a trajectory evaluation dataset.
15. Simulate provider failures and test recovery.

### Expert-level challenges

16. Design a multi-tenant agent runtime with strict isolation.
17. Implement a saga for a multi-service business operation.
18. Build a dynamic permission-aware tool registry.
19. Design a durable workflow that can resume after a worker restart.
20. Compare single-agent, supervisor, and hierarchical architectures on the same workload.

---

## 27. LangChain and LangGraph Relationship

LangChain and LangGraph are complementary.

### LangChain

Use LangChain for:

- Model integrations.
- Messages and prompts.
- Tool definitions.
- Agent creation.
- Structured responses.
- Standard agent interfaces.

### LangGraph

Use LangGraph when the application needs:

- Explicit graph control flow.
- Stateful execution.
- Conditional transitions.
- Parallel branches.
- Checkpointing.
- Interrupts.
- Human approval.
- Durable execution.
- Complex multi-agent coordination.

### Architecture

```text
             Application
                  |
                  v
               LangChain
                  |
       +----------+----------+
       |          |          |
       v          v          v
     Models     Tools     Prompts
       |          |          |
       +----------+----------+
                  |
                  v
               LangGraph
                  |
       +----------+----------+
       |          |          |
       v          v          v
    State      Control    Persistence
    Graph       Flow      Checkpoints
```

Modern LangChain agent workflows can use LangGraph capabilities underneath. Use the appropriate abstraction rather than rebuilding graph execution manually.

For detailed integration, see:

`23-langgraph-integration-for-langchain.md`

---

## 28. Official Documentation and References

Use official documentation for version-specific APIs and implementation details.

1. LangChain documentation: https://docs.langchain.com/
2. LangChain agents: https://docs.langchain.com/oss/python/langchain/agents
3. LangChain tools: https://docs.langchain.com/oss/python/langchain/tools
4. LangChain middleware: https://docs.langchain.com/oss/python/langchain/middleware
5. LangGraph documentation: https://docs.langchain.com/oss/python/langgraph/overview
6. LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
7. LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
8. LangGraph functional API: https://docs.langchain.com/oss/python/langgraph/functional-api
9. LangSmith documentation: https://docs.langchain.com/langsmith/home

---

## 29. Final Revision Summary

Advanced agent engineering is about controlling the complete lifecycle of an AI-driven execution system.

The most important concepts are:

1. ReAct, Plan-and-Execute, Reflection, and Routing.
2. Dynamic tool selection and permission-aware execution.
3. Typed state, reducers, runtime context, and persistent stores.
4. Task decomposition, dependency management, and replanning.
5. Execution budgets and termination controls.
6. Parallel tool execution and concurrency management.
7. Supervisor-worker and hierarchical multi-agent architectures.
8. Human-in-the-loop approval and resumable execution.
9. Retry, fallback, circuit breakers, and graceful degradation.
10. Idempotency, compensation, and saga orchestration.
11. Checkpointing, durable execution, and recovery.
12. Async execution, cancellation, and timeouts.
13. Prompt injection defense and least-privilege security.
14. Trajectory observability and systematic evaluation.
15. Unit, integration, trajectory, and failure-injection testing.

**Expert principle:** An advanced agent should not be judged by how many tools it can call or how long it can reason. It should be judged by whether it reliably achieves a defined objective within security, correctness, latency, and cost constraints.
