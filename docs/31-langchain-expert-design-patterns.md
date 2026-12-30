
# 31 — LangChain Expert Design Patterns

> **Objective:** Master advanced design patterns for building maintainable, composable, reliable, scalable, and production-grade LangChain applications. This chapter focuses on architectural decisions and reusable engineering patterns rather than individual LangChain APIs.

---

## 1. Introduction to Expert LangChain Design

At an advanced level, LangChain engineering is no longer about connecting a prompt to a model. It is about designing systems that coordinate probabilistic model behavior with deterministic software components.

An expert LangChain application should provide:

- **Composability:** Components can be independently developed, tested, replaced, and reused.
- **Determinism:** Business rules and critical decisions remain under application control.
- **Reliability:** Failures, timeouts, retries, and partial execution are handled explicitly.
- **Observability:** Every meaningful operation can be traced and diagnosed.
- **Security:** Identity, authorization, data access, and tool execution are enforced outside model instructions.
- **Extensibility:** Models, tools, retrievers, and workflows can evolve without rewriting the entire application.
- **Cost efficiency:** Model usage, retrieval, context size, and execution paths are optimized.
- **Testability:** Components can be tested independently and evaluated as complete systems.

### 1.1 From simple chains to engineered systems

A simple application:

```text
User Input
    |
    v
Prompt Template
    |
    v
Chat Model
    |
    v
Response
```

A production-oriented application:

```text
                    User Request
                         |
                         v
                 Request Validation
                         |
                         v
                Identity and Context
                         |
                         v
                Intent Classification
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Deterministic Path       Agentic Path
             |                       |
             v                       v
       Business Logic          Tool Selection
             |                       |
             |                 Authorization
             |                       |
             |                 Tool Execution
             |                       |
             +-----------+-----------+
                         |
                         v
                  Result Validation
                         |
                         v
                  Response Assembly
                         |
                         v
                 Observability Layer
                         |
                         v
                     Response
```

The important architectural principle is that an LLM should not control every operation. Use deterministic software for rules that must be predictable and use models where language understanding, reasoning, or generation provides value.

---

## 2. Core Design Principles

### 2.1 Separation of concerns

Each component should have one clearly defined responsibility.

| Component           | Responsibility                            |
| ------------------- | ----------------------------------------- |
| Input adapter       | Normalize incoming requests               |
| Validation layer    | Validate schemas and constraints          |
| Context builder     | Assemble trusted execution context        |
| Prompt layer        | Construct model instructions and messages |
| Model adapter       | Communicate with model providers          |
| Retriever           | Retrieve relevant information             |
| Tool adapter        | Integrate external capabilities           |
| Orchestrator        | Coordinate execution                      |
| Output validator    | Validate generated results                |
| Persistence layer   | Store application state                   |
| Observability layer | Record traces and metrics                 |

Avoid building a single function that validates input, retrieves documents, calls models, executes tools, and writes to databases.

### 2.2 Explicit boundaries

Define clear contracts between components.

For example:

```python
from typing import Protocol

class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
    ) -> list[str]:
        ...
```

The orchestration layer depends on the contract rather than a particular vector database implementation.

This allows the implementation to change without changing the application architecture.

### 2.3 Composition over inheritance

Prefer composing reusable components instead of building deep inheritance hierarchies.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain the topic accurately and concisely."),
    ("human", "{question}"),
])

chain = prompt | model | StrOutputParser()
```

Each component has a separate responsibility:

- Prompt constructs messages.
- Model generates a response.
- Parser converts the model output.

### 2.4 Explicit dependencies

Avoid hidden global dependencies.

Prefer dependency injection:

```python
class SupportService:
    def __init__(
        self,
        model,
        retriever,
        ticket_service,
    ):
        self.model = model
        self.retriever = retriever
        self.ticket_service = ticket_service
```

Benefits:

- Easier unit testing.
- Easier provider replacement.
- Better configuration management.
- Reduced coupling.
- More predictable deployments.

### 2.5 Fail safely

Model output is untrusted input.

Never assume:

- The model followed every instruction.
- JSON output is valid.
- Retrieved documents are trustworthy.
- Tool arguments are authorized.
- A successful model response means a successful business operation.

Validate outputs and enforce business rules in application code.

---

## 3. Runnable Composition Patterns

LangChain's Runnable interface provides a common abstraction for composing model calls, prompts, parsers, retrievers, and other operations.

### 3.1 Sequential composition

Use sequential composition when one component depends on the output of another.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template(
    "Summarize the following text:\n\n{text}"
)

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "text": "LangChain provides abstractions for building LLM applications."
})
```

Execution:

```text
Input
  |
  v
Prompt
  |
  v
Model
  |
  v
Parser
  |
  v
Output
```

Use cases:

- Summarization.
- Translation.
- Classification.
- Text generation.
- Query rewriting.

### 3.2 Parallel composition

Use parallel composition when multiple independent operations can execute concurrently.

```python
from langchain_core.runnables import RunnableParallel

analysis = RunnableParallel(
    summary=summary_chain,
    sentiment=sentiment_chain,
    keywords=keyword_chain,
)

result = analysis.invoke({
    "text": "The customer reported a delayed delivery."
})
```

Conceptual output:

```python
{
    "summary": "...",
    "sentiment": "...",
    "keywords": [...]
}
```

Use parallel execution when:

- Operations do not depend on one another.
- Independent model calls can run concurrently.
- Latency reduction is important.
- Each branch has a separate responsibility.

Do not parallelize operations that mutate the same resource without synchronization.

### 3.3 Branching and routing

Use conditional routing when different input categories require different processing strategies.

```python
from langchain_core.runnables import RunnableBranch

router = RunnableBranch(
    (
        lambda x: x["category"] == "technical",
        technical_chain,
    ),
    (
        lambda x: x["category"] == "billing",
        billing_chain,
    ),
    general_chain,
)
```

Example:

```text
                  Input
                    |
                    v
              Classification
                    |
         +----------+----------+
         |          |          |
         v          v          v
      Technical  Billing    General
         |          |          |
         v          v          v
      Tech Flow  Bill Flow  General Flow
         |          |          |
         +----------+----------+
                    |
                    v
                  Output
```

**Design rule:** Routing decisions involving permissions, financial operations, or other critical business rules should use trusted application logic, not an unconstrained model decision.

### 3.4 Map-reduce composition

Map-reduce is useful when processing large collections of independent documents or chunks.

```text
              Document Collection
                      |
                      v
                 Split Documents
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
        Chunk 1     Chunk 2     Chunk 3
          |           |           |
          v           v           v
       Map LLM     Map LLM     Map LLM
          |           |           |
          +-----------+-----------+
                      |
                      v
                 Reduce Results
                      |
                      v
                 Final Output
```

Typical applications:

- Large document summarization.
- Report generation.
- Multi-document analysis.
- Knowledge extraction.

Consider token limits, parallel request limits, partial failures, and the possibility of information loss during reduction.

### 3.5 Composition with `RunnableLambda`

Use `RunnableLambda` to incorporate application-specific transformations.

```python
from langchain_core.runnables import RunnableLambda

def normalize_input(data: dict) -> dict:
    question = data["question"].strip()

    if not question:
        raise ValueError("Question cannot be empty")

    return {
        **data,
        "question": question,
    }

normalize = RunnableLambda(normalize_input)

chain = normalize | prompt | model
```

Keep transformation functions small, deterministic, and independently testable.

---

## 4. Strategy Pattern for Model Selection

The Strategy Pattern allows an application to switch between model implementations without changing its orchestration logic.

### 4.1 Why model abstraction matters

Different tasks have different requirements:

| Task                   | Model characteristics                   |
| ---------------------- | --------------------------------------- |
| Classification         | Low latency, structured output          |
| Summarization          | Strong instruction following            |
| Complex reasoning      | High reasoning capability               |
| Embedding generation   | Embedding-specific model                |
| High-volume extraction | Low cost, sufficient accuracy           |
| Sensitive workloads    | Approved provider and deployment region |

Do not automatically route every request to the most expensive model.

### 4.2 Model factory

```python
from langchain.chat_models import init_chat_model

def create_model(task: str):
    if task == "classification":
        return init_chat_model(
            "YOUR_FAST_MODEL",
            temperature=0,
        )

    if task == "reasoning":
        return init_chat_model(
            "YOUR_REASONING_MODEL",
        )

    if task == "generation":
        return init_chat_model(
            "YOUR_GENERAL_MODEL",
        )

    raise ValueError(f"Unsupported task: {task}")
```

The model identifiers are configuration placeholders. Use model names and parameters supported by the selected provider integration.

### 4.3 Strategy selection should consider

- Task complexity.
- Required output quality.
- Latency budget.
- Token budget.
- Data sensitivity.
- Regional restrictions.
- Provider availability.
- Cost constraints.

### 4.4 Fallback strategy

A fallback model can improve availability, but it must be compatible with the task.

```python
def invoke_with_fallback(primary, fallback, messages):
    try:
        return primary.invoke(messages)
    except Exception:
        return fallback.invoke(messages)
```

This is a simplified illustration, not a complete production retry implementation.

A production fallback should:

1. Classify the failure.
2. Retry only transient failures.
3. Respect an overall deadline.
4. Avoid retrying invalid requests.
5. Record which provider served the request.
6. Validate the fallback output.
7. Avoid duplicate side effects.

---

## 5. Adapter Pattern for Provider Integrations

The Adapter Pattern hides provider-specific implementation details behind a stable application interface.

### 5.1 Problem

Provider integrations can differ in:

- Authentication.
- Model identifiers.
- Tool-calling support.
- Structured output support.
- Streaming behavior.
- Usage metadata.
- Rate limits.
- Error formats.

Directly coupling business logic to provider-specific APIs makes migrations expensive.

### 5.2 Adapter architecture

```text
            Application Logic
                    |
                    v
             Model Interface
                    |
          +---------+---------+
          |         |         |
          v         v         v
        OpenAI    Anthropic  Google
        Adapter   Adapter    Adapter
          |         |         |
          v         v         v
        Provider APIs
```

LangChain provider integrations already implement common interfaces for supported capabilities.

Use those abstractions where possible instead of creating unnecessary wrappers.

Create an application-specific adapter when the application needs additional behavior such as:

- Tenant-specific routing.
- Centralized logging.
- Provider policy enforcement.
- Custom usage accounting.
- Regional restrictions.
- Unified error handling.

### 5.3 Adapter design example

```python
from typing import Protocol

class ModelGateway(Protocol):
    def generate(self, messages):
        ...

class LangChainModelAdapter:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    def generate(self, messages):
        return self.chat_model.invoke(messages)
```

Business services depend on `ModelGateway`, not a provider-specific SDK.

---

## 6. Decorator Pattern for Cross-Cutting Concerns

The Decorator Pattern adds behavior around an existing operation without modifying its core implementation.

Common uses:

- Logging.
- Timing.
- Metrics.
- Retry policies.
- Input validation.
- Output validation.
- Cost tracking.
- Authorization checks.

### 6.1 Conceptual architecture

```text
             Application Call
                    |
                    v
              Cost Tracking
                    |
                    v
               Logging
                    |
                    v
             Error Handling
                    |
                    v
               Model Call
```

### 6.2 Timing decorator

```python
import time
from functools import wraps

def measure_execution(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"Execution time: {elapsed:.3f}s")

    return wrapper
```

Usage:

```python
@measure_execution
def generate_answer(question: str):
    return chain.invoke({
        "question": question
    })
```

In production, use structured logging and metrics rather than printing directly.

### 6.3 Important distinction

A Python decorator around `invoke()` does not automatically instrument every execution path.

If your application also uses:

- `ainvoke()`
- `batch()`
- `abatch()`
- `stream()`
- `astream()`

You must account for those execution modes separately.

LangChain callbacks and tracing integrations are generally more suitable for framework-wide instrumentation.

---

## 7. Factory Pattern for Reusable Components

The Factory Pattern centralizes component creation and configuration.

### 7.1 Prompt factory

```python
from langchain_core.prompts import ChatPromptTemplate

def create_prompt(task: str):
    templates = {
        "summary": """
        Summarize the following content:
        {content}
        """,
        "classification": """
        Classify the following text:
        {content}
        """,
        "explanation": """
        Explain the following concept:
        {content}
        """,
    }

    if task not in templates:
        raise ValueError("Unknown task")

    return ChatPromptTemplate.from_template(
        templates[task]
    )
```

### 7.2 Retriever factory

```python
def create_retriever(vector_store, strategy: str):
    if strategy == "similarity":
        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

    if strategy == "mmr":
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 5,
                "fetch_k": 20,
            },
        )

    raise ValueError("Unsupported retrieval strategy")
```

### 7.3 Factory benefits

- Centralized configuration.
- Consistent initialization.
- Easier dependency injection.
- Easier testing.
- Environment-specific implementations.

Avoid making factories responsible for unrelated application workflows.

---

## 8. Middleware and Pipeline Pattern

Middleware provides a way to intercept and customize execution at defined stages.

In LangChain v1 agent applications, middleware can be used to customize agent execution, including model interactions, tool execution, state handling, and lifecycle behavior.

### 8.1 Conceptual middleware pipeline

```text
                 User Request
                      |
                      v
                Input Middleware
                      |
                      v
               Context Middleware
                      |
                      v
                 Agent Runtime
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Model Middleware       Tool Middleware
          |                       |
          +-----------+-----------+
                      |
                      v
               Output Middleware
                      |
                      v
                  Response
```

### 8.2 Appropriate middleware responsibilities

| Middleware        | Responsibility                |
| ----------------- | ----------------------------- |
| Authentication    | Establish trusted identity    |
| Authorization     | Enforce access policy         |
| Rate limiting     | Control request volume        |
| PII handling      | Apply approved data policies  |
| Model selection   | Route model requests          |
| Tool validation   | Validate tool inputs          |
| Human approval    | Pause sensitive actions       |
| Output validation | Check generated results       |
| Usage tracking    | Record token and cost metrics |

### 8.3 Middleware design principles

- Keep middleware focused.
- Make ordering explicit.
- Avoid hidden state mutation.
- Define failure behavior.
- Test interactions between middleware components.
- Ensure security checks cannot be bypassed by alternate execution paths.

Middleware should complement authorization and validation in the underlying services, not replace them.

---

## 9. Repository Pattern for Data Access

The Repository Pattern separates application logic from data storage.

### 9.1 Why it matters

A RAG application may use:

- PostgreSQL.
- MongoDB.
- Chroma.
- FAISS.
- Qdrant.
- Pinecone.
- Elasticsearch.

Business logic should not need to know the database's internal query language.

### 9.2 Repository interface

```python
from typing import Protocol

class KnowledgeRepository(Protocol):
    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
    ):
        ...

    def get_by_id(
        self,
        document_id: str,
        *,
        tenant_id: str,
    ):
        ...
```

### 9.3 Application service

```python
class KnowledgeService:
    def __init__(self, repository):
        self.repository = repository

    def answer_context(self, question, tenant_id):
        documents = self.repository.search(
            question,
            tenant_id=tenant_id,
            limit=5,
        )

        return documents
```

### 9.4 Important security requirement

Tenant filtering must be enforced by the data-access implementation and the underlying authorization model.

Do not rely only on a model prompt saying:

```text
Only retrieve documents belonging to the current tenant.
```

The model is not an authorization boundary.

---

## 10. Retrieval Design Patterns

Retrieval quality is one of the most important determinants of RAG performance.

### 10.1 Query transformation

Transform an ambiguous or conversational question into a standalone retrieval query.

```text
Original Question
       |
       v
Query Rewriting
       |
       v
Standalone Search Query
       |
       v
Retriever
```

Example:

Original:

```text
What about its limitations?
```

Rewritten:

```text
What are the limitations of the architecture discussed earlier?
```

The rewriting step should use trusted conversation context and preserve the user's intended meaning.

### 10.2 Multi-query retrieval

Generate multiple semantically different queries to improve recall.

```text
                  User Question
                        |
                        v
                 Query Generator
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       Query A       Query B       Query C
          |             |             |
          v             v             v
      Retriever     Retriever     Retriever
          |             |             |
          +-------------+-------------+
                        |
                        v
                  Merge Results
                        |
                        v
                    Reranking
                        |
                        v
                 Final Documents
```

Potential benefits:

- Higher recall.
- Better coverage of ambiguous questions.
- Improved semantic matching.

Potential costs:

- More retrieval calls.
- Increased latency.
- Duplicate results.
- More reranking work.

### 10.3 Hybrid retrieval

Combine semantic search with lexical search.

```text
                  User Query
                       |
             +---------+---------+
             |                   |
             v                   v
        Vector Search       Keyword Search
             |                   |
             +---------+---------+
                       |
                       v
                  Result Fusion
                       |
                       v
                    Reranker
                       |
                       v
                Context Documents
```

Hybrid retrieval is useful when both semantic similarity and exact keyword matching matter.

Examples include:

- Product identifiers.
- Error codes.
- Legal clauses.
- Technical documentation.
- Exact names and terminology.

### 10.4 Parent-child retrieval

Index smaller chunks for precise matching while retaining larger parent documents for context.

```text
             Parent Document
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Child 1   Child 2   Child 3
          |         |         |
          +---------+---------+
                    |
               Vector Index
                    |
                    v
             Retrieve Child
                    |
                    v
             Fetch Parent
                    |
                    v
              Build Context
```

Benefits:

- Precise retrieval.
- Better contextual completeness.
- Reduced irrelevant context.

### 10.5 Contextual compression

Retrieve candidate documents and remove irrelevant portions before passing them to the model.

```text
Documents
    |
    v
Candidate Retrieval
    |
    v
Relevance Filtering
    |
    v
Context Compression
    |
    v
Final Context
```

Compression must preserve critical qualifications, numerical values, citations, and exceptions.

### 10.6 Retrieval strategy selection

| Strategy               | Best suited for                       |
| ---------------------- | ------------------------------------- |
| Similarity search      | General semantic retrieval            |
| MMR                    | Reducing redundant results            |
| Hybrid search          | Exact terms and semantic relevance    |
| Multi-query            | Ambiguous questions                   |
| Parent-child           | Precise matching with broader context |
| Contextual compression | Reducing irrelevant context           |
| Metadata filtering     | Scoped and authorized retrieval       |
| Reranking              | Improving candidate ordering          |

No single retrieval strategy is universally optimal. Evaluate against a representative query dataset.

---

## 11. State Management Patterns

State becomes important when an application spans multiple steps, user turns, tools, or long-running operations.

### 11.1 Distinguish state types

| State type         | Purpose                        | Example          |
| ------------------ | ------------------------------ | ---------------- |
| Request state      | One request's temporary data   | Current query    |
| Conversation state | Multi-turn context             | Message history  |
| Workflow state     | Multi-step execution           | Approval status  |
| Persistent memory  | Long-term user context         | User preferences |
| Business state     | Authoritative application data | Order status     |
| Execution metadata | Operational context            | Correlation ID   |

Do not combine all these into one unstructured dictionary.

### 11.2 State ownership

Each state field should have a clear owner.

```text
Application
    |
    +-- Identity Service
    |      |
    |      +-- User identity
    |      +-- Roles
    |
    +-- Conversation Store
    |      |
    |      +-- Message history
    |
    +-- Workflow Runtime
    |      |
    |      +-- Execution state
    |      +-- Checkpoints
    |
    +-- Business Database
           |
           +-- Orders
           +-- Payments
           +-- Account records
```

The LLM should not become the source of truth for business records.

### 11.3 State versioning

Long-running workflows may outlive application deployments.

Consider:

- State schema versions.
- Migration logic.
- Backward compatibility.
- Checkpoint compatibility.
- Recovery after deployment.
- Handling removed or renamed fields.

A workflow checkpoint is useful only if the new application version can interpret its stored state safely.

---

## 12. Human-in-the-Loop Design Pattern

Human-in-the-loop (HITL) execution introduces an explicit approval boundary into an otherwise automated workflow.

### 12.1 When to use HITL

- Financial transactions.
- Deleting important data.
- Sending external communications.
- Modifying production systems.
- High-impact account changes.
- Sensitive customer operations.

### 12.2 Workflow

```text
               User Request
                    |
                    v
              Agent Analysis
                    |
                    v
             Proposed Action
                    |
                    v
             Risk Evaluation
                    |
             +------+------+
             |             |
             v             v
          Low Risk      High Risk
             |             |
             v             v
         Auto Execute   Human Review
                           |
                    +------+------+
                    |             |
                    v             v
                 Approved      Rejected
                    |             |
                    v             v
                Execute       Stop Action
                    |
                    v
               Audit Result
```

### 12.3 Approval must bind to the action

An approval should identify:

- The exact action.
- The target resource.
- The parameters.
- The requesting identity.
- The approval identity.
- The policy version.
- The expiration time.
- The action version or hash.

Do not treat a generic approval such as "Yes, proceed" as authorization for a materially different action.

### 12.4 Important implementation rule

Use durable workflow execution for approval pauses. Do not keep an HTTP request open indefinitely while waiting for a human.

---

## 13. Agent and Workflow Design Patterns

Not every problem requires an agent.

A robust architecture often combines deterministic workflows with carefully bounded agentic steps.

### 13.1 Deterministic workflow

Use when:

- The process is well defined.
- The order of operations is known.
- Business rules are strict.
- Repeatability is important.

```text
Validate
   |
   v
Retrieve
   |
   v
Transform
   |
   v
Validate Result
   |
   v
Persist
```

### 13.2 Agentic workflow

Use when:

- The next step depends on the situation.
- Tool selection is dynamic.
- The input is ambiguous.
- The model must decide among permitted actions.

```text
             User Request
                   |
                   v
                 Agent
                   |
             Select Action
                   |
                   v
               Execute Tool
                   |
                   v
             Observe Result
                   |
                   v
              Continue or Stop
```

### 13.3 Hybrid orchestration

Combine deterministic stages with bounded agentic decisions.

```text
              Request
                 |
                 v
           Deterministic
            Validation
                 |
                 v
           Agentic Analysis
                 |
                 v
          Deterministic Policy
              Evaluation
                 |
                 v
          Agentic Tool Selection
                 |
                 v
          Deterministic Tool Auth
                 |
                 v
           Tool Execution
                 |
                 v
          Deterministic Output
              Validation
                 |
                 v
              Response
```

This pattern is especially useful for enterprise applications.

### 13.4 Avoid unnecessary multi-agent systems

Multiple agents introduce:

- Additional model calls.
- More complex state management.
- Communication overhead.
- Harder debugging.
- Potentially conflicting decisions.
- More complicated authorization boundaries.

Start with one agent and explicit tools. Introduce multiple agents only when distinct responsibilities, isolation, or independent execution justify the complexity.

---

## 14. Error Handling and Resilience Patterns

### 14.1 Retry pattern

Use retries for transient failures.

Appropriate examples:

- Temporary network errors.
- Provider rate limits.
- Temporary service unavailability.

Avoid retrying:

- Invalid input.
- Authorization failures.
- Unsupported operations.
- Deterministic validation failures.

Use exponential backoff with jitter and a bounded retry budget.

### 14.2 Circuit breaker pattern

A circuit breaker prevents repeated calls to an unhealthy dependency.

States:

| State     | Behavior                              |
| --------- | ------------------------------------- |
| Closed    | Calls are allowed                     |
| Open      | Calls are rejected or redirected      |
| Half-open | Limited test calls determine recovery |

```text
                 Dependency
                      |
                      v
                Circuit Breaker
                      |
            +---------+---------+
            |         |         |
            v         v         v
          Closed     Open    Half-open
            |         |         |
            v         v         v
         Execute    Reject    Test Call
```

Use circuit breakers around unreliable external providers and services.

### 14.3 Timeout pattern

Set explicit deadlines for:

- Model requests.
- Retrieval operations.
- Tool execution.
- External APIs.
- Overall workflow execution.

A timeout should propagate through downstream operations where possible.

### 14.4 Bulkhead pattern

Isolate resource pools so that failure in one workload does not exhaust resources for another.

Example:

```text
Application
    |
    +-- Interactive Requests
    |      |
    |      +-- Dedicated Concurrency
    |
    +-- Background Summaries
    |      |
    |      +-- Separate Worker Pool
    |
    +-- Document Ingestion
           |
           +-- Separate Queue
```

### 14.5 Idempotency pattern

Repeated execution should not create duplicate side effects.

Use idempotency keys for operations such as:

- Creating tickets.
- Sending notifications.
- Charging accounts.
- Creating orders.
- Triggering external workflows.

An LLM retry must not result in a duplicate payment or repeated destructive action.

### 14.6 Graceful degradation

When a dependency fails, return a reduced but safe result where possible.

Examples:

- Use cached knowledge when live retrieval is unavailable.
- Disable nonessential enrichment.
- Offer a deterministic fallback.
- Return a clear temporary-unavailability response.

Never silently replace an authoritative result with an unverified model guess.

---

## 15. Event-Driven Architecture Pattern

Event-driven architecture decouples components through asynchronous messages.

### 15.1 Architecture

```text
               Application API
                      |
                      v
                  Event Bus
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
      Ingestion    Analytics   Notification
       Worker       Worker       Worker
          |           |           |
          v           v           v
      Vector DB    Metrics DB   Message Service
```

### 15.2 Example events

```json
{
  "event_id": "evt_001",
  "event_type": "document.ingested",
  "tenant_id": "tenant_123",
  "document_id": "doc_456",
  "version": 1,
  "occurred_at": "2026-12-30T10:00:00Z"
}
```

The tenant identifier must be derived from trusted application context, not blindly accepted from an untrusted event producer.

### 15.3 Event design principles

- Use stable event schemas.
- Include unique event identifiers.
- Make consumers idempotent.
- Support retries and dead-letter queues.
- Version event contracts.
- Avoid putting secrets or unnecessary personal data in events.
- Preserve correlation identifiers.
- Define ordering requirements explicitly.

### 15.4 Outbox pattern

When a business database update and event publication must remain consistent, use the transactional outbox pattern.

```text
                Business Request
                       |
                       v
                Database Transaction
                       |
              +--------+--------+
              |                 |
              v                 v
         Business Data      Outbox Record
                                |
                                v
                         Outbox Publisher
                                |
                                v
                            Event Bus
```

The publisher can retry event delivery without losing the original business transaction.

---

## 16. Command and Query Responsibility Segregation (CQRS)

CQRS separates operations that change data from operations that read data.

### 16.1 Why use CQRS in AI applications?

An AI assistant may need to:

- Read customer information.
- Search product catalogs.
- Summarize records.
- Create tickets.
- Update orders.

Reading data and modifying authoritative records have different security and reliability requirements.

### 16.2 Architecture

```text
                    User Request
                         |
                         v
                       Agent
                         |
              +----------+----------+
              |                     |
              v                     v
          Query Tools          Command Tools
              |                     |
              v                     v
          Read Model          Command Validation
              |                     |
              v                     v
          Read Database       Authorization
                                    |
                                    v
                              Write Database
                                    |
                                    v
                               Domain Event
```

### 16.3 Design rules

- Read tools should not mutate business state.
- Write tools should validate domain constraints.
- Commands should have explicit authorization.
- High-risk commands should require approval.
- The model should not construct arbitrary database queries with unrestricted privileges.

---

## 17. Saga Pattern for Long-Running Workflows

A saga coordinates a business process across multiple independent services.

### 17.1 Example: AI-assisted order processing

```text
              Create Order
                   |
                   v
             Reserve Inventory
                   |
                   v
              Process Payment
                   |
                   v
             Arrange Delivery
                   |
                   v
             Confirm Order
```

If payment fails after inventory reservation, a compensating action may release the reservation.

### 17.2 Saga components

| Component    | Responsibility                         |
| ------------ | -------------------------------------- |
| Orchestrator | Coordinates workflow steps             |
| Command      | Requests an operation                  |
| Participant  | Executes a service operation           |
| Event        | Reports an outcome                     |
| Compensation | Reverses or mitigates a completed step |
| Persistence  | Records workflow progress              |

### 17.3 Important considerations

- Compensating actions are not always perfect reversals.
- Every step needs a defined failure policy.
- Side effects must be idempotent.
- Workflow state must be durable.
- Human approval may interrupt the process.
- Recovery must be possible after application restarts.

LangGraph is suitable for implementing explicit stateful orchestration, but the business semantics of a saga must still be designed by the application.

---

## 18. Graph-Based Workflow Design

LangGraph provides low-level primitives for stateful, multi-step orchestration.

Use it when a workflow requires:

- Conditional transitions.
- Cycles.
- Durable execution.
- Checkpointing.
- Human approval.
- Parallel branches.
- Explicit state transitions.
- Complex recovery logic.

### 18.1 Example workflow

```text
               START
                 |
                 v
          Validate Request
                 |
                 v
          Retrieve Documents
                 |
                 v
           Evaluate Context
                 |
          +------+------+
          |             |
          v             v
       Sufficient    Insufficient
          |             |
          v             v
       Generate      Rewrite Query
          |             |
          |             v
          |          Retrieve Again
          |             |
          +------+------+
                 |
                 v
          Validate Answer
                 |
                 v
                END
```

### 18.2 Minimal LangGraph example

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class WorkflowState(TypedDict):
    question: str
    answer: str

def generate_answer(state: WorkflowState):
    response = model.invoke(state["question"])

    return {
        "answer": response.content
    }

builder = StateGraph(WorkflowState)

builder.add_node("generate", generate_answer)

builder.add_edge(START, "generate")
builder.add_edge("generate", END)

graph = builder.compile()

result = graph.invoke({
    "question": "Explain hybrid retrieval",
    "answer": "",
})
```

This example demonstrates a basic graph. Production workflows need explicit state validation, error handling, persistence configuration, and authorization.

### 18.3 Choosing between LCEL and LangGraph

| Requirement                         | Preferred approach |
| ----------------------------------- | ------------------ |
| Simple sequential processing        | LCEL               |
| Parallel independent operations     | LCEL               |
| Conditional Runnable routing        | LCEL               |
| Stateful multi-step workflow        | LangGraph          |
| Cycles and iterative execution      | LangGraph          |
| Human approval pauses               | LangGraph          |
| Durable execution                   | LangGraph          |
| Complex agent orchestration         | LangGraph          |
| Simple prompt-model-parser pipeline | LCEL               |

LangGraph can be used independently of LangChain. They are complementary, not inseparable.

---

## 19. Functional Core, Imperative Shell

This pattern separates pure business logic from operations involving external systems.

### 19.1 Functional core

Pure functions:

- Validate values.
- Calculate risk scores.
- Normalize input.
- Apply business rules.
- Transform data.
- Decide deterministic routing.

### 19.2 Imperative shell

External operations:

- Call models.
- Query vector databases.
- Execute tools.
- Write records.
- Publish events.
- Send notifications.

### 19.3 Example

```python
def calculate_discount(
    price: float,
    discount_percentage: float,
) -> float:
    if price < 0:
        raise ValueError("Price cannot be negative")

    if not 0 <= discount_percentage <= 100:
        raise ValueError("Invalid discount")

    return price * (1 - discount_percentage / 100)
```

The LLM may extract a requested discount, but the application must validate and calculate the actual result.

This improves determinism and makes business logic easier to test.

---

## 20. Context Object Pattern

Passing many unrelated parameters through every function creates brittle interfaces.

Use a typed context object for trusted execution metadata.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RequestContext:
    user_id: str
    tenant_id: str
    correlation_id: str
    roles: tuple[str, ...]
    locale: str
```

Example:

```python
def retrieve_knowledge(
    question: str,
    context: RequestContext,
):
    return repository.search(
        question,
        tenant_id=context.tenant_id,
    )
```

### 20.1 What belongs in context?

Appropriate:

- Authenticated user identifier.
- Tenant identifier.
- Correlation identifier.
- Authorized roles or claims.
- Locale.
- Request deadline.
- Policy version.

Avoid putting:

- Raw secrets.
- Long-lived access tokens.
- Entire database records.
- Unbounded conversation history.
- Unvalidated model-generated identity claims.

The context should be created or verified by trusted application infrastructure.

---

## 21. Configuration and Dependency Injection Pattern

Separate application configuration from source code.

### 21.1 Configuration categories

```text
Configuration
    |
    +-- Model Configuration
    |      |
    |      +-- Provider
    |      +-- Model ID
    |      +-- Timeout
    |
    +-- Retrieval Configuration
    |      |
    |      +-- Vector Store
    |      +-- Top K
    |      +-- Search Strategy
    |
    +-- Runtime Configuration
    |      |
    |      +-- Concurrency
    |      +-- Retry Limits
    |
    +-- Security Configuration
    |      |
    |      +-- Allowed Tools
    |      +-- Data Policies
    |
    +-- Observability Configuration
           |
           +-- Tracing
           +-- Metrics
```

### 21.2 Environment-based configuration

```python
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    model_name: str
    request_timeout: float
    retrieval_limit: int

def load_settings() -> Settings:
    return Settings(
        model_name=os.environ["MODEL_NAME"],
        request_timeout=float(
            os.getenv("REQUEST_TIMEOUT", "30")
        ),
        retrieval_limit=int(
            os.getenv("RETRIEVAL_LIMIT", "5")
        ),
    )
```

Validate configuration at startup.

Do not expose secrets in logs, traces, prompts, or exception messages.

---

## 22. Structured Output and Validation Pattern

Structured output improves interoperability between LLMs and application services.

### 22.1 Define an explicit schema

```python
from pydantic import BaseModel, Field

class TicketClassification(BaseModel):
    category: str
    priority: str
    confidence: float = Field(
        ge=0,
        le=1,
    )
    explanation: str
```

### 22.2 Use structured output

```python
structured_model = model.with_structured_output(
    TicketClassification
)

result = structured_model.invoke(
    "Classify: The application is unavailable for all users."
)
```

Provider and model support for structured output varies. Validate the returned object and handle unsupported schemas or provider failures.

### 22.3 Separate syntax validation from business validation

Syntax validation:

- Required fields.
- Correct types.
- Valid numeric ranges.
- Valid enumerations.

Business validation:

- User is allowed to create the ticket.
- Priority is permitted for the tenant.
- Category exists.
- The operation is valid in the current workflow state.

A valid Pydantic object is not automatically a valid business operation.

---

## 23. Tool Design Patterns

Tools are interfaces between model-driven decisions and application capabilities.

### 23.1 Single-responsibility tools

Prefer:

```text
search_customer
get_customer_orders
create_support_ticket
update_ticket_status
```

Avoid:

```text
manage_everything
```

Small tools are easier to authorize, test, audit, and maintain.

### 23.2 Tool contract

Every production tool should define:

- Name.
- Description.
- Input schema.
- Output schema.
- Authorization requirements.
- Timeout.
- Retry policy.
- Idempotency behavior.
- Side effects.
- Audit requirements.

### 23.3 Separate proposal from execution

For sensitive operations:

```text
LLM proposes action
        |
        v
Application validates parameters
        |
        v
Authorization check
        |
        v
Human approval if required
        |
        v
Tool executes action
        |
        v
Application verifies outcome
```

Never use a prompt instruction as the only restriction on tool access.

### 23.4 Keep tool outputs controlled

Do not return entire database rows or unrestricted API responses to the model.

Return only the minimum fields needed for the next reasoning step.

---

## 24. Prompt Versioning and Template Management

Prompts are application artifacts and should be managed like code.

### 24.1 Version prompts

Example:

```text
prompts/
├── support/
│   ├── classification/
│   │   ├── v1.txt
│   │   └── v2.txt
│   └── response/
│       ├── v1.txt
│       └── v2.txt
```

### 24.2 Prompt metadata

Track:

- Prompt identifier.
- Version.
- Owner.
- Intended task.
- Model compatibility.
- Input schema.
- Output schema.
- Evaluation results.
- Change history.

### 24.3 Prompt release workflow

```text
Draft
  |
  v
Unit Tests
  |
  v
Offline Evaluation
  |
  v
Security Evaluation
  |
  v
Staging
  |
  v
Canary Release
  |
  v
Production
  |
  v
Continuous Monitoring
```

### 24.4 Avoid prompt-only business logic

Prompts should explain the task and constrain model behavior. Deterministic application rules belong in code and policy systems.

---

## 25. Observability as a Cross-Cutting Pattern

Observability should be designed into the architecture rather than added after deployment.

### 25.1 Three pillars

| Pillar  | Purpose                 | Examples                              |
| ------- | ----------------------- | ------------------------------------- |
| Logs    | Discrete events         | Tool failure, validation error        |
| Metrics | Aggregated measurements | Latency, tokens, error rate           |
| Traces  | End-to-end execution    | Request to retrieval to model to tool |

### 25.2 Trace structure

```text
Request
  |
  +-- Input Validation
  |
  +-- Retrieval
  |     |
  |     +-- Vector Search
  |     +-- Keyword Search
  |
  +-- Model Call
  |
  +-- Tool Execution
  |
  +-- Output Validation
  |
  +-- Response
```

### 25.3 Useful metadata

- Correlation ID.
- Run ID.
- Workflow version.
- Prompt version.
- Model identifier.
- Provider.
- Tenant identifier in a privacy-safe form.
- Token usage.
- Latency.
- Tool name.
- Outcome.
- Error category.

Avoid logging sensitive prompt content, credentials, private records, or raw personal information without an approved data policy.

### 25.4 LangSmith

LangSmith can support tracing, evaluation, dataset management, and monitoring for LangChain applications.

It is an observability and evaluation platform, not a replacement for application security, infrastructure monitoring, or immutable audit records.

---

## 26. Testing Patterns for Complex LangChain Applications

Testing must cover individual components and complete application behavior.

### 26.1 Testing pyramid

```text
                  E2E Tests
                 /         \
                /           \
          Integration Tests
             /           \
            /             \
          Unit Tests
```

### 26.2 Unit tests

Test deterministic components:

- Input normalization.
- Prompt formatting.
- Business rules.
- Data transformations.
- Schema validation.
- Routing conditions.

### 26.3 Integration tests

Test interactions:

- Model adapter.
- Retriever and vector database.
- Tool and external service.
- Checkpointer and workflow.
- Structured output validation.

Use mocks or test services when external dependencies are not required.

### 26.4 Evaluation tests

LLM outputs are probabilistic, so exact string equality is often unsuitable.

Evaluate:

- Correctness.
- Relevance.
- Groundedness.
- Instruction adherence.
- Tool selection.
- Retrieval quality.
- Safety.
- Latency.
- Cost.

### 26.5 Regression testing

Maintain a fixed evaluation dataset.

```text
Evaluation Dataset
       |
       v
Run Current Version
       |
       v
Calculate Metrics
       |
       v
Compare Baseline
       |
       v
Accept or Reject Release
```

A prompt or model update should not be deployed solely because a few manually tested examples look better.

---

## 27. Security Patterns

Security must be enforced at application boundaries.

### 27.1 Zero-trust tool execution

Every tool call should be treated as an untrusted request.

Verify:

- Caller identity.
- Tenant scope.
- Resource ownership.
- Permission.
- Input schema.
- Business constraints.
- Execution risk.

### 27.2 Prompt injection defense

Potential sources:

- User input.
- Retrieved documents.
- Web pages.
- Tool output.
- Uploaded files.
- External messages.

Use layered controls:

1. Treat external content as untrusted data.
2. Separate instructions from retrieved content.
3. Restrict tool permissions.
4. Validate tool arguments.
5. Enforce authorization outside the model.
6. Restrict network egress.
7. Require approval for sensitive actions.
8. Log security-relevant events.

### 27.3 Tenant isolation

Enforce tenant isolation across:

- Database queries.
- Vector search.
- File storage.
- Conversation history.
- Checkpoints.
- Cache keys.
- Tool execution.
- Logs and exports.

A tenant identifier provided by the user or generated by the model must never override the authenticated tenant context.

### 27.4 Secrets management

Use a secrets manager or secure environment injection.

Never place API keys in:

- Prompts.
- Model-visible state.
- Source control.
- Client-side code.
- Trace metadata.
- Tool descriptions.

---

## 28. Performance and Cost Design Patterns

### 28.1 Cache at the correct layer

Potential caching layers:

| Layer                | Example                              |
| -------------------- | ------------------------------------ |
| Embedding cache      | Reuse embeddings                     |
| Retrieval cache      | Reuse authorized search results      |
| Model response cache | Reuse deterministic responses        |
| Application cache    | Reuse stable business data           |
| Configuration cache  | Reuse model and prompt configuration |

Cache keys must include all relevant dimensions, including tenant scope, authorization context, model version, and prompt version where applicable.

Do not cache private responses across users or tenants without a valid isolation design.

### 28.2 Reduce unnecessary model calls

- Use deterministic code for simple transformations.
- Avoid repeated classification.
- Use structured output when downstream parsing is required.
- Combine compatible operations where appropriate.
- Cache stable results.
- Route simple tasks to less expensive models.
- Avoid unnecessary agent loops.

### 28.3 Control context size

- Retrieve only relevant documents.
- Remove duplicate context.
- Compress long content carefully.
- Limit conversation history.
- Summarize older messages when appropriate.
- Keep tool outputs minimal.

### 28.4 Parallelize independent work

Parallelize independent retrieval, classification, or enrichment operations when provider rate limits and resource capacity permit.

Do not parallelize dependent state mutations without explicit coordination.

---

## 29. Advanced Architecture Decision Matrix

| Problem                     | Recommended pattern         | Reason                               |
| --------------------------- | --------------------------- | ------------------------------------ |
| Multiple model providers    | Strategy + Adapter          | Provider portability                 |
| Reusable pipelines          | Runnable composition        | Composability                        |
| Independent analysis tasks  | Parallel composition        | Lower latency                        |
| Conditional processing      | Branching and routing       | Explicit control flow                |
| Large document analysis     | Map-reduce                  | Distributed processing               |
| External data access        | Repository                  | Storage independence                 |
| Reusable component creation | Factory                     | Centralized configuration            |
| Cross-cutting concerns      | Decorator / Middleware      | Consistent behavior                  |
| Sensitive tool execution    | Authorization + HITL        | Controlled side effects              |
| Long-running workflows      | Durable graph orchestration | Recovery and persistence             |
| Distributed service updates | Saga                        | Coordinated operations               |
| Read/write separation       | CQRS                        | Different security and scaling needs |
| Background processing       | Event-driven architecture   | Loose coupling                       |
| High availability           | Circuit breaker + fallback  | Failure containment                  |
| Duplicate prevention        | Idempotency                 | Safe retries                         |
| Complex business rules      | Functional core             | Deterministic logic                  |
| Trusted execution metadata  | Context object              | Explicit context propagation         |
| Prompt governance           | Versioning + evaluation     | Controlled change                    |

---

## 30. Common Anti-Patterns

### 30.1 The giant chain

**Problem:** One enormous chain handles validation, retrieval, generation, tools, persistence, and business logic.

**Why it fails:**

- Difficult debugging.
- Tight coupling.
- Hard-to-isolate failures.
- Poor testability.

**Better:** Divide the application into components with explicit contracts.

### 30.2 Agent for every task

**Problem:** Using an agent for simple, predictable operations.

**Why it fails:**

- Additional model calls.
- Higher latency.
- Higher cost.
- Less deterministic behavior.

**Better:** Use ordinary Python functions or LCEL for predictable pipelines.

### 30.3 Prompt-based authorization

**Problem:** Asking the model not to access restricted resources.

**Why it fails:** Prompt instructions do not enforce access control.

**Better:** Enforce authorization in application services and data-access layers.

### 30.4 Unbounded agent loops

**Problem:** Allowing agents to execute indefinitely.

**Why it fails:**

- Runaway cost.
- Resource exhaustion.
- Repeated tool execution.
- Difficult incident recovery.

**Better:** Define iteration limits, deadlines, budgets, and explicit stop conditions.

### 30.5 Unstructured state

**Problem:** Passing arbitrary dictionaries throughout the application.

**Why it fails:**

- Unclear ownership.
- Runtime errors.
- Difficult migrations.
- Hidden dependencies.

**Better:** Use typed state schemas and explicit state transitions.

### 30.6 Direct provider coupling

**Problem:** Business services call provider-specific SDKs directly.

**Why it fails:** Provider migration changes application logic.

**Better:** Use LangChain model interfaces or application-level adapters.

### 30.7 Excessive abstraction

**Problem:** Building factories, managers, registries, and base classes for every small component.

**Why it fails:** The abstraction becomes more complicated than the operation.

**Better:** Introduce abstractions when they solve a real change, testing, or isolation problem.

### 30.8 Treating traces as audit records

**Problem:** Assuming model traces alone satisfy compliance requirements.

**Why it fails:** Traces may be sampled, redacted, retained differently, or inaccessible during incidents.

**Better:** Maintain a separate security and business audit system with defined integrity and retention controls.

### 30.9 Unbounded parallelism

**Problem:** Running every independent model call concurrently.

**Why it fails:**

- Provider throttling.
- Memory pressure.
- Queue overload.
- Cost spikes.

**Better:** Use bounded concurrency and workload-specific limits.

---

## 31. Recommended Enterprise Project Structure

A modular architecture can look like this:

```text
langchain-enterprise-app/
│
├── app/
│   ├── main.py
│   ├── config.py
│   │
│   ├── api/
│   │   ├── routes/
│   │   ├── middleware/
│   │   └── dependencies.py
│   │
│   ├── core/
│   │   ├── context.py
│   │   ├── exceptions.py
│   │   ├── logging.py
│   │   └── policies.py
│   │
│   ├── models/
│   │   ├── factory.py
│   │   ├── gateway.py
│   │   └── providers.py
│   │
│   ├── prompts/
│   │   ├── support/
│   │   ├── retrieval/
│   │   └── extraction/
│   │
│   ├── chains/
│   │   ├── classification.py
│   │   ├── summarization.py
│   │   └── extraction.py
│   │
│   ├── agents/
│   │   ├── support_agent.py
│   │   ├── tools.py
│   │   └── middleware.py
│   │
│   ├── workflows/
│   │   ├── support_graph.py
│   │   ├── approval_graph.py
│   │   └── ingestion_graph.py
│   │
│   ├── retrieval/
│   │   ├── retriever.py
│   │   ├── query_rewriting.py
│   │   ├── reranking.py
│   │   └── compression.py
│   │
│   ├── repositories/
│   │   ├── knowledge_repository.py
│   │   └── conversation_repository.py
│   │
│   ├── services/
│   │   ├── support_service.py
│   │   ├── document_service.py
│   │   └── approval_service.py
│   │
│   ├── observability/
│   │   ├── tracing.py
│   │   ├── metrics.py
│   │   └── audit.py
│   │
│   └── security/
│       ├── authentication.py
│       ├── authorization.py
│       ├── tenant_context.py
│       └── tool_policy.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── evaluation/
│   └── e2e/
│
├── scripts/
├── .env.example
├── requirements.txt
└── README.md
```

This is a reference layout, not a mandatory LangChain directory convention. Organize modules around business capabilities as the application grows.

---

## 32. Practical Design Exercise: Enterprise Support Assistant

### 32.1 Requirements

Build an enterprise support assistant that can:

1. Authenticate users.
2. Identify the tenant.
3. Retrieve tenant-authorized documentation.
4. Answer technical questions.
5. Search customer tickets.
6. Create support tickets.
7. Escalate sensitive actions for approval.
8. Maintain conversation history.
9. Record execution traces.
10. Enforce usage limits.

### 32.2 High-level architecture

```text
                  Web Application
                        |
                        v
                    API Gateway
                        |
                        v
              Authentication / RBAC
                        |
                        v
                 Request Context
                        |
                        v
                 Support Service
                        |
              +---------+---------+
              |                   |
              v                   v
         Knowledge RAG        Support Agent
              |                   |
              v                   v
        Tenant Retriever      Approved Tools
              |                   |
              v                   v
         Vector Store        Ticket Service
              |                   |
              +---------+---------+
                        |
                        v
                 Output Validation
                        |
                        v
                    Response

     Supporting systems:
     - Conversation and workflow persistence
     - Usage and quota management
     - Observability and audit
     - Policy and approval service
```

### 32.3 Implementation sequence

| Phase | Work                                  |
| ----- | ------------------------------------- |
| 1     | Define requirements and threat model  |
| 2     | Implement identity and tenant context |
| 3     | Create model gateway                  |
| 4     | Implement document ingestion          |
| 5     | Build tenant-aware retrieval          |
| 6     | Create deterministic RAG pipeline     |
| 7     | Add support tools                     |
| 8     | Add agent orchestration               |
| 9     | Add authorization and approval        |
| 10    | Add persistence and recovery          |
| 11    | Add tracing and audit                 |
| 12    | Build evaluation datasets             |
| 13    | Run load and security tests           |
| 14    | Deploy with controlled rollout        |

### 32.4 Acceptance criteria

- No cross-tenant document access.
- No tool execution without authorization.
- Sensitive operations require appropriate approval.
- Invalid model output is rejected or handled safely.
- Workflow execution has defined limits.
- Failed operations can be diagnosed.
- Cost and latency are measurable.
- Model or prompt changes can be evaluated before release.
- Duplicate side effects are prevented.
- Conversation and business data have distinct ownership.

---

## 33. Expert-Level Decision-Making

Before introducing a pattern, answer these questions:

### Architecture

- What responsibility is changing?
- Is the component independently deployable?
- Is a separate service justified?
- Does the abstraction reduce coupling?

### Orchestration

- Is the workflow deterministic?
- Does it require state?
- Can it be expressed as a simple Runnable?
- Does it need graph cycles or durable execution?
- Does a human need to approve an operation?

### Data

- Who owns the data?
- What is its authoritative source?
- Is it tenant-scoped?
- What are the retention and deletion rules?
- Is the retrieval result authorized?

### Reliability

- What happens if the model provider fails?
- Can a tool execute twice?
- Is there a timeout?
- Can a workflow resume?
- Is there a safe fallback?

### Security

- Who is the caller?
- What is the caller allowed to access?
- Can untrusted content influence tool execution?
- Are secrets exposed to the model?
- Are sensitive operations audited?

### Cost and performance

- Is the model call necessary?
- Can work be parallelized?
- Is concurrency bounded?
- Can retrieval be improved?
- Can a cheaper model satisfy the quality requirement?

---

## 34. Expert Interview Questions and Answers

### Q1. What is the difference between LCEL and LangGraph?

**Answer:** LCEL is a compositional interface for building Runnable pipelines. LangGraph is a stateful orchestration framework designed for workflows involving cycles, conditional transitions, persistence, and human interaction. Use LCEL for straightforward pipelines and LangGraph when workflow state and control flow become more complex.

### Q2. Why use dependency injection in LangChain applications?

**Answer:** Dependency injection separates component construction from component usage. It makes model providers, retrievers, repositories, and services replaceable and easier to test.

### Q3. What is the Strategy Pattern in an LLM application?

**Answer:** It allows different models or execution strategies to be selected behind a common interface based on task requirements, cost, latency, capability, or policy.

### Q4. What is the Adapter Pattern?

**Answer:** It translates provider-specific interfaces into a common application interface, reducing coupling to individual model providers.

### Q5. What is the Repository Pattern?

**Answer:** It abstracts data access behind a stable interface so application services do not depend directly on a particular database or vector store.

### Q6. Why should deterministic logic be separated from agentic logic?

**Answer:** Deterministic code is easier to validate, test, and audit. LLMs are valuable for language understanding and flexible reasoning, but they should not independently enforce critical business invariants.

### Q7. When should you use multi-agent architecture?

**Answer:** When distinct agents have genuinely different responsibilities, tool permissions, context boundaries, or execution requirements. Do not introduce multiple agents merely to make the architecture appear sophisticated.

### Q8. How do you prevent duplicate tool execution?

**Answer:** Use idempotency keys, durable operation records, transactional state changes, and explicit retry policies. The tool service should enforce idempotency independently of the agent.

### Q9. What is the circuit breaker pattern?

**Answer:** It temporarily blocks calls to an unhealthy dependency after failures exceed a threshold. It prevents repeated failures from consuming resources and allows controlled recovery testing.

### Q10. What is the bulkhead pattern?

**Answer:** It isolates resource pools or workloads so that exhaustion or failure in one area does not affect unrelated workloads.

### Q11. What is the Saga Pattern?

**Answer:** It coordinates a long-running transaction across multiple services using a sequence of operations and compensating actions when failures occur.

### Q12. What is CQRS?

**Answer:** Command Query Responsibility Segregation separates read operations from write operations. In AI systems, this is useful because retrieval and summarization have different requirements from actions that modify business records.

### Q13. How do you design secure agent tools?

**Answer:** Give each tool a narrow responsibility, validate its schema, enforce identity and authorization, limit permissions, use idempotency for side effects, and audit sensitive operations.

### Q14. How do you make an LLM workflow recoverable?

**Answer:** Persist workflow state, define checkpoints, use durable execution where appropriate, make external operations idempotent, and implement explicit recovery and timeout policies.

### Q15. How do you reduce model-provider lock-in?

**Answer:** Use LangChain's common model interfaces where supported, isolate provider-specific configuration, avoid relying unnecessarily on proprietary features, and maintain provider compatibility tests.

### Q16. Why is prompt versioning important?

**Answer:** Prompts affect model behavior and therefore application behavior. Versioning allows reproducibility, regression evaluation, controlled rollout, and rollback.

### Q17. What is the difference between observability and auditability?

**Answer:** Observability helps engineers understand system behavior and diagnose failures. Auditability provides reliable records of security-relevant and business-critical actions, including who initiated and authorized them.

### Q18. How should a RAG system enforce tenant isolation?

**Answer:** Derive tenant identity from authenticated context, enforce tenant filters at the data-access layer, isolate storage and caches, and test against cross-tenant access attempts.

### Q19. Why is a valid structured output not necessarily safe?

**Answer:** Schema validation checks structure and types. It does not prove that the requested action is authorized, factually correct, or valid under business rules.

### Q20. How do you choose between a chain, an agent, and a graph?

**Answer:** Use a chain for predictable composition, an agent when dynamic tool selection is useful, and a graph when explicit stateful orchestration, cycles, recovery, or human approval is required.

---

## 35. Hands-On Exercises

### Beginner-to-intermediate

1. Build a sequential Runnable pipeline.
2. Build a parallel classification pipeline.
3. Implement conditional routing.
4. Create a model factory.
5. Create a repository interface for document retrieval.

### Advanced

6. Implement a model adapter with two providers.
7. Add timing and structured logging.
8. Build a hybrid retrieval pipeline.
9. Implement a typed request context.
10. Add output validation using Pydantic.

### Expert

11. Build a LangGraph workflow with conditional edges.
12. Add durable state persistence.
13. Implement a human approval step.
14. Build an idempotent tool service.
15. Add a circuit breaker around an external dependency.
16. Implement a saga with compensating actions.
17. Separate read and write tools using CQRS.
18. Add tenant-aware retrieval and authorization.
19. Build prompt-version regression tests.
20. Add per-tenant cost and latency metrics.

---

## 36. Final Revision Checklist

### Architecture

- [ ] Separation of concerns
- [ ] Explicit component contracts
- [ ] Dependency injection
- [ ] Composition over inheritance
- [ ] Deterministic versus agentic boundaries
- [ ] Modular project structure

### Runnable composition

- [ ] Sequential composition
- [ ] Parallel composition
- [ ] Branching and routing
- [ ] Map-reduce
- [ ] RunnableLambda
- [ ] RunnableConfig and execution context

### Design patterns

- [ ] Strategy
- [ ] Adapter
- [ ] Factory
- [ ] Decorator
- [ ] Repository
- [ ] Middleware
- [ ] Functional core, imperative shell
- [ ] Context object

### Retrieval and state

- [ ] Query transformation
- [ ] Multi-query retrieval
- [ ] Hybrid retrieval
- [ ] Parent-child retrieval
- [ ] Contextual compression
- [ ] State ownership
- [ ] State versioning

### Orchestration

- [ ] LCEL versus LangGraph
- [ ] Deterministic workflows
- [ ] Agentic workflows
- [ ] Human-in-the-loop
- [ ] Durable execution
- [ ] Recovery and checkpointing

### Distributed systems

- [ ] Event-driven architecture
- [ ] Outbox pattern
- [ ] CQRS
- [ ] Saga
- [ ] Idempotency
- [ ] Circuit breaker
- [ ] Bulkhead
- [ ] Graceful degradation

### Enterprise engineering

- [ ] Tenant isolation
- [ ] Authorization boundaries
- [ ] Structured output validation
- [ ] Tool security
- [ ] Prompt versioning
- [ ] Observability
- [ ] Auditability
- [ ] Evaluation and regression testing
- [ ] Cost and performance controls

---

## 37. Key Takeaways

1. LangChain applications should be designed as modular software systems, not giant prompt chains.
2. Use Runnable composition for straightforward, reusable pipelines.
3. Use LangGraph when workflows require stateful orchestration, cycles, persistence, or human approval.
4. Use design patterns to solve concrete engineering problems, not to add unnecessary abstraction.
5. Keep deterministic business rules outside the model.
6. Treat model output, retrieved content, and tool arguments as untrusted.
7. Design tools around narrow responsibilities and enforce authorization independently.
8. Make distributed operations idempotent and recoverable.
9. Version prompts, models, schemas, and workflows.
10. Measure quality, reliability, latency, and cost continuously.

**Expert principle:** Build the smallest architecture that provides the required guarantees. Add agents, graphs, services, queues, and abstractions only when the problem genuinely requires them.

---

## 38. Official References

### LangChain

- [LangChain documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- [LangChain structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain Runnable interface](https://reference.langchain.com/python/langchain_core/runnables/)

### LangGraph

- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph functional API](https://docs.langchain.com/oss/python/langgraph/functional-api)

### LangSmith

- [LangSmith documentation](https://docs.langchain.com/langsmith/home)
- [Tracing](https://docs.langchain.com/langsmith/observability)
- [Evaluation](https://docs.langchain.com/langsmith/evaluation)

### Python engineering

- [Python typing](https://docs.python.org/3/library/typing.html)
- [Python dataclasses](https://docs.python.org/3/library/dataclasses.html)
- [Python asyncio](https://docs.python.org/3/library/asyncio.html)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)

---

**End of Chapter 31 — LangChain Expert Design Patterns**
