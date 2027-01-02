
# 27. LangChain Production Architecture

> **Objective:** Design, build, deploy, scale, secure, and operate reliable LangChain applications in production. This chapter covers system architecture, API integration, orchestration, model gateways, RAG services, state management, resilience, observability, performance, deployment, and operational practices.

---

## Table of Contents

1. Production AI Application Fundamentals
2. Production Architecture Principles
3. Reference Architecture
4. Request Lifecycle
5. Application Layer and Service Boundaries
6. LangChain Agent Integration
7. LangGraph Orchestration in Production
8. FastAPI Integration
9. Asynchronous Execution
10. Streaming Architecture
11. RAG Service Architecture
12. Model Gateway and Provider Abstraction
13. Model Routing and Fallback
14. State, Conversation, and Memory Management
15. Background Jobs and Queue Architecture
16. Reliability and Fault Tolerance
17. Retries, Timeouts, and Circuit Breakers
18. Rate Limiting and Resource Budgets
19. Caching Architecture
20. Authentication and Authorization
21. Multi-Tenant Architecture
22. Data Management and Persistence
23. Security and Governance
24. Scalability and Concurrency
25. Performance and Cost Optimization
26. Observability and Monitoring
27. Deployment Architecture
28. Docker and Containerization
29. Kubernetes Deployment Considerations
30. CI/CD and Release Engineering
31. Production Testing Strategy
32. Failure Scenarios and Recovery
33. Reference Project Structure
34. Production Implementation Example
35. Architecture Patterns
36. Common Production Mistakes
37. Production Readiness Checklist
38. Interview Questions and Answers
39. Practical Engineering Exercises
40. Final Revision Checklist
41. Official References

---

# 1. Production AI Application Fundamentals

A prototype demonstrates that an LLM can perform a task. A production system demonstrates that the task can be performed reliably, securely, economically, and repeatedly under real-world conditions.

A production LangChain application must handle:

- Concurrent users and requests.
- Model-provider outages and rate limits.
- Long-running agent executions.
- Invalid or incomplete model responses.
- Tool failures and external API errors.
- Conversation persistence.
- Retrieval quality and data isolation.
- Authentication and authorization.
- Token and infrastructure costs.
- Monitoring, debugging, and incident recovery.
- Version changes in models, prompts, integrations, and application code.

## 1.1 Prototype versus production

| Area       | Prototype              | Production                                      |
| ---------- | ---------------------- | ----------------------------------------------- |
| Model      | Direct model call      | Model gateway and controlled configuration      |
| API        | Simple script          | Authenticated API service                       |
| State      | In-memory variables    | Durable database or checkpoint storage          |
| RAG        | Basic vector search    | Evaluated, filtered, tenant-aware retrieval     |
| Tools      | Direct function calls  | Authorized, validated, observable tool services |
| Errors     | Print exception        | Classified errors and recovery strategy         |
| Retries    | None or ad hoc         | Bounded retries with backoff                    |
| Security   | API key in environment | Secret management and access control            |
| Cost       | Not measured           | Token, model, and infrastructure budgets        |
| Monitoring | Console output         | Traces, metrics, logs, and alerts               |
| Deployment | Local machine          | Reproducible deployment infrastructure          |

## 1.2 Production quality attributes

A production AI system should be evaluated across several dimensions.

| Attribute       | Meaning                                            |
| --------------- | -------------------------------------------------- |
| Availability    | System remains accessible when components fail     |
| Reliability     | Requests produce predictable outcomes              |
| Scalability     | System handles increasing workload                 |
| Maintainability | Components can be modified independently           |
| Security        | Data, users, tools, and credentials are protected  |
| Observability   | Internal execution can be inspected                |
| Performance     | Latency remains within acceptable limits           |
| Cost efficiency | Resource consumption stays within budget           |
| Recoverability  | Failed operations can be resumed or safely retried |
| Correctness     | Outputs satisfy application requirements           |

---

# 2. Production Architecture Principles

## 2.1 Separate application logic from model logic

Do not place every responsibility inside a single agent function.

Separate:

- Business rules.
- Model configuration.
- Prompt construction.
- Retrieval.
- Tool execution.
- Authorization.
- Persistence.
- API handling.
- Observability.

The LLM should not become the source of truth for business authorization, payment status, user identity, or database permissions.

## 2.2 Prefer deterministic logic where possible

Use ordinary application code for deterministic operations.

Examples:

- Checking user permissions.
- Validating request schemas.
- Calculating prices.
- Enforcing transaction limits.
- Checking account ownership.
- Validating retrieved document access.
- Confirming payment state.

Use LLM reasoning for tasks where language understanding, synthesis, classification, or flexible interpretation provides value.

## 2.3 Apply bounded autonomy

An agent should have explicit limits.

Control:

- Maximum model calls.
- Maximum tool calls.
- Maximum execution duration.
- Maximum token consumption.
- Maximum tool output size.
- Maximum retrieval results.
- Maximum retry count.
- Maximum recursion depth.

An agent that can call tools indefinitely is not a production-ready service.

## 2.4 Make side effects explicit

Side effects include:

- Sending an email.
- Updating a database record.
- Creating an order.
- Transferring money.
- Publishing a notification.
- Modifying a user's account.

For important operations, use authorization checks, idempotency keys, transaction boundaries, and human approval where appropriate.

---

# 3. Reference Architecture

A scalable LangChain application should separate client access, application services, orchestration, model integrations, and infrastructure.

## 3.1 High-level architecture

```text
                         CLIENTS
                            |
                  Web / Mobile / Internal
                            |
                            v
                  API Gateway / Load Balancer
                            |
                            v
                 Authentication and Authorization
                            |
                            v
                     FastAPI Application
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
        Chat Service    RAG Service    Workflow Service
             |              |              |
             +--------------+--------------+
                            |
                            v
                  LangChain / LangGraph
                            |
           +----------------+----------------+
           |                |                |
           v                v                v
      Model Gateway     Tool Services    Retrieval Layer
           |                |                |
           v                v                v
      LLM Providers     External APIs    Vector Database
           |                |                |
           +----------------+----------------+
                            |
                            v
                     Persistence Layer
                            |
          +-----------------+-----------------+
          |                 |                 |
          v                 v                 v
      PostgreSQL          Redis          Object Storage
          |
          v
    Checkpoint Storage

        Observability:
    Logs / Metrics / Traces / Evaluations
```

## 3.2 Responsibilities by layer

| Layer             | Responsibilities                                |
| ----------------- | ----------------------------------------------- |
| Client            | User interface and request submission           |
| API gateway       | Routing, request limits, TLS termination        |
| Authentication    | Identity verification                           |
| Authorization     | Permission enforcement                          |
| API service       | Input validation and response formatting        |
| Business services | Application-specific rules                      |
| LangChain         | Model, prompt, tool, and retrieval abstractions |
| LangGraph         | Stateful workflow orchestration                 |
| Model gateway     | Provider selection and model policy             |
| Tool services     | Controlled external operations                  |
| Retrieval layer   | Search and context construction                 |
| Database          | Persistent application data                     |
| Redis             | Cache, distributed coordination, rate limits    |
| Object storage    | Documents and large binary assets               |
| Observability     | Tracing, metrics, logs, and evaluations         |

## 3.3 Architecture boundaries

A useful rule:

- The API layer should not contain complex agent reasoning.
- The agent should not own application authentication.
- The model should not directly access unrestricted databases.
- The vector database should not be treated as an authorization system.
- The tool should not trust arguments generated by the model.
- The database should remain the source of truth for application state.

---

# 4. Request Lifecycle

Understanding the complete request lifecycle helps identify latency, security, and failure boundaries.

## 4.1 Synchronous request lifecycle

```text
1. Client sends request
       |
2. API gateway receives request
       |
3. Authenticate user
       |
4. Validate request
       |
5. Apply rate limits and budgets
       |
6. Load authorized conversation state
       |
7. Execute business logic
       |
8. Invoke LangChain agent or workflow
       |
9. Retrieve context if required
       |
10. Call model and tools
       |
11. Validate final output
       |
12. Persist result and metadata
       |
13. Return response
```

## 4.2 Request correlation

Every request should have a correlation identifier.

Example:

```python
import uuid

request_id = str(uuid.uuid4())
```

Pass this identifier through:

- API logs.
- Agent metadata.
- Tool requests.
- Database operations.
- Background jobs.
- Trace metadata.

A correlation ID helps connect events from different services without relying on timestamps alone.

## 4.3 Request metadata

Useful metadata includes:

```python
metadata = {
    "request_id": request_id,
    "user_id": user_id,
    "tenant_id": tenant_id,
    "conversation_id": conversation_id,
    "environment": "production",
}
```

Avoid putting passwords, API keys, authentication tokens, or unnecessary personal data into traces and logs.

---

# 5. Application Layer and Service Boundaries

A production application should separate domain services from LangChain-specific implementation.

## 5.1 Recommended services

### Chat service

Responsible for:

- Conversation lifecycle.
- Message validation.
- Conversation ownership.
- Agent invocation.
- Response persistence.

### Retrieval service

Responsible for:

- Document retrieval.
- Metadata filtering.
- Access-control filtering.
- Reranking.
- Context construction.

### Model service

Responsible for:

- Model initialization.
- Provider configuration.
- Model selection.
- Timeouts.
- Fallback policies.

### Tool service

Responsible for:

- External API integration.
- Input validation.
- Authorization.
- Idempotency.
- Error normalization.

### Workflow service

Responsible for:

- Multi-step orchestration.
- Approval workflows.
- Long-running jobs.
- Checkpointing.
- Resume behavior.

## 5.2 Dependency injection

Avoid creating a new model client for every request.

Prefer application-scoped dependencies that are initialized during application startup and safely reused according to the provider client's concurrency guarantees.

Example:

```python
from functools import lru_cache
from langchain_openai import ChatOpenAI


@lru_cache
def get_chat_model():
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        timeout=30,
        max_retries=2,
    )
```

The model name is an example. Choose a currently available provider model and pin the corresponding integration package version.

For applications that require dynamic configuration, use an explicit service container or application lifespan initialization rather than relying on global mutable state.

---

# 6. LangChain Agent Integration

LangChain v1 provides `create_agent` as a higher-level interface for building agents.

An agent can combine:

- Chat models.
- Tools.
- System instructions.
- Middleware.
- Structured responses.
- Tool execution.
- State management.

## 6.1 Basic agent service

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool


@tool
def get_order_status(order_id: str) -> str:
    """Return the status of an authorized order."""
    # Replace with a real service call.
    return f"Order {order_id} is being processed."


model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    timeout=30,
    max_retries=2,
)

agent = create_agent(
    model=model,
    tools=[get_order_status],
    system_prompt=(
        "You are a customer support assistant. "
        "Use authorized tools when necessary. "
        "Do not invent order information."
    ),
)
```

This example illustrates agent construction, not a complete authorization implementation.

The `get_order_status` tool must independently verify that the authenticated user owns or can access the requested order.

## 6.2 Invoke the agent

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What is the status of order ORD-1001?",
            }
        ]
    },
    config={
        "recursion_limit": 10,
        "metadata": {
            "request_id": "req-123",
        },
        "tags": ["production", "customer-support"],
    },
)
```

The recursion limit is a safety boundary, not a replacement for tool-call and model-call budgets.

## 6.3 Middleware for production behavior

Middleware can introduce:

- Model retries.
- Tool retries.
- Model fallbacks.
- Rate limits.
- PII detection.
- Human approval.
- Call limits.
- Logging and analytics.

Example:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)

agent = create_agent(
    model=model,
    tools=[get_order_status],
    middleware=[
        ModelCallLimitMiddleware(
            run_limit=5,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            run_limit=8,
            exit_behavior="end",
        ),
    ],
)
```

Verify middleware constructor options against the installed LangChain version. Middleware behavior and available parameters can change between releases.

**Production principle:** Middleware controls agent execution. It does not replace authorization, network-level rate limiting, database constraints, or service-level budgets.

---

# 7. LangGraph Orchestration in Production

LangGraph is useful when a production workflow needs explicit control over state and execution.

Use it for:

- Multi-step workflows.
- Long-running agents.
- Human approval.
- Durable execution.
- Conditional routing.
- Parallel execution.
- Recovery and resume.
- Complex state transitions.

LangChain agents use LangGraph as their underlying runtime, but LangGraph can also be used independently of LangChain.

## 7.1 Choosing the orchestration level

| Requirement                  | Recommended approach        |
| ---------------------------- | --------------------------- |
| Simple model call            | Chat model                  |
| Prompt and model pipeline    | Runnable / LCEL             |
| Standard tool-using agent    | `create_agent`            |
| Explicit branching and loops | LangGraph                   |
| Stateful workflow            | LangGraph with checkpointer |
| Human approval and resume    | LangGraph interrupts        |
| Multiple coordinated agents  | LangGraph orchestration     |

## 7.2 Production workflow example

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class WorkflowState(TypedDict):
    question: str
    category: str
    answer: str


def classify(state: WorkflowState):
    question = state["question"].lower()

    if "refund" in question:
        category = "billing"
    else:
        category = "general"

    return {"category": category}


def handle_billing(state: WorkflowState):
    return {
        "answer": "Your billing request has been routed for review."
    }


def handle_general(state: WorkflowState):
    return {
        "answer": "Please provide additional details about your request."
    }


def route(state: WorkflowState):
    if state["category"] == "billing":
        return "billing"

    return "general"


builder = StateGraph(WorkflowState)

builder.add_node("classify", classify)
builder.add_node("billing", handle_billing)
builder.add_node("general", handle_general)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route,
    {
        "billing": "billing",
        "general": "general",
    },
)

builder.add_edge("billing", END)
builder.add_edge("general", END)

workflow = builder.compile()

result = workflow.invoke(
    {
        "question": "I need a refund for my order.",
        "category": "",
        "answer": "",
    }
)
```

The example uses deterministic classification to demonstrate graph structure. A production workflow may use a validated model-based classifier where appropriate.

## 7.3 Durable execution

For long-running workflows, use a checkpointer.

A checkpointer persists graph state at execution boundaries so a workflow can resume after interruption or failure.

Development example:

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

workflow = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "conversation-123",
    }
}

result = workflow.invoke(
    {
        "question": "I need a refund.",
        "category": "",
        "answer": "",
    },
    config=config,
)
```

`InMemorySaver` is for local development and testing. It does not provide durable persistence across process restarts or independent application instances.

For production, select a supported persistent checkpointer, such as a PostgreSQL-backed implementation, and plan database migrations, retention, backup, and access control.

## 7.4 Checkpointer versus application database

| Component            | Purpose                                           |
| -------------------- | ------------------------------------------------- |
| Application database | Users, orders, permissions, business records      |
| Checkpointer         | Workflow execution state                          |
| Long-term store      | Cross-thread application memory or stored context |
| Redis                | Cache, rate limits, ephemeral coordination        |
| Object storage       | Documents and large binary objects                |

Do not use graph checkpoints as the only source of truth for financial or business transactions.

---

# 8. FastAPI Integration

FastAPI is a common choice for exposing LangChain functionality through HTTP APIs.

## 8.1 API responsibilities

The API should:

1. Authenticate the caller.
2. Validate request data.
3. Verify conversation ownership.
4. Enforce quotas.
5. Invoke the application service.
6. Normalize errors.
7. Return a stable response schema.

## 8.2 Request and response schemas

```python
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    conversation_id: str
    message: str = Field(
        min_length=1,
        max_length=8000,
    )


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    request_id: str
```

Do not accept a client-supplied `user_id` as proof of identity. Derive identity from verified authentication credentials.

## 8.3 FastAPI application

```python
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI


class ChatRequest(BaseModel):
    conversation_id: str
    message: str = Field(min_length=1, max_length=8000)


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        timeout=30,
        max_retries=2,
    )

    app.state.agent = create_agent(
        model=model,
        tools=[],
        system_prompt="You are a helpful assistant.",
    )

    yield

    # Close explicitly managed external resources here.


app = FastAPI(lifespan=lifespan)


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    request_id = str(uuid4())

    try:
        result = await app.state.agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": request.message,
                    }
                ]
            },
            config={
                "recursion_limit": 10,
                "metadata": {
                    "request_id": request_id,
                },
            },
        )

        messages = result["messages"]
        answer = messages[-1].content

        if not isinstance(answer, str):
            answer = str(answer)

        return ChatResponse(
            conversation_id=request.conversation_id,
            answer=answer,
            request_id=request_id,
        )

    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="The AI service timed out.",
        )

    except Exception:
        # Log the exception internally with request_id.
        # Do not expose provider errors, credentials, or stack traces.
        raise HTTPException(
            status_code=500,
            detail="The AI service could not process the request.",
        )
```

This is a minimal API example. A real service must add authentication, conversation ownership checks, persistent history, request quotas, structured error handling, and observability.

## 8.4 Important async considerations

Use `ainvoke()` for asynchronous invocation.

Do not call a blocking `invoke()` directly inside an asynchronous endpoint when it performs blocking network I/O. It can block the event loop.

Also remember:

- Async functions do not automatically make every dependency asynchronous.
- Database drivers and external clients must support the intended concurrency model.
- CPU-heavy processing may require a worker process.
- Synchronous libraries may need controlled thread-pool execution.
- Do not create unbounded background tasks inside request handlers.

---

# 9. Asynchronous Execution

Async execution is important when an application handles many concurrent requests that spend time waiting for external services.

## 9.1 Invocation methods

| Method        | Usage                        |
| ------------- | ---------------------------- |
| `invoke()`  | Synchronous execution        |
| `ainvoke()` | Asynchronous execution       |
| `batch()`   | Batch execution              |
| `abatch()`  | Asynchronous batch execution |
| `stream()`  | Synchronous streaming        |
| `astream()` | Asynchronous streaming       |

Check the capabilities of each integration and Runnable. Not every third-party component provides equivalent native async behavior.

## 9.2 Parallel execution

Independent operations can run concurrently.

```python
import asyncio


async def execute_parallel(retriever, query):
    results = await asyncio.gather(
        retriever.ainvoke(query),
        retriever.ainvoke(query),
    )

    return results
```

This is only a concurrency illustration. In a real workflow, the two tasks should perform distinct useful operations, such as independent retrieval queries.

## 9.3 Concurrency controls

Unbounded parallel execution can overload:

- Model providers.
- Database connection pools.
- Vector databases.
- External APIs.
- Worker processes.

Use bounded concurrency:

```python
import asyncio

semaphore = asyncio.Semaphore(10)


async def bounded_operation(operation, *args):
    async with semaphore:
        return await operation(*args)
```

For distributed applications, a process-local semaphore is not a global concurrency limit. Use distributed coordination or provider quotas when a limit must apply across replicas.

---

# 10. Streaming Architecture

Streaming improves perceived latency by delivering partial output before the complete response is available.

## 10.1 Streaming flow

```text
Client
  |
  v
FastAPI Streaming Endpoint
  |
  v
LangChain / LangGraph
  |
  v
Model Provider
  |
  v
Token / Event Stream
  |
  v
API Serialization
  |
  v
Client Rendering
```

## 10.2 LangChain token streaming

```python
async def generate_tokens(agent, message: str):
    async for message_chunk, metadata in agent.astream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": message,
                }
            ]
        },
        stream_mode="messages",
    ):
        if message_chunk.content:
            yield message_chunk.content
```

Streaming events can include more than user-facing text. Production code should inspect the event metadata and handle tool events, non-text content, and intermediate model messages appropriately.

## 10.3 FastAPI streaming response

```python
from fastapi.responses import StreamingResponse


@app.post("/api/v1/chat/stream")
async def chat_stream(request: ChatRequest):
    async def event_generator():
        async for chunk in generate_tokens(
            app.state.agent,
            request.message,
        ):
            # Production code should use a proper SSE serializer
            # and escape event data correctly.
            yield f"data: {chunk}\n\n"

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
```

For production Server-Sent Events:

- Use a proper event serializer.
- Escape newline and special data correctly.
- Handle client disconnects.
- Set heartbeat behavior.
- Define error events.
- Define a completion event.
- Avoid proxy buffering.
- Apply authentication and quotas.
- Decide how partial responses are persisted.

## 10.4 Streaming versus complete response

| Requirement              | Approach                       |
| ------------------------ | ------------------------------ |
| Simple request-response  | `ainvoke()`                  |
| Immediate partial output | `astream()`                  |
| Agent state updates      | LangGraph update streaming     |
| Token-level output       | Message streaming              |
| Long-running task        | Background job plus status API |
| Human approval           | Interrupt and resume workflow  |

---

# 11. RAG Service Architecture

A production RAG system is not simply a vector database connected to an LLM.

It requires a controlled ingestion pipeline and a retrieval pipeline.

## 11.1 Ingestion architecture

```text
Documents
    |
    v
Upload API
    |
    v
File Validation
    |
    v
Object Storage
    |
    v
Ingestion Queue
    |
    v
Document Extraction
    |
    v
Normalization
    |
    v
Chunking
    |
    v
Embedding Generation
    |
    v
Vector Database
    |
    v
Metadata and Access Control
```

## 11.2 Query architecture

```text
User Query
    |
    v
Authentication
    |
    v
Query Validation
    |
    v
Query Transformation
    |
    v
Tenant and Permission Filters
    |
    v
Hybrid / Vector Retrieval
    |
    v
Reranking
    |
    v
Context Construction
    |
    v
LLM Generation
    |
    v
Grounding and Output Validation
    |
    v
Response with Citations
```

## 11.3 Production RAG requirements

- Document versioning.
- Duplicate detection.
- Ingestion status tracking.
- Chunking strategy evaluation.
- Embedding model version tracking.
- Metadata filtering.
- Tenant isolation.
- Retrieval evaluation.
- Reranking.
- Citation validation.
- Deletion propagation.
- Re-indexing workflows.
- Document access control.

## 11.4 Example retrieval service

```python
from langchain_core.prompts import ChatPromptTemplate


rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Answer using only the supplied context.
            If the context does not contain the answer,
            clearly state that the information is unavailable.
            """,
        ),
        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}
            """,
        ),
    ]
)


async def answer_question(
    retriever,
    model,
    question: str,
):
    documents = await retriever.ainvoke(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    chain = rag_prompt | model

    response = await chain.ainvoke(
        {
            "context": context,
            "question": question,
        }
    )

    return {
        "answer": response.content,
        "sources": [
            document.metadata
            for document in documents
        ],
    }
```

This is a basic retrieval-and-generation example. A production implementation must enforce access filters before returning documents, limit context size, validate source identifiers, and evaluate answer grounding.

## 11.5 Keep ingestion separate from query execution

Document ingestion can be expensive and slow. Do not make users wait for an entire indexing pipeline inside a normal chat request.

Use a background job:

```text
POST /documents
      |
      v
Validate and store file
      |
      v
Create ingestion job
      |
      v
Return job_id
      |
      v
Worker processes document
      |
      v
Update ingestion status
```

The query API should retrieve only documents that are ready and authorized for the requesting user.

---

# 12. Model Gateway and Provider Abstraction

A model gateway centralizes model access and policy.

It may provide:

- Provider configuration.
- Model selection.
- Credentials.
- Request timeouts.
- Retry policy.
- Rate limits.
- Token accounting.
- Fallback logic.
- Audit metadata.
- Provider-specific request normalization.

## 12.1 Why use a model gateway?

Without a gateway, provider configuration becomes scattered throughout the application.

```text
Chat Service ----------> Provider A
RAG Service -----------> Provider A
Agent Service ---------> Provider B
Classification Service -> Provider A
```

With a gateway:

```text
Chat Service ---------+
RAG Service ----------+----> Model Gateway ----> Provider A
Agent Service --------+                      +-> Provider B
Classification -------+                      +-> Provider C
```

## 12.2 Centralized model initialization

```python
from langchain_openai import ChatOpenAI


def create_primary_model():
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        timeout=30,
        max_retries=2,
    )
```

For multiple providers, create explicit adapters and define a common application-level contract.

Do not assume all providers support the same:

- Tool-calling behavior.
- Structured output.
- Multimodal input.
- Token accounting.
- Streaming semantics.
- Context window.
- Retry behavior.

Provider abstractions reduce coupling but do not eliminate provider differences.

## 12.3 Model configuration

Keep configuration separate from business logic.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_name: str = "gpt-4.1-mini"
    model_timeout_seconds: int = 30
    model_max_retries: int = 2

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
```

Never commit production API keys to source control.

---

# 13. Model Routing and Fallback

Different tasks have different model requirements.

Examples:

| Task                  | Possible model profile               |
| --------------------- | ------------------------------------ |
| Simple classification | Low latency and low cost             |
| Summarization         | Efficient text model                 |
| Complex reasoning     | Strong reasoning model               |
| Embeddings            | Dedicated embedding model            |
| Reranking             | Dedicated reranking model            |
| Multimodal processing | Model with required modality support |

## 13.1 Routing strategy

```text
Incoming Request
       |
       v
Task Classification
       |
       +------------------+
       |                  |
       v                  v
Simple Task         Complex Task
       |                  |
       v                  v
Small Model          Strong Model
       |                  |
       +--------+---------+
                |
                v
          Output Validation
```

## 13.2 Fallback strategy

A fallback model can help when the primary provider is unavailable.

Conceptually:

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

primary = ChatOpenAI(
    model="gpt-4.1-mini",
    timeout=20,
)

fallback = ChatAnthropic(
    model="claude-sonnet-5-6"  # Verify provider model availability before deployment,
    timeout=20,
)

resilient_model = primary.with_fallbacks(
    [fallback]
)
```

Confirm model availability and the exact integration package versions before using the example.

Fallbacks require compatibility testing. A fallback provider may differ in tool calling, structured output, context limits, or response behavior.

Do not fallback automatically for every error. Authentication errors, invalid input, and policy refusals usually require different handling from temporary provider outages.

---

# 14. State, Conversation, and Memory Management

Conversation history is application data. It should be designed and managed deliberately.

## 14.1 Separate conversation concepts

| Concept          | Purpose                                       |
| ---------------- | --------------------------------------------- |
| User             | Authenticated identity                        |
| Conversation     | User-facing chat session                      |
| Message          | Individual user or assistant message          |
| Thread           | Workflow execution identity                   |
| Checkpoint       | Persisted workflow state                      |
| Long-term memory | Selected information retained across sessions |

A conversation ID and a LangGraph `thread_id` may be related, but they are not automatically interchangeable.

## 14.2 Recommended persistence model

```text
users
  └── id

conversations
  ├── id
  ├── user_id
  ├── tenant_id
  ├── title
  └── created_at

messages
  ├── id
  ├── conversation_id
  ├── role
  ├── content
  └── created_at

workflow_runs
  ├── id
  ├── conversation_id
  ├── status
  └── created_at
```

## 14.3 Do not trust client-supplied thread identifiers

A user should only access threads that belong to them or that their organization explicitly permits them to access.

Before invoking a stateful graph:

1. Authenticate the user.
2. Load the conversation from the database.
3. Verify ownership or access permission.
4. Resolve the internal thread identifier.
5. Invoke the graph.
6. Persist the result.

## 14.4 Conversation context management

Long conversations can exceed model context limits.

Use:

- Message trimming.
- Summarization.
- Relevant-history retrieval.
- Token budgets.
- Context-window-aware model selection.

Do not assume that retaining every previous message is always beneficial.

---

# 15. Background Jobs and Queue Architecture

Use a queue when work is long-running, expensive, or does not need to complete within the HTTP request lifecycle.

Examples:

- Document ingestion.
- Large-scale embedding generation.
- Batch evaluation.
- Report generation.
- Long-running research workflows.
- Multi-stage data processing.
- Scheduled summarization.

## 15.1 Architecture

```text
                 FastAPI
                    |
                    v
               Job Creation
                    |
                    v
                Redis / Queue
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Worker 1  Worker 2  Worker 3
          |         |         |
          +---------+---------+
                    |
                    v
             Database / Storage
                    |
                    v
              Status API
```

## 15.2 Job lifecycle

```text
QUEUED
   |
   v
RUNNING
   |
   +------> COMPLETED
   |
   +------> FAILED
   |
   +------> RETRYING
   |
   +------> CANCELLED
```

## 15.3 Job record

```python
job = {
    "job_id": "job-123",
    "tenant_id": "tenant-456",
    "status": "queued",
    "attempt": 0,
    "created_at": "2026-12-30T10:00:00Z",
}
```

This is an illustrative data structure. Use a database schema with validated types and proper timestamp handling in the application.

## 15.4 Queue design principles

- Use durable queues for important work.
- Make workers idempotent.
- Set maximum attempts.
- Use dead-letter handling.
- Track job status.
- Support cancellation where possible.
- Apply worker concurrency limits.
- Avoid placing large document contents directly in queue messages.
- Store large payloads in object storage and pass references.
- Secure job payloads and tenant metadata.

A queue normally provides at-least-once delivery semantics unless a specific system guarantees otherwise. Design operations to tolerate duplicate delivery.

---

# 16. Reliability and Fault Tolerance

A production AI application depends on several external systems.

```text
Application
    |
    +---- Model Provider
    |
    +---- Database
    |
    +---- Vector Database
    |
    +---- Redis
    |
    +---- External Tools
    |
    +---- Object Storage
```

Any dependency can fail independently.

## 16.1 Failure categories

| Failure             | Example                   | Strategy                     |
| ------------------- | ------------------------- | ---------------------------- |
| Transient network   | Connection reset          | Bounded retry                |
| Provider throttling | HTTP 429                  | Backoff and quota management |
| Provider outage     | HTTP 5xx                  | Fallback or graceful failure |
| Invalid input       | Schema validation failure | Reject or repair safely      |
| Tool failure        | External API unavailable  | Tool-specific recovery       |
| Database outage     | Connection failure        | Fail fast and recover        |
| Retrieval failure   | Vector DB unavailable     | Defined degraded behavior    |
| Timeout             | Model response too slow   | Deadline and cancellation    |
| Worker crash        | Process terminated        | Durable queue and retry      |

## 16.2 Graceful degradation

A service should define what it can still do when a dependency is unavailable.

Examples:

- If semantic search is unavailable, return a clear retrieval-unavailable error rather than inventing citations.
- If an optional analytics service fails, continue the primary request.
- If a fallback model is available and compatible, route eligible requests to it.
- If authorization data cannot be verified, deny sensitive operations.

Graceful degradation must not weaken security or data correctness.

---

# 17. Retries, Timeouts, and Circuit Breakers

## 17.1 Retry only transient failures

Suitable retry candidates:

- Temporary network errors.
- Rate limits.
- Some server errors.
- Temporary service unavailability.

Usually unsuitable:

- Invalid credentials.
- Invalid request schema.
- Permission denied.
- Unsupported model.
- Policy refusal.
- Permanent business-rule failure.

## 17.2 Exponential backoff

A common retry delay is:

\[
d_n = \min(d_{\max}, d_0 \times 2^n) + J
\]

Where:

- \(d_0\) = initial delay.
- \(n\) = retry number.
- \(d_{\max}\) = maximum delay.
- \(J\) = random jitter.

Jitter reduces synchronized retries across many application instances.

## 17.3 Retry multiplication

A frequent production mistake is configuring retries at several layers without considering their combined effect.

Suppose:

- HTTP client retries 3 times.
- Model integration retries 3 times.
- Application retries 3 times.

The maximum downstream attempts can multiply rather than add.

Calculate the total retry budget and establish one clear owner for each retry boundary.

## 17.4 Timeouts

Use timeouts at multiple levels:

| Layer         | Timeout                  |
| ------------- | ------------------------ |
| API gateway   | Overall request deadline |
| API endpoint  | Request execution budget |
| Model client  | Provider request timeout |
| Database      | Query timeout            |
| External tool | Tool-specific timeout    |
| Queue worker  | Job execution timeout    |

A downstream timeout should normally be shorter than the remaining upstream deadline.

## 17.5 Circuit breaker

A circuit breaker prevents repeated calls to a dependency that is failing.

States:

```text
CLOSED
  |
  | Failure threshold reached
  v
OPEN
  |
  | Recovery delay elapsed
  v
HALF-OPEN
  |
  +---- Success ----> CLOSED
  |
  +---- Failure ----> OPEN
```

| State     | Behavior                               |
| --------- | -------------------------------------- |
| Closed    | Requests flow normally                 |
| Open      | Calls are rejected or routed elsewhere |
| Half-open | Limited test requests are allowed      |

A circuit breaker is an application resilience pattern, not a built-in guarantee of LangChain. Implement it in the service or infrastructure layer.

## 17.6 Idempotency

A retry can accidentally repeat an operation.

For example:

```text
Request: Create payment
       |
       v
Payment provider processes request
       |
       v
Response lost
       |
       v
Application retries
       |
       v
Duplicate payment risk
```

Use an idempotency key:

```python
idempotency_key = f"payment:{order_id}"
```

The downstream service must actually enforce the key. Merely generating one in application code does not provide idempotency.

---

# 18. Rate Limiting and Resource Budgets

LLM systems require more than ordinary HTTP request limits.

Control:

- Requests per user.
- Requests per tenant.
- Requests per API key.
- Model calls per workflow.
- Tool calls per workflow.
- Tokens per request.
- Tokens per minute.
- Concurrent model calls.
- Daily spend.
- Maximum document size.

## 18.1 Layered rate limiting

```text
API Gateway
    |
    v
Per-IP Limit
    |
    v
Authentication
    |
    v
Per-User Limit
    |
    v
Tenant Budget
    |
    v
Model / Tool Limits
```

## 18.2 Token budget

A request budget can be modeled as:

\[
B_{\text{total}} =
B_{\text{input}} +
B_{\text{output}} +
B_{\text{tool}} +
B_{\text{retrieval}}
\]

The actual accounting model depends on the provider and application. Count tokens using the appropriate tokenizer or provider usage metadata where available.

## 18.3 LangChain rate limiter

LangChain provides an in-memory rate limiter for model integrations.

```python
from langchain.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI


rate_limiter = InMemoryRateLimiter(
    requests_per_second=1,
    check_every_n_seconds=0.1,
    max_bucket_size=5,
)

model = ChatOpenAI(
    model="gpt-4.1-mini",
    rate_limiter=rate_limiter,
)
```

This limiter is process-local. If the application runs multiple replicas, each replica has its own limiter. It is not a substitute for a distributed quota system.

---

# 19. Caching Architecture

Caching reduces repeated computation, latency, and provider costs.

## 19.1 Cache categories

| Cache                | Example                             |
| -------------------- | ----------------------------------- |
| Exact response cache | Identical request and configuration |
| Semantic cache       | Similar query with reusable answer  |
| Embedding cache      | Repeated text embedding             |
| Retrieval cache      | Repeated authorized search          |
| Tool cache           | Stable external API result          |
| Configuration cache  | Model and application configuration |
| Database cache       | Frequently read records             |

## 19.2 Cache key design

A cache key should include every factor that changes the result.

```text
cache_key =
    hash(
        tenant_id,
        normalized_query,
        prompt_version,
        model_version,
        retrieval_version,
        permission_scope
    )
```

If tenant identity or permission scope is omitted, cached results may leak information across users.

## 19.3 Cache invalidation

Invalidate or version cached results when:

- A source document changes.
- A document is deleted.
- Permissions change.
- The embedding model changes.
- The prompt changes.
- The model changes.
- The tenant's data changes.

## 19.4 Semantic cache risks

Semantic similarity does not prove that two queries have the same intent or authorization scope.

Never reuse a semantic-cache response without checking:

- Tenant.
- User permissions.
- Query intent.
- Data freshness.
- Model and prompt versions.
- Sensitivity of the cached result.

---

# 20. Authentication and Authorization

Authentication answers:

> Who is making this request?

Authorization answers:

> What is this user allowed to do?

They are different responsibilities.

## 20.1 Authentication

Common mechanisms:

- Session cookies.
- JWT access tokens.
- OAuth 2.0 / OpenID Connect.
- Service-to-service credentials.
- API keys for controlled integrations.

## 20.2 Authorization

Enforce permissions for:

- Conversations.
- Documents.
- Tools.
- Business records.
- Workflow execution.
- Human approval.
- Administrative actions.

## 20.3 Never delegate authorization to the LLM

Unsafe design:

```text
User asks agent to read another user's account
       |
       v
LLM decides whether access is allowed
       |
       v
Tool reads account
```

Safe design:

```text
Authenticated user
       |
       v
Application authorization
       |
       v
Tool receives verified identity context
       |
       v
Tool checks resource ownership
       |
       v
Authorized operation
```

The model may suggest an operation. The application decides whether it is permitted.

---

# 21. Multi-Tenant Architecture

A multi-tenant application serves multiple organizations or customers using shared infrastructure.

## 21.1 Tenant isolation

Tenant boundaries must apply to:

- Database queries.
- Vector search.
- Object storage.
- Cache keys.
- Conversation history.
- Graph threads.
- Checkpoints.
- Tool access.
- Logs and analytics.

## 21.2 Tenant-aware retrieval

A retrieval query should include trusted tenant filters.

```python
def build_filter(tenant_id: str):
    return {
        "tenant_id": tenant_id,
        "status": "active",
    }
```

This is an illustrative metadata filter. Adapt its syntax to the selected vector store.

Do not let the LLM choose or override the tenant ID.

## 21.3 Isolation models

| Model                   | Description          | Trade-off                                         |
| ----------------------- | -------------------- | ------------------------------------------------- |
| Shared database         | Tenant ID on records | Lower operational cost; strict filtering required |
| Separate schema         | Schema per tenant    | Stronger logical separation                       |
| Separate database       | Database per tenant  | Stronger isolation; more operational overhead     |
| Separate infrastructure | Dedicated deployment | Highest isolation; highest cost                   |

Choose based on regulatory, security, performance, and commercial requirements.

---

# 22. Data Management and Persistence

## 22.1 Data categories

| Data                  | Storage option                  |
| --------------------- | ------------------------------- |
| Users and permissions | Relational database             |
| Conversations         | Relational or document database |
| Messages              | Relational or document database |
| Workflow checkpoints  | Persistent checkpointer         |
| Documents             | Object storage                  |
| Embeddings            | Vector database                 |
| Cache                 | Redis                           |
| Job state             | Queue backend and database      |
| Audit records         | Durable audit storage           |

## 22.2 Data retention

Define:

- Conversation retention.
- Document retention.
- Checkpoint retention.
- Trace retention.
- Audit retention.
- User deletion behavior.
- Backup retention.
- Legal hold requirements.

Deleting a conversation from the primary database does not necessarily delete its traces, cached responses, object-storage files, vector records, or graph checkpoints.

## 22.3 Database migrations

Schema changes should be:

- Version controlled.
- Reviewed.
- Tested.
- Reversible where possible.
- Compatible with rolling deployments.

Do not change the shape of persisted graph state without planning how existing checkpoints will be handled.

---

# 23. Security and Governance

Production AI security must cover the entire data and execution path.

## 23.1 Security controls

- Secret management.
- TLS.
- Authentication.
- Authorization.
- Input validation.
- Output validation.
- Tool allowlisting.
- Tool argument validation.
- Prompt-injection defenses.
- PII handling.
- Tenant isolation.
- Audit logging.
- Dependency scanning.
- Data retention.
- Human approval for sensitive operations.

## 23.2 Prompt injection

Retrieved documents and tool outputs are untrusted data.

An attacker may place instructions inside a document that attempt to override system instructions or manipulate tool execution.

Defenses:

1. Treat retrieved content as data, not authority.
2. Use explicit system-level instructions.
3. Restrict available tools.
4. Validate tool arguments.
5. Enforce permissions outside the model.
6. Require approval for sensitive side effects.
7. Test against adversarial documents.
8. Log suspicious behavior without exposing sensitive data.

## 23.3 Secret management

Never store production credentials in:

- Source code.
- Git repositories.
- Prompt templates.
- User-visible error messages.
- LangSmith metadata.
- Tool output.
- Client-side JavaScript.

Use a managed secret store or deployment platform secret manager.

## 23.4 Auditability

For sensitive operations, capture:

- Authenticated actor.
- Tenant.
- Requested action.
- Target resource.
- Authorization decision.
- Approval identity, where applicable.
- Idempotency key.
- Operation result.
- Timestamp.
- Correlation ID.

Avoid logging full sensitive payloads unless there is a justified and governed need.

---

# 24. Scalability and Concurrency

## 24.1 Horizontal scaling

A stateless API can scale horizontally:

```text
                 Load Balancer
                       |
          +------------+------------+
          |            |            |
          v            v            v
       API Pod 1    API Pod 2    API Pod 3
          |            |            |
          +------------+------------+
                       |
              Shared Infrastructure
                       |
         +-------------+-------------+
         |             |             |
         v             v             v
      Database       Redis       Model APIs
```

Do not rely on process-local memory for shared conversation state, distributed locks, or global rate limits.

## 24.2 Separate API and worker scaling

API workloads and background workers have different resource profiles.

| Component         | Typical bottleneck                          |
| ----------------- | ------------------------------------------- |
| API server        | Network connections and event-loop capacity |
| Model worker      | Provider quotas and concurrent requests     |
| Embedding worker  | CPU, GPU, or provider throughput            |
| Document worker   | CPU and memory                              |
| Retrieval service | Vector database latency                     |
| Evaluation worker | Model cost and batch throughput             |

Scale each component independently when workload justifies it.

## 24.3 Database connection pools

Do not create a new database connection for every model call.

Use managed connection pools and configure:

- Pool size.
- Maximum overflow.
- Connection timeout.
- Idle timeout.
- Query timeout.
- Health checks.

The total connection count across all replicas must remain within the database's capacity.

## 24.4 Backpressure

Backpressure prevents the system from accepting work faster than it can process it.

Examples:

- Queue length limits.
- Per-tenant concurrency limits.
- Worker concurrency controls.
- Request rejection with HTTP 429 or 503.
- Admission control based on token budgets.

A system that accepts unlimited work can fail through resource exhaustion.

---

# 25. Performance and Cost Optimization

## 25.1 Latency decomposition

Total request latency can be approximated as:

\[
T_{\text{total}} =
T_{\text{auth}} +
T_{\text{retrieval}} +
T_{\text{model}} +
T_{\text{tools}} +
T_{\text{persistence}} +
T_{\text{network}}
\]

Measure each stage independently.

## 25.2 Cost model

A simplified LLM cost model:

\[
C_{\text{request}} =
\frac{T_{\text{in}}}{10^6}P_{\text{in}} +
\frac{T_{\text{out}}}{10^6}P_{\text{out}}
\]

Where:

- \(T_{\text{in}}\) = input tokens.
- \(T_{\text{out}}\) = output tokens.
- \(P_{\text{in}}\) = input price per million tokens.
- \(P_{\text{out}}\) = output price per million tokens.

Actual pricing may include cached tokens, reasoning tokens, images, audio, tool execution, or other provider-specific charges.

## 25.3 Optimization techniques

| Technique                      | Benefit                     |
| ------------------------------ | --------------------------- |
| Smaller model for simple tasks | Lower cost and latency      |
| Prompt compression             | Fewer input tokens          |
| Retrieval filtering            | Less irrelevant context     |
| Reranking                      | Better context quality      |
| Caching                        | Avoid repeated work         |
| Parallel retrieval             | Lower waiting time          |
| Batch embeddings               | Better ingestion throughput |
| Streaming                      | Lower perceived latency     |
| Output token limits            | Cost control                |
| Tool-call limits               | Bounded agent execution     |
| Async execution                | Better I/O concurrency      |

## 25.4 Optimize quality before reducing cost blindly

A cheaper model can increase:

- Tool-call errors.
- Hallucinations.
- Repeated model calls.
- Output repair attempts.
- Human review time.

Measure cost per successful task, not only cost per model request.

---

# 26. Observability and Monitoring

Observability explains what happened inside the application.

A production AI system needs logs, metrics, traces, and evaluations.

## 26.1 Logs

Capture:

- Request ID.
- Service name.
- Environment.
- Error category.
- Execution duration.
- Model name.
- Workflow identifier.
- Tool name.
- Retry count.
- Result status.

Do not log secrets or unrestricted user content.

## 26.2 Metrics

Important metrics:

| Metric             | Purpose               |
| ------------------ | --------------------- |
| Request count      | Traffic               |
| Error rate         | Reliability           |
| P50 latency        | Typical response time |
| P95 latency        | Slow request behavior |
| P99 latency        | Tail latency          |
| Token usage        | Model consumption     |
| Cost per request   | Economic efficiency   |
| Tool failure rate  | Tool reliability      |
| Retrieval latency  | RAG performance       |
| Queue depth        | Backlog               |
| Worker utilization | Capacity              |
| Cache hit ratio    | Cache efficiency      |

## 26.3 Distributed tracing

A useful trace structure:

```text
HTTP Request
   |
   +-- Authentication
   |
   +-- Conversation Load
   |
   +-- Retrieval
   |      |
   |      +-- Embedding
   |      |
   |      +-- Vector Search
   |      |
   |      +-- Reranking
   |
   +-- Agent Execution
   |      |
   |      +-- Model Call
   |      |
   |      +-- Tool Call
   |      |
   |      +-- Model Call
   |
   +-- Persistence
   |
   +-- HTTP Response
```

LangSmith can trace LangChain and LangGraph execution. OpenTelemetry-compatible instrumentation can help connect AI traces with broader service infrastructure.

## 26.4 LangSmith configuration

Example environment configuration:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=production-ai
```

Configure tracing intentionally. Production traces may contain prompts, retrieved documents, tool arguments, or outputs. Apply appropriate redaction, sampling, access controls, and retention policies.

## 26.5 Alerts

Examples:

- Error rate exceeds threshold.
- Provider latency rises sharply.
- Model requests receive repeated 429 errors.
- Queue depth grows continuously.
- Daily cost exceeds budget.
- Retrieval failures increase.
- Database connections are exhausted.
- Worker heartbeat is missing.

Set thresholds based on actual service-level objectives rather than arbitrary values.

---

# 27. Deployment Architecture

There are several ways to deploy LangChain and LangGraph applications.

## 27.1 Deployment options

| Deployment                    | Suitable for                                       |
| ----------------------------- | -------------------------------------------------- |
| Single application container  | Small services and early production                |
| FastAPI plus separate workers | Mixed interactive and background workloads         |
| Kubernetes                    | Complex multi-service deployments                  |
| Managed LangGraph deployment  | Stateful agent workloads requiring managed runtime |
| Serverless                    | Short-lived, stateless requests                    |
| Hybrid                        | Combination of managed and self-hosted components  |

## 27.2 Deployment responsibilities

A production deployment must manage:

- Application packaging.
- Configuration.
- Secrets.
- Network policies.
- Database access.
- Health checks.
- Resource limits.
- Scaling.
- Logs and metrics.
- Release rollback.
- Backup and recovery.

## 27.3 LangGraph deployment

LangGraph applications can be deployed through LangSmith Agent Server or on self-managed infrastructure.

Agent Server separates API handling from execution workers in its scalable deployment architecture. This separation allows API and worker capacity to scale independently.

Choose managed or self-hosted deployment based on control requirements, operational capacity, compliance, and workload.

---

# 28. Docker and Containerization

## 28.1 Example project structure

```text
langchain-production/
│
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── routes/
│   │   └── dependencies.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── security.py
│   │
│   ├── agents/
│   │   ├── factory.py
│   │   └── prompts.py
│   │
│   ├── workflows/
│   │   ├── graph.py
│   │   └── state.py
│   │
│   ├── services/
│   │   ├── chat_service.py
│   │   ├── retrieval_service.py
│   │   └── model_service.py
│   │
│   ├── tools/
│   │   └── order_tools.py
│   │
│   ├── repositories/
│   │   ├── conversation_repository.py
│   │   └── document_repository.py
│   │
│   └── schemas/
│       └── chat.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│
├── migrations/
├── Dockerfile
├── compose.yaml
├── pyproject.toml
├── .env.example
└── README.md
```

## 28.2 Example Dockerfile

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN addgroup --system app && \
    adduser --system --ingroup app app

COPY pyproject.toml ./

RUN pip install --no-cache-dir --upgrade pip

# Install the project and its pinned dependencies.
COPY . .

RUN pip install --no-cache-dir .

USER app

EXPOSE 8000

CMD [
    "uvicorn",
    "app.main:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000"
]
```

For reproducible production builds, pin dependencies through a lock file and install from that lock file. Use multi-stage builds when needed to reduce image size.

## 28.3 Container best practices

- Run as a non-root user.
- Use minimal base images.
- Pin dependencies.
- Do not bake secrets into images.
- Add health checks.
- Set CPU and memory limits.
- Handle SIGTERM gracefully.
- Use structured logs.
- Scan dependencies and images.
- Keep containers stateless where possible.

## 28.4 Docker Compose

A local development environment might include:

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      - redis
      - postgres

  redis:
    image: redis:7
    ports:
      - "6379:6379"

  postgres:
    image: postgres:16
    environment:
      POSTGRES_DB: langchain_app
      POSTGRES_USER: app
      POSTGRES_PASSWORD: local_dev_password
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

This is a local-development example. Do not use the example password or exposed database ports as production defaults. Production deployments should use managed secrets, private networking, restricted access, and durable storage.

---

# 29. Kubernetes Deployment Considerations

Kubernetes is useful when an application needs orchestration across multiple independently scalable services.

## 29.1 Common components

```text
Kubernetes Cluster
│
├── Ingress Controller
│
├── API Deployment
│   ├── API Pod 1
│   ├── API Pod 2
│   └── API Pod 3
│
├── Worker Deployment
│   ├── Worker Pod 1
│   └── Worker Pod 2
│
├── Service Discovery
│
├── ConfigMaps
│
├── Secrets
│
├── Horizontal Pod Autoscaler
│
└── Observability Stack
```

Databases, vector stores, and Redis may be managed outside the cluster.

## 29.2 Readiness and liveness

- **Readiness probe:** Determines whether a pod should receive traffic.
- **Liveness probe:** Determines whether a pod should be restarted.

Do not make a readiness probe perform an expensive LLM call.

Use lightweight checks for the application process and separately monitor dependency health.

## 29.3 Resource requests and limits

Define:

- CPU requests.
- CPU limits.
- Memory requests.
- Memory limits.
- Worker concurrency.
- Pod disruption budgets.

LLM applications can have unpredictable memory consumption when processing large documents, images, audio, or large context windows.

## 29.4 Autoscaling

Scale using suitable signals:

- CPU.
- Memory.
- Request rate.
- Queue depth.
- Active workflow count.
- Worker utilization.

CPU alone may be a poor scaling signal for applications that spend most of their time waiting for external model providers.

---

# 30. CI/CD and Release Engineering

Production deployments should be reproducible and reversible.

## 30.1 CI pipeline

```text
Developer Push
      |
      v
Install Locked Dependencies
      |
      v
Lint and Format
      |
      v
Static Type Checks
      |
      v
Unit Tests
      |
      v
Integration Tests
      |
      v
Security and Dependency Scans
      |
      v
Build Container
      |
      v
Container Scan
      |
      v
Deploy to Staging
      |
      v
Smoke Tests
      |
      v
Production Release
      |
      v
Monitor and Rollback if Needed
```

## 30.2 Version important artifacts

Track versions of:

- Application code.
- Python dependencies.
- LangChain packages.
- Model provider integration.
- Model identifiers.
- Prompt templates.
- Tool schemas.
- Embedding models.
- Vector index configuration.
- Graph state schema.
- Evaluation datasets.

## 30.3 Prompt deployment

Treat prompts as versioned application artifacts.

A prompt change can affect:

- Answer correctness.
- Tool selection.
- Token usage.
- Latency.
- Safety behavior.
- Structured output validity.

Evaluate prompt changes before production rollout.

## 30.4 Model deployment

Do not assume that changing a model identifier is a harmless configuration update.

Run regression evaluations for:

- Task correctness.
- Structured output.
- Tool calling.
- Retrieval grounding.
- Safety.
- Latency.
- Cost.

Use staged rollout where possible.

---

# 31. Production Testing Strategy

A production AI application requires multiple levels of testing.

## 31.1 Testing layers

| Test        | Target                         |
| ----------- | ------------------------------ |
| Unit        | Individual functions and nodes |
| Integration | Database, vector store, tools  |
| Contract    | API and tool schemas           |
| End-to-end  | Complete user workflows        |
| Load        | Concurrency and throughput     |
| Resilience  | Dependency failures            |
| Security    | Authorization and injection    |
| Evaluation  | Output quality and grounding   |
| Regression  | Behavior across releases       |

## 31.2 Test without depending on live model behavior

Use fake models and mocked dependencies for deterministic tests.

Example:

```python
from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

fake_model = FakeListChatModel(
    responses=[
        "This is a deterministic test response."
    ]
)

response = fake_model.invoke("Test input")

assert response.content == (
    "This is a deterministic test response."
)
```

Fake models are useful for testing application control flow. They do not validate real provider behavior.

## 31.3 Essential production tests

- Invalid API credentials.
- Model timeout.
- Model provider 429 response.
- Vector database unavailable.
- Tool timeout.
- Duplicate queue delivery.
- Duplicate payment request.
- Unauthorized conversation access.
- Cross-tenant retrieval attempt.
- Invalid structured output.
- Empty retrieval results.
- Large document ingestion.
- Long conversation history.
- Client disconnect during streaming.
- Workflow resume after interruption.

## 31.4 Evaluation-driven releases

Create a fixed evaluation dataset containing representative cases.

Evaluate:

- Correctness.
- Groundedness.
- Retrieval relevance.
- Tool selection.
- Tool argument accuracy.
- Safety.
- Output schema validity.
- Latency.
- Cost.

A deployment should not be approved solely because unit tests pass.

---

# 32. Failure Scenarios and Recovery

| Scenario                    | Expected behavior                                              |
| --------------------------- | -------------------------------------------------------------- |
| Model provider unavailable  | Retry within budget or use approved fallback                   |
| Invalid API key             | Fail fast and alert operators                                  |
| Rate limit exceeded         | Backoff or return controlled overload response                 |
| Vector database unavailable | Use defined degraded mode or fail retrieval-dependent requests |
| Database unavailable        | Do not claim successful persistence                            |
| Redis unavailable           | Apply documented fallback or reject dependent operations       |
| Tool returns invalid data   | Validate and reject unsafe result                              |
| Worker crashes              | Queue retries safely                                           |
| Duplicate job delivery      | Idempotent processing                                          |
| Client disconnects          | Cancel work when safe and supported                            |
| Agent exceeds budget        | Stop execution with controlled status                          |
| Checkpoint schema changes   | Apply a tested migration or compatibility strategy             |

## 32.1 Recovery principles

1. Detect the failure.
2. Classify it.
3. Decide whether retry is safe.
4. Apply bounded recovery.
5. Preserve important state.
6. Record the failure.
7. Expose a safe user-facing status.
8. Alert operators when necessary.

## 32.2 Do not report false success

If an agent generates a message saying that an order was cancelled, that does not prove the cancellation succeeded.

The application must verify the actual downstream operation result before reporting success.

---

# 33. Reference Project Structure

A more complete production structure:

```text
langchain-production-platform/
│
├── app/
│   │
│   ├── main.py
│   │
│   ├── api/
│   │   ├── router.py
│   │   ├── dependencies.py
│   │   └── v1/
│   │       ├── chat.py
│   │       ├── documents.py
│   │       ├── workflows.py
│   │       └── health.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   ├── security.py
│   │   ├── exceptions.py
│   │   └── telemetry.py
│   │
│   ├── models/
│   │   ├── provider_factory.py
│   │   ├── routing.py
│   │   └── fallback.py
│   │
│   ├── agents/
│   │   ├── customer_support.py
│   │   ├── research.py
│   │   └── middleware.py
│   │
│   ├── workflows/
│   │   ├── state.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── routing.py
│   │   └── persistence.py
│   │
│   ├── rag/
│   │   ├── ingestion.py
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   ├── reranking.py
│   │   └── generation.py
│   │
│   ├── tools/
│   │   ├── search.py
│   │   ├── orders.py
│   │   └── notifications.py
│   │
│   ├── services/
│   │   ├── chat.py
│   │   ├── document.py
│   │   ├── workflow.py
│   │   └── model.py
│   │
│   ├── repositories/
│   │   ├── users.py
│   │   ├── conversations.py
│   │   ├── messages.py
│   │   └── documents.py
│   │
│   ├── workers/
│   │   ├── ingestion_worker.py
│   │   ├── evaluation_worker.py
│   │   └── workflow_worker.py
│   │
│   └── schemas/
│       ├── chat.py
│       ├── documents.py
│       └── workflow.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── e2e/
│   ├── security/
│   └── evaluation/
│
├── migrations/
├── scripts/
├── deployment/
│   ├── docker/
│   ├── kubernetes/
│   └── monitoring/
│
├── Dockerfile
├── compose.yaml
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

## 33.1 Folder responsibilities

| Folder            | Responsibility                      |
| ----------------- | ----------------------------------- |
| `api/`          | HTTP endpoints and request handling |
| `core/`         | Configuration, security, logging    |
| `models/`       | Model clients and routing           |
| `agents/`       | LangChain agent definitions         |
| `workflows/`    | LangGraph state and orchestration   |
| `rag/`          | Retrieval and ingestion             |
| `tools/`        | Controlled external capabilities    |
| `services/`     | Business-level application logic    |
| `repositories/` | Database access                     |
| `workers/`      | Background processing               |
| `schemas/`      | Request and response validation     |
| `tests/`        | Automated verification              |
| `deployment/`   | Infrastructure configuration        |

---

# 34. Production Implementation Example

This section combines the main concepts into an implementation plan.

## 34.1 Environment configuration

Example `.env.example`:

```env
APP_ENV=development
APP_NAME=langchain-production-platform

OPENAI_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_TRACING=false
LANGSMITH_PROJECT=langchain-production

DATABASE_URL=postgresql+asyncpg://app:password@localhost:5432/langchain_app
REDIS_URL=redis://localhost:6379/0

MODEL_NAME=gpt-4.1-mini
MODEL_TIMEOUT_SECONDS=30
MODEL_MAX_RETRIES=2

MAX_MODEL_CALLS=5
MAX_TOOL_CALLS=8
MAX_REQUEST_TOKENS=12000
```

This is a template. Use secure secrets in deployment and do not commit a populated `.env` file.

## 34.2 Configuration module

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    app_name: str = "langchain-production-platform"

    openai_api_key: str
    langsmith_api_key: str | None = None

    langsmith_tracing: bool = False
    langsmith_project: str = "langchain-production"

    model_name: str = "gpt-4.1-mini"
    model_timeout_seconds: int = 30
    model_max_retries: int = 2

    max_model_calls: int = 5
    max_tool_calls: int = 8
    max_request_tokens: int = 12000

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
```

Validate required production settings at startup. Do not silently continue with missing credentials or insecure configuration.

## 34.3 Model factory

```python
from langchain_openai import ChatOpenAI

from app.core.config import settings


def create_chat_model():
    return ChatOpenAI(
        model=settings.model_name,
        temperature=0,
        timeout=settings.model_timeout_seconds,
        max_retries=settings.model_max_retries,
        api_key=settings.openai_api_key,
    )
```

## 34.4 Agent factory

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)

from app.models.provider_factory import create_chat_model


def create_support_agent(tools):
    model = create_chat_model()

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "You are a customer support assistant. "
            "Use tools only for authorized operations. "
            "Never invent the result of a tool operation."
        ),
        middleware=[
            ModelCallLimitMiddleware(
                run_limit=5,
                exit_behavior="end",
            ),
            ToolCallLimitMiddleware(
                run_limit=8,
                exit_behavior="end",
            ),
        ],
    )
```

Keep the agent factory independent of the HTTP request. Pass verified user context to the appropriate service or runtime context mechanism rather than using mutable global variables.

## 34.5 Service layer

```python
class ChatService:
    def __init__(self, agent, conversation_repository):
        self.agent = agent
        self.conversation_repository = conversation_repository

    async def send_message(
        self,
        user_id: str,
        conversation_id: str,
        message: str,
        request_id: str,
    ):
        conversation = (
            await self.conversation_repository.get_authorized(
                user_id=user_id,
                conversation_id=conversation_id,
            )
        )

        if conversation is None:
            raise PermissionError("Conversation not accessible.")

        result = await self.agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": message,
                    }
                ]
            },
            config={
                "recursion_limit": 10,
                "metadata": {
                    "request_id": request_id,
                    "conversation_id": conversation_id,
                },
            },
        )

        answer = result["messages"][-1].content

        await self.conversation_repository.save_assistant_message(
            conversation_id=conversation_id,
            content=answer,
        )

        return answer
```

The repository method must enforce ownership and transaction boundaries. The example focuses on service separation rather than implementing a complete database repository.

## 34.6 Production request flow

```text
POST /api/v1/chat
       |
       v
Authenticate
       |
       v
Validate Request
       |
       v
Verify Conversation Access
       |
       v
Apply User and Tenant Budgets
       |
       v
ChatService
       |
       v
LangChain Agent
       |
       +------> Model
       |
       +------> Authorized Tools
       |
       v
Validate Final Response
       |
       v
Persist Assistant Message
       |
       v
Return API Response
```

---

# 35. Architecture Patterns

## 35.1 Stateless chat API

Use when:

- Requests are short.
- Conversation history is loaded from a database.
- Each invocation can execute independently.
- Durable workflow state is unnecessary.

```text
Client -> API -> Chat Service -> Model -> Response
```

## 35.2 Stateful agent architecture

Use when:

- Conversations span multiple executions.
- Workflow state must persist.
- Human approval is required.
- Execution must resume after interruption.

```text
Client
  |
  v
API
  |
  v
LangGraph
  |
  v
Checkpointer
  |
  v
Tools and Models
```

## 35.3 RAG microservice architecture

Use when retrieval and ingestion have different scaling requirements.

```text
                  API Gateway
                       |
              +--------+--------+
              |                 |
              v                 v
          Chat API          Document API
              |                 |
              v                 v
          RAG Service       Ingestion Queue
              |                 |
              v                 v
         Vector Store       Ingestion Workers
```

## 35.4 Human approval architecture

Use for operations that should not be executed autonomously.

```text
User Request
     |
     v
Agent Decision
     |
     v
Proposed Action
     |
     v
Approval Workflow
     |
     +---- Rejected ----> Stop
     |
     v
Approved
     |
     v
Authorization Recheck
     |
     v
Execute Tool
     |
     v
Verify Result
     |
     v
Return Outcome
```

Approval is not a replacement for authorization. Recheck permissions at execution time.

## 35.5 Multi-agent architecture

Use when tasks can be decomposed into independently managed responsibilities.

```text
                 Supervisor
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Research   Retrieval   Planning
          |          |          |
          +----------+----------+
                     |
                     v
              Result Validation
                     |
                     v
                  Response
```

Do not introduce multiple agents simply because a task is complex. Every agent adds latency, cost, coordination complexity, and more failure points.

## 35.6 Workflow versus agent

| Workflow                             | Agent                             |
| ------------------------------------ | --------------------------------- |
| Control flow is primarily predefined | Model chooses actions dynamically |
| More predictable execution           | More flexible behavior            |
| Easier to test deterministically     | Requires behavioral evaluation    |
| Usually bounded by design            | Requires explicit autonomy limits |
| Suitable for business processes      | Suitable for open-ended reasoning |

A hybrid architecture is often the best production choice: deterministic workflow boundaries with LLM-driven steps inside selected nodes.

---

# 36. Common Production Mistakes

| Mistake                      | Why it is dangerous                | Better approach                     |
| ---------------------------- | ---------------------------------- | ----------------------------------- |
| One giant agent function     | Hard to test and maintain          | Separate services and orchestration |
| No model timeout             | Requests can hang                  | Explicit deadlines                  |
| Unlimited tool calls         | Unbounded cost and execution       | Call budgets                        |
| In-memory production state   | Lost on restart                    | Durable storage                     |
| Client controls tenant ID    | Cross-tenant data leakage          | Derive trusted identity             |
| Agent controls authorization | Security bypass                    | Server-side authorization           |
| No idempotency               | Duplicate side effects             | Idempotency keys                    |
| Retry every error            | Wasted cost and amplified failures | Classify errors                     |
| No queue for ingestion       | Slow API requests                  | Background workers                  |
| No tracing                   | Difficult debugging                | Distributed observability           |
| No quality evaluation        | Regressions reach users            | Evaluation gates                    |
| Unrestricted tool access     | Excessive capabilities             | Least privilege                     |
| No cache isolation           | Data leakage                       | Tenant-aware keys                   |
| No retention policy          | Uncontrolled data growth           | Explicit lifecycle policy           |
| No load testing              | Capacity surprises                 | Workload-based testing              |
| No rollback strategy         | Failed releases persist            | Reversible deployments              |

---

# 37. Production Readiness Checklist

## Application architecture

- [ ] API and business logic are separated.
- [ ] Agent and workflow definitions are modular.
- [ ] Model configuration is centralized.
- [ ] External integrations are isolated.
- [ ] Dependencies are pinned and reproducible.

## API and execution

- [ ] Authentication is enforced.
- [ ] Authorization is checked server-side.
- [ ] Request schemas are validated.
- [ ] Timeouts are configured.
- [ ] Streaming disconnects are handled.
- [ ] Long-running jobs use a queue.
- [ ] Model and tool execution is bounded.

## LangChain and LangGraph

- [ ] Correct orchestration abstraction is selected.
- [ ] Agent middleware is configured where appropriate.
- [ ] Workflow state is designed explicitly.
- [ ] Persistent checkpointing is configured when required.
- [ ] Resume behavior is tested.
- [ ] Side effects are idempotent.
- [ ] Tool outputs are validated.

## RAG

- [ ] Ingestion is asynchronous.
- [ ] Documents are versioned.
- [ ] Metadata filters are enforced.
- [ ] Tenant isolation is tested.
- [ ] Retrieval quality is evaluated.
- [ ] Citations are validated.
- [ ] Deletion and re-indexing are supported.

## Reliability

- [ ] Retry policies are bounded.
- [ ] Backoff includes jitter.
- [ ] Circuit breakers exist where needed.
- [ ] Failure modes are documented.
- [ ] Queue retries and dead-letter handling exist.
- [ ] Idempotency is implemented.
- [ ] Graceful degradation is defined.

## Security

- [ ] Secrets are stored securely.
- [ ] Prompt injection is considered.
- [ ] Tools use least privilege.
- [ ] PII handling is defined.
- [ ] Logs and traces are redacted.
- [ ] Tenant isolation is enforced.
- [ ] Sensitive operations require approval where appropriate.

## Performance and cost

- [ ] Token budgets are configured.
- [ ] Rate limits are enforced.
- [ ] Concurrency is bounded.
- [ ] Caching is tenant-aware.
- [ ] Cost is measured.
- [ ] Latency is measured by component.
- [ ] Load testing is complete.

## Operations

- [ ] Structured logs are available.
- [ ] Metrics and traces are available.
- [ ] Alerts are configured.
- [ ] Health checks are implemented.
- [ ] Backups and recovery are tested.
- [ ] CI/CD is automated.
- [ ] Rollback is documented.
- [ ] Dependency and container scans run.

---

# 38. Interview Questions and Answers

### Q1. What makes a LangChain application production-ready?

A production-ready application has secure APIs, bounded model and tool execution, durable persistence where needed, failure handling, observability, quality evaluation, cost controls, and a reproducible deployment process.

### Q2. What is the difference between LangChain and LangGraph in production?

LangChain provides abstractions for models, prompts, tools, retrieval, and agents. LangGraph provides explicit stateful orchestration, durable execution, streaming, and human-in-the-loop control. They can be combined.

### Q3. Why should an agent not handle authorization itself?

An LLM is probabilistic and cannot be trusted as a security boundary. Authorization must be enforced by deterministic application code and the downstream service.

### Q4. Why use FastAPI with LangChain?

FastAPI provides HTTP routing, request validation, dependency injection, asynchronous endpoints, and API documentation. LangChain handles model and agent orchestration.

### Q5. Why use `ainvoke()` instead of `invoke()` in an async endpoint?

`ainvoke()` provides asynchronous execution when supported by the Runnable and integrations. Calling blocking synchronous code directly inside an async endpoint can block the event loop.

### Q6. What is a model gateway?

A model gateway centralizes provider access, configuration, routing, quotas, fallback policies, and model observability.

### Q7. What is the difference between a retry and a circuit breaker?

A retry repeats an operation after a potentially temporary failure. A circuit breaker temporarily prevents calls to a dependency that is repeatedly failing.

### Q8. Why are retries dangerous for tool execution?

A retry may repeat a side effect. Operations such as payments, order creation, and email delivery require idempotency or explicit duplicate detection.

### Q9. Why use a background queue?

Queues decouple long-running work from HTTP request lifecycles, provide buffering, and allow workers to scale independently.

### Q10. What is durable execution?

Durable execution persists workflow state so execution can resume after interruptions or failures rather than starting from scratch.

### Q11. What is the difference between a checkpointer and a normal database?

A checkpointer persists workflow execution state. An application database stores business records and application data. They serve different purposes.

### Q12. How do you scale a LangChain application?

Use stateless API replicas, external persistence, bounded concurrency, independent worker pools, connection pools, caching, distributed rate limits, and workload-based autoscaling.

### Q13. How do you prevent cross-tenant retrieval?

Derive tenant identity from verified authentication, enforce tenant filters in retrieval and database queries, isolate cache keys, and test access boundaries.

### Q14. How do you monitor an agent?

Use distributed traces, LangSmith, structured logs, metrics, evaluation datasets, and alerts for latency, errors, token consumption, and tool failures.

### Q15. How do you reduce LLM cost without reducing quality?

Use task-based model routing, prompt optimization, retrieval filtering, caching, bounded outputs, batch processing, and evaluation-driven optimization.

### Q16. What is the role of middleware?

Middleware intercepts and customizes agent execution for concerns such as retries, guardrails, PII detection, rate limits, logging, and human approval.

### Q17. What is the difference between horizontal and vertical scaling?

Vertical scaling increases resources on one instance. Horizontal scaling adds more instances to distribute workload.

### Q18. Why is in-memory state unsuitable for production workflows?

It can disappear when a process restarts and is not automatically shared across replicas. Durable state should be stored in a persistent system.

### Q19. How should a production RAG system handle document deletion?

Delete or invalidate the document in the source store, vector index, caches, derived chunks, and any relevant retained copies according to the data lifecycle policy.

### Q20. How do you deploy a model or prompt change safely?

Version the change, run regression and quality evaluations, deploy to staging, compare production-representative behavior, roll out gradually, and maintain a rollback path.

### Q21. Why should API servers and background workers scale independently?

They have different bottlenecks. API servers handle network requests, while workers may spend more resources on embeddings, document extraction, or long-running workflows.

### Q22. What is backpressure?

Backpressure limits incoming work when downstream capacity is exhausted. It prevents unbounded queues and resource exhaustion.

### Q23. How do you handle provider rate limits?

Use bounded exponential backoff with jitter, provider-aware concurrency limits, request budgets, and appropriate fallback or overload responses.

### Q24. What is the difference between graceful degradation and silent failure?

Graceful degradation provides a safe reduced capability with an explicit status. Silent failure hides the problem and can mislead users.

### Q25. What is the most important architectural principle for production agents?

Keep security, business correctness, and side-effect authorization outside the LLM. Use the model for reasoning, while deterministic services enforce the application's rules.

---

# 39. Practical Engineering Exercises

## Beginner-to-intermediate

1. Build a FastAPI endpoint that invokes a LangChain chat model asynchronously.
2. Add Pydantic request and response schemas.
3. Create a model factory that reads configuration from environment variables.
4. Add request IDs and structured logging.
5. Add persistent conversation storage.
6. Add bounded model retries and timeouts.

## Intermediate

7. Build a RAG service with document ingestion and retrieval.
8. Move document ingestion into a background worker.
9. Add Redis caching with tenant-aware keys.
10. Add user and tenant rate limiting.
11. Add LangSmith tracing.
12. Add a model fallback strategy.
13. Build a LangGraph workflow with checkpointing.
14. Implement an approval step before a sensitive tool call.
15. Add idempotency to a side-effecting operation.

## Advanced

16. Design a multi-tenant RAG architecture.
17. Build a model gateway supporting multiple providers.
18. Implement circuit breakers for external services.
19. Add a distributed token budget.
20. Build an evaluation pipeline for agent quality.
21. Implement API and worker autoscaling.
22. Design checkpoint migration and recovery.
23. Build a complete Docker deployment.
24. Add CI/CD with staging and rollback.
25. Perform load testing under realistic model-provider limits.

## Expert system-design exercise

Design an enterprise AI support platform with:

- 100,000 registered users.
- Multiple organizations.
- Persistent conversations.
- Tenant-aware RAG.
- Multiple model providers.
- Tool-based order management.
- Human approval for refunds.
- Asynchronous document ingestion.
- Streaming responses.
- Cost budgets.
- Audit logging.
- Horizontal scaling.

Your design should include:

1. Architecture diagram.
2. API contract.
3. Database schema.
4. Tenant-isolation strategy.
5. Agent and workflow design.
6. Model routing policy.
7. Retry and timeout policy.
8. Queue architecture.
9. Security threat model.
10. Monitoring and alerting.
11. Deployment strategy.
12. Disaster recovery plan.
13. Load-testing strategy.
14. Cost estimation methodology.

---

# 40. Final Revision Checklist

You should be able to explain and implement the following without relying on a tutorial:

- [ ] Production AI application architecture.
- [ ] Separation of API, service, agent, and repository layers.
- [ ] LangChain agent integration.
- [ ] LangGraph production orchestration.
- [ ] FastAPI integration.
- [ ] Asynchronous invocation.
- [ ] Streaming responses.
- [ ] RAG ingestion and query architecture.
- [ ] Model gateways and provider abstraction.
- [ ] Model routing and fallback.
- [ ] Conversation and workflow persistence.
- [ ] Background jobs and queue workers.
- [ ] Retries and exponential backoff.
- [ ] Circuit breakers and idempotency.
- [ ] Rate limits and token budgets.
- [ ] Caching and cache invalidation.
- [ ] Authentication and authorization.
- [ ] Multi-tenant isolation.
- [ ] Security and governance.
- [ ] Horizontal scaling and backpressure.
- [ ] Performance and cost optimization.
- [ ] LangSmith and distributed observability.
- [ ] Docker and Kubernetes.
- [ ] CI/CD and release management.
- [ ] Production testing and evaluation.
- [ ] Failure recovery and disaster planning.

---

# 41. Official References

Use official documentation as the source of truth for API signatures, package compatibility, and version-specific behavior.

## LangChain

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain middleware overview](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [Built-in middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain integrations](https://docs.langchain.com/oss/python/integrations/providers/overview)

## LangGraph

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph deployment](https://docs.langchain.com/langsmith/deployments)

## LangSmith

- [LangSmith observability](https://docs.langchain.com/langsmith/observability)
- [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)

## Backend and infrastructure

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Python asyncio documentation](https://docs.python.org/3/library/asyncio.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Docker documentation](https://docs.docker.com/)
- [Kubernetes documentation](https://kubernetes.io/docs/)
- [Redis documentation](https://redis.io/docs/latest/)
- [PostgreSQL documentation](https://www.postgresql.org/docs/)

---

## Final Principle

A production LangChain application is not just an LLM connected to an API. It is a distributed software system with probabilistic components.

The strongest architecture combines:

1. **LangChain** for model, prompt, tool, and retrieval abstractions.
2. **LangGraph** for explicit stateful orchestration when needed.
3. **FastAPI** for controlled application access.
4. **Databases and object storage** for durable application data.
5. **Queues and workers** for asynchronous workloads.
6. **Security and authorization services** for deterministic enforcement.
7. **LangSmith and infrastructure observability** for debugging and evaluation.
8. **CI/CD and operational controls** for reliable deployment.

The goal is not to make an agent autonomous at all costs. The goal is to make an AI-powered application predictable, secure, observable, recoverable, and economically sustainable.


## Model lifecycle reference

> **Model lifecycle (January 2027):** The example uses Anthropic's Claude Sonnet 5.6 API alias (`claude-sonnet-5-6`). Model aliases and retirement schedules change; check [Anthropic's current model overview](https://platform.claude.com/docs/en/models/overview) and [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) before deploying.
