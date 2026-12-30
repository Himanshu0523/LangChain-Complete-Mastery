
# 23. LangGraph Integration for LangChain

## 1. Introduction

LangGraph is a low-level orchestration framework and runtime for building stateful, long-running AI applications.

It provides explicit control over:

- Workflow execution.
- State management.
- Graph-based routing.
- Conditional execution.
- Parallel processing.
- Cyclic workflows.
- Agent execution.
- Human-in-the-loop interactions.
- Persistence and checkpointing.
- Streaming.
- Recovery and fault tolerance.
- Multi-agent coordination.

LangChain and LangGraph solve related but different problems.

**LangChain** provides abstractions and integrations for working with models, prompts, messages, tools, retrievers, embeddings, and other AI application components.

**LangGraph** provides the execution model for connecting those components into stateful workflows.

A LangGraph application can use LangChain components, ordinary Python functions, external SDKs, or a combination of all three.

### 1.1 LangChain versus LangGraph

| Dimension              | LangChain                                                     | LangGraph                                 |
| ---------------------- | ------------------------------------------------------------- | ----------------------------------------- |
| Primary responsibility | AI application components and higher-level agent abstractions | Stateful orchestration and execution      |
| Main abstractions      | Models, prompts, tools, Runnables, retrievers                 | State, nodes, edges, graphs               |
| Execution              | Runnable invocation and agent execution                       | Graph execution                           |
| Workflow structure     | Runnable composition and agent abstractions                   | Explicit graph topology                   |
| Conditional routing    | Runnable branching and agent logic                            | Conditional edges and `Command`         |
| Cycles                 | Possible through higher-level abstractions                    | First-class graph capability              |
| Persistence            | Depends on the component or framework                         | Checkpointing and stores                  |
| Human approval         | Supported through higher-level integrations                   | Explicit interrupts and resume            |
| Multi-agent workflows  | Higher-level agent composition                                | Explicit graph and subgraph orchestration |
| Streaming              | Model and Runnable streaming                                  | State, node, token, and event streaming   |

### 1.2 How they work together

```text
                  AI Application
                        |
                        v
                LangGraph Runtime
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       Node A         Node B        Node C
          |             |             |
          v             v             v
     LangChain       LangChain     Python/API
       Model           Tools       Integration
          |             |             |
          +-------------+-------------+
                        |
                        v
                 Shared Graph State
                        |
                        v
                 Checkpointing
                        |
                        v
                 Final Response
```

Example:

A customer-support application may use:

1. A LangChain chat model to understand a request.
2. A LangChain retriever to search knowledge documents.
3. LangChain tools to retrieve orders or issue refunds.
4. LangGraph nodes to coordinate execution.
5. Conditional edges to choose the next operation.
6. A checkpointer to preserve conversation state.
7. Interrupts to request approval before sensitive actions.

### 1.3 When to use LangGraph

Use a simple Runnable pipeline when the workflow is mostly linear.

Use a higher-level LangChain agent when its built-in agent execution model satisfies the requirements.

Use LangGraph when the application needs explicit state transitions, conditional routing, cycles, persistence, recovery, human approval, or complex multi-agent coordination.

---

## 2. Installation and Environment Setup

### 2.1 Install LangGraph and LangChain

```bash
pip install -U langgraph langchain langchain-openai
```

For development:

```bash
pip install -U pytest pytest-asyncio python-dotenv
```

For PostgreSQL-backed checkpointing, install the appropriate PostgreSQL checkpointer package separately.

### 2.2 Environment variables

Create `.env`:

```env
OPENAI_API_KEY=your-api-key

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=langgraph-integration
```

Load environment variables:

```python
from dotenv import load_dotenv

load_dotenv()
```

### 2.3 Verify installation

```python
import langgraph
import langchain
import langchain_core

print("LangGraph:", langgraph.__file__)
print("LangChain:", langchain.__file__)
print("LangChain Core:", langchain_core.__file__)
```

Use compatible package versions and lock dependencies in production.

---

## 3. LangGraph Core Architecture

LangGraph is built around three primary concepts:

1. State.
2. Nodes.
3. Edges.

A compiled graph also has an execution runtime responsible for scheduling nodes, applying state updates, handling transitions, and coordinating persistence.

### 3.1 State

State represents the information shared across graph execution.

It may contain:

- User input.
- Conversation messages.
- Retrieved documents.
- Tool results.
- Intermediate calculations.
- Execution status.
- Approval decisions.
- Error information.

Example:

```python
from typing_extensions import TypedDict

class ApplicationState(TypedDict):
    question: str
    answer: str
```

### 3.2 Nodes

Nodes are functions that execute individual workflow steps.

A node generally:

1. Receives the current state.
2. Performs an operation.
3. Returns state updates.

```python
def process_question(state: ApplicationState):
    question = state["question"]

    return {
        "answer": f"Processed: {question}"
    }
```

A node can also receive execution configuration or runtime context when needed.

### 3.3 Edges

Edges determine how execution moves between nodes.

There are several important types:

- Normal edges.
- Conditional edges.
- Entry and terminal edges.
- Dynamic transitions returned through `Command`.

### 3.4 Graph lifecycle

```text
Define State
    |
    v
Create StateGraph
    |
    v
Register Nodes
    |
    v
Connect Edges
    |
    v
Compile Graph
    |
    v
Invoke / Stream
    |
    v
Update State
    |
    v
Follow Next Edge
    |
    v
Reach END
```

A graph is defined using a builder and compiled into an executable graph.

---

## 4. State Management

State is one of the most important concepts in LangGraph.

Unlike a simple sequence of function calls, graph nodes communicate through shared state.

### 4.1 Define state using TypedDict

```python
from typing_extensions import TypedDict

class ResearchState(TypedDict):
    topic: str
    research: str
    summary: str
```

### 4.2 Read state inside nodes

```python
def research_node(state: ResearchState):
    topic = state["topic"]

    research = f"Research results for {topic}"

    return {
        "research": research
    }
```

### 4.3 Update state

```python
def summarize_node(state: ResearchState):
    research = state["research"]

    return {
        "summary": f"Summary: {research}"
    }
```

A node normally returns a partial state update rather than reconstructing the entire state.

### 4.4 Build a state graph

```python
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

class ResearchState(TypedDict):
    topic: str
    research: str
    summary: str

def research_node(state: ResearchState):
    return {
        "research": f"Researching {state['topic']}"
    }

def summarize_node(state: ResearchState):
    return {
        "summary": f"Summary of {state['research']}"
    }

builder = StateGraph(ResearchState)

builder.add_node("research", research_node)
builder.add_node("summarize", summarize_node)

builder.add_edge(START, "research")
builder.add_edge("research", "summarize")
builder.add_edge("summarize", END)

graph = builder.compile()

result = graph.invoke({
    "topic": "LangGraph",
})

print(result["summary"])
```

### 4.5 Why state schemas matter

A well-designed state schema makes workflow behavior predictable.

Avoid using one enormous state object containing every possible field.

Instead:

- Store only information required by the workflow.
- Use meaningful field names.
- Define appropriate reducers.
- Separate user input from trusted runtime context.
- Avoid storing secrets.
- Validate external data before adding it to state.

---

## 5. State Reducers

A reducer determines how updates are combined with existing state.

This becomes particularly important when multiple nodes update the same field.

### 5.1 Default state update behavior

Without a custom reducer, state updates generally replace the corresponding value.

Example:

```python
from typing_extensions import TypedDict

class State(TypedDict):
    result: str
```

A node returning:

```python
return {
    "result": "New value"
}
```

updates the `result` field.

### 5.2 Why reducers are needed

Suppose a workflow has two parallel nodes that produce separate findings.

```text
             START
               |
         +-----+-----+
         |           |
         v           v
      Node A       Node B
         |           |
         +-----+-----+
               |
               v
           Combine
```

Both nodes need to contribute to the same collection.

A reducer can combine the updates.

### 5.3 Use `operator.add`

```python
import operator

from typing import Annotated
from typing_extensions import TypedDict

class ResearchState(TypedDict):
    findings: Annotated[list[str], operator.add]
```

Now list updates are appended through the reducer.

### 5.4 Custom reducer

```python
def merge_unique(
    existing: list[str],
    new: list[str],
) -> list[str]:
    return list(dict.fromkeys(existing + new))
```

Use it:

```python
from typing import Annotated
from typing_extensions import TypedDict

class ResearchState(TypedDict):
    findings: Annotated[list[str], merge_unique]
```

A custom reducer should be deterministic and safe when graph execution is retried or replayed.

### 5.5 Reducer design considerations

- Understand whether the reducer replaces or combines values.
- Ensure parallel updates have well-defined behavior.
- Avoid mutation of shared input objects.
- Make reducers deterministic.
- Consider ordering requirements.
- Handle duplicate values.
- Avoid reducers that depend on external side effects.

---

## 6. Message State and Conversation Management

Conversational workflows usually require a message collection rather than a single text field.

LangGraph provides `MessagesState` and the `add_messages` reducer.

### 6.1 MessagesState

```python
from langgraph.graph import MessagesState

class ChatState(MessagesState):
    user_id: str
```

`MessagesState` provides a message-list state field with message-aware merging behavior.

### 6.2 Use add_messages directly

```python
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

### 6.3 Add messages

```python
from langchain_core.messages import HumanMessage, AIMessage

initial_state = {
    "messages": [
        HumanMessage(
            content="Explain LangGraph."
        )
    ]
}
```

A node can append an assistant message:

```python
def response_node(state: ChatState):
    return {
        "messages": [
            AIMessage(
                content="LangGraph is a graph-based orchestration runtime."
            )
        ]
    }
```

### 6.4 Why add_messages is important

It supports message-aware merging and message identity handling rather than blindly concatenating every message list.

This is useful for:

- Conversation history.
- Tool-call messages.
- Tool responses.
- Message updates.
- Agent loops.

### 6.5 Message types

| Message           | Purpose                         |
| ----------------- | ------------------------------- |
| `SystemMessage` | Instructions and system context |
| `HumanMessage`  | User input                      |
| `AIMessage`     | Assistant response              |
| `ToolMessage`   | Tool execution result           |
| `ChatMessage`   | Message with an explicit role   |

LangChain message objects can be used directly inside LangGraph state.

---

## 7. Nodes in Depth

A node represents one unit of graph execution.

### 7.1 Simple node

```python
def validate_node(state):
    question = state["question"]

    if not question.strip():
        return {
            "status": "invalid"
        }

    return {
        "status": "valid"
    }
```

### 7.2 Node with model integration

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

def generate_node(state):
    response = model.invoke(
        state["question"]
    )

    return {
        "answer": response.content
    }
```

### 7.3 Node with Runnable integration

A node can invoke an existing LangChain Runnable.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer clearly and accurately."
    ),
    (
        "human",
        "{question}"
    ),
])

chain = prompt | model

def answer_node(state):
    response = chain.invoke({
        "question": state["question"]
    })

    return {
        "answer": response.content
    }
```

This is one of the most common integration patterns.

### 7.4 Async nodes

Nodes can be asynchronous.

```python
async def fetch_node(state):
    result = await external_client.fetch(
        state["query"]
    )

    return {
        "result": result
    }
```

Use native asynchronous dependencies when possible.

### 7.5 Node with execution configuration

A node can receive `config` for tags, metadata, callbacks, and execution configuration.

```python
def processing_node(state, config):
    configurable = config.get(
        "configurable",
        {}
    )

    request_id = configurable.get(
        "request_id"
    )

    return {
        "request_id": request_id
    }
```

### 7.6 Node with runtime context

Use runtime context for dependencies and trusted application-level information that should not be treated as ordinary graph state.

For example:

- Authenticated user ID.
- Tenant ID.
- Database connection.
- Model selection.
- Application configuration.

Runtime context is distinct from graph state and should be validated by the application.

---

## 8. Edges and Workflow Routing

Edges determine execution order.

### 8.1 Normal edges

```python
builder.add_edge(
    "retrieve",
    "generate",
)
```

This means the graph moves from `retrieve` to `generate` after the first node completes.

### 8.2 Entry edge

```python
builder.add_edge(
    START,
    "retrieve",
)
```

`START` represents the graph's entry point.

### 8.3 Terminal edge

```python
builder.add_edge(
    "generate",
    END,
)
```

`END` represents graph completion.

### 8.4 Multiple outgoing edges

A node can have multiple outgoing transitions, including parallel branches.

Use explicit routing or appropriate fan-out/fan-in patterns when execution order and synchronization matter.

Do not assume that multiple normal outgoing edges mean an exclusive choice.

### 8.5 Conditional edges

Conditional edges select the next node according to a routing function.

```python
def route_question(state):
    if state["question"].startswith("search:"):
        return "search"

    return "answer"
```

Connect them:

```python
builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "search": "search",
        "answer": "answer",
    },
)
```

The mapping translates routing values into graph destinations.

### 8.6 Conditional routing architecture

```text
                 START
                    |
                    v
                 Classify
                    |
             Conditional Route
               /         \
              /           \
             v             v
          Search         Direct
             |             |
             v             v
          Generate       Generate
              \           /
               \         /
                    v
                   END
```

### 8.7 Dynamic routing with Command

`Command` allows a node to update state and select the next destination in one operation.

```python
from typing import Literal

from langgraph.types import Command

def approval_router(state) -> Command[
    Literal["execute", "reject"]
]:
    if state["approved"]:
        return Command(
            update={
                "status": "approved"
            },
            goto="execute",
        )

    return Command(
        update={
            "status": "rejected"
        },
        goto="reject",
    )
```

Use `Command` when state updates and dynamic routing belong together.

Do not accidentally combine a `Command`-based route with a separate unconditional outgoing edge that causes an unintended additional transition.

---

## 9. Building Conditional Workflows

A common workflow includes classification, retrieval, generation, and response validation.

### 9.1 Complete example

```python
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

class WorkflowState(TypedDict):
    question: str
    category: str
    context: str
    answer: str

def classify_node(state: WorkflowState):
    question = state["question"].lower()

    if "langgraph" in question:
        category = "technical"

    else:
        category = "general"

    return {
        "category": category
    }

def route_node(state: WorkflowState):
    if state["category"] == "technical":
        return "retrieve"

    return "direct"

def retrieve_node(state: WorkflowState):
    return {
        "context": "LangGraph provides graph-based orchestration."
    }

def direct_node(state: WorkflowState):
    return {
        "answer": "Please provide more details about your question."
    }

def generate_node(state: WorkflowState):
    return {
        "answer": (
            f"Question: {state['question']}\n"
            f"Context: {state['context']}"
        )
    }

builder = StateGraph(WorkflowState)

builder.add_node("classify", classify_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("direct", direct_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_node,
    {
        "retrieve": "retrieve",
        "direct": "direct",
    },
)

builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

builder.add_edge("direct", END)

graph = builder.compile()

result = graph.invoke({
    "question": "Explain LangGraph architecture."
})

print(result["answer"])
```

This example uses deterministic classification to demonstrate graph routing. A production workflow can replace it with a model-based classifier.

---

## 10. Integrating LangChain Agents with LangGraph

LangChain agents and LangGraph are closely connected.

Modern LangChain agents are built on LangGraph's execution runtime.

This means a developer can use a high-level agent API without manually implementing every graph node and transition.

### 10.1 Create an agent using LangChain

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Replace with a real weather service.
    return f"Weather information for {city} is unavailable."

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt=(
        "You are a helpful assistant. "
        "Use tools when necessary."
    ),
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is the weather in Mumbai?"
        }
    ]
})

print(result["messages"][-1].content)
```

The agent manages its internal model/tool execution loop through the LangGraph runtime.

### 10.2 When to use create_agent

Use `create_agent` when:

- A conventional tool-calling agent is sufficient.
- You want a higher-level agent interface.
- You do not need to define every execution transition yourself.
- You want to use LangChain tools and model integrations.

### 10.3 When to build a custom StateGraph

Use a custom graph when:

- You need explicit workflow stages.
- You need different execution paths.
- You need custom approval logic.
- You need deterministic processing around model calls.
- You need parallel branches.
- You need multiple specialized agents.
- You need custom recovery behavior.

### 10.4 Relationship between agent and graph

```text
              LangChain create_agent
                       |
                       v
                 Agent Runtime
                       |
                       v
                   LangGraph
                       |
             +---------+---------+
             |                   |
             v                   v
          Model Node          Tool Node
             |                   |
             v                   v
          AIMessage           ToolMessage
             |                   |
             +---------+---------+
                       |
                       v
                Continue or Finish
```

---

## 11. Tool Integration with ToolNode

LangGraph provides `ToolNode` for executing LangChain tools inside a graph.

### 11.1 Define tools

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

tools = [
    multiply,
    add,
]
```

### 11.2 Bind tools to a model

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

model_with_tools = model.bind_tools(tools)
```

### 11.3 Create the agent graph

```python
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

def assistant_node(state: MessagesState):
    response = model_with_tools.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }

builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    tools_condition,
)

builder.add_edge("tools", "assistant")

graph = builder.compile()
```

### 11.4 Execute

```python
result = graph.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Calculate 20 multiplied by 5."
        }
    ]
})

print(result["messages"][-1].content)
```

The graph follows this execution cycle:

```text
        START
          |
          v
       Assistant
          |
          v
     Tool Required?
        /     \
      Yes      No
       |        |
       v        v
     Tools     END
       |
       v
   Assistant
       |
       v
   Tool Required?
```

### 11.5 Tool execution security

ToolNode handles tool execution, but it does not replace application authorization.

For sensitive operations:

- Authenticate the user.
- Validate arguments.
- Enforce permissions.
- Restrict available tools.
- Require human approval when necessary.
- Validate tool results.
- Make side effects idempotent.

---

## 12. Integrating RAG with LangGraph

LangGraph can orchestrate a complete Retrieval-Augmented Generation workflow.

A typical RAG workflow includes:

1. Query validation.
2. Query rewriting.
3. Retrieval.
4. Document filtering.
5. Reranking.
6. Answer generation.
7. Grounding validation.
8. Retry or fallback.

### 12.1 RAG architecture

```text
                  User Question
                        |
                        v
                 Query Analysis
                        |
                        v
                 Query Rewriting
                        |
                        v
                    Retrieval
                        |
                        v
                   Reranking
                        |
                        v
                  Context Builder
                        |
                        v
                  Chat Model
                        |
                        v
                 Answer Validation
                        |
                 +------+------+
                 |             |
              Grounded      Not Grounded
                 |             |
                 v             v
               END         Retry / Fallback
```

### 12.2 Define RAG state

```python
from typing_extensions import TypedDict

class RAGState(TypedDict):
    question: str
    documents: list
    context: str
    answer: str
    grounded: bool
```

### 12.3 Configure a retriever

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content=(
            "LangGraph is a stateful graph-based "
            "orchestration framework."
        ),
        metadata={
            "source": "langgraph-guide"
        },
    ),
    Document(
        page_content=(
            "LangChain provides model, tool, "
            "prompt, and retrieval abstractions."
        ),
        metadata={
            "source": "langchain-guide"
        },
    ),
]

# Demonstration only: use a real vector store or
# production retriever for semantic retrieval.
```

For a real vector-store retriever:

```python
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 4
    }
)
```

Here, `vector_store` must be a configured and populated vector-store instance.

### 12.4 Build RAG nodes

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

def retrieve_node(state: RAGState):
    results = retriever.invoke(
        state["question"]
    )

    return {
        "documents": results
    }

def context_node(state: RAGState):
    context = "\n\n".join(
        document.page_content
        for document in state["documents"]
    )

    return {
        "context": context
    }

def generate_node(state: RAGState):
    prompt = (
        "Answer using the supplied context. "
        "If the context is insufficient, say so.\n\n"
        f"Context:\n{state['context']}\n\n"
        f"Question:\n{state['question']}"
    )

    response = model.invoke(prompt)

    return {
        "answer": response.content
    }
```

### 12.5 Build the graph

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(RAGState)

builder.add_node("retrieve", retrieve_node)
builder.add_node("context", context_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "context")
builder.add_edge("context", "generate")
builder.add_edge("generate", END)

rag_graph = builder.compile()
```

Execute:

```python
result = rag_graph.invoke({
    "question": "What is LangGraph?"
})

print(result["answer"])
```

### 12.6 Advanced RAG routing

A more advanced workflow can add:

- Query classification.
- Hybrid retrieval.
- Query decomposition.
- Multiple retrievers.
- Reranking.
- Context compression.
- Citation generation.
- Grounding checks.
- Retrieval retries.
- Human review.

Use explicit graph transitions for these stages rather than hiding every operation inside one large node.

---

## 13. Cycles and Iterative Workflows

Unlike a simple linear pipeline, LangGraph supports cycles.

Cycles are useful for:

- Agent tool loops.
- Iterative reasoning workflows.
- Retrieval refinement.
- Code generation and testing.
- Answer quality improvement.
- Multi-stage validation.

### 13.1 Example: iterative answer refinement

```text
       START
         |
         v
      Generate
         |
         v
      Evaluate
         |
    Conditional
      /     \
     /       \
  Pass      Fail
   |          |
   v          v
  END      Refine
              |
              v
           Generate
```

### 13.2 Implement a cycle

```python
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

class RefinementState(TypedDict):
    question: str
    answer: str
    attempts: int
    quality: str

def generate_node(state: RefinementState):
    return {
        "answer": (
            f"Draft answer for: {state['question']}"
        ),
        "attempts": state["attempts"] + 1,
    }

def evaluate_node(state: RefinementState):
    if len(state["answer"]) > 40:
        quality = "pass"
    else:
        quality = "retry"

    return {
        "quality": quality
    }

def route_quality(state: RefinementState):
    if state["quality"] == "pass":
        return "end"

    if state["attempts"] >= 3:
        return "end"

    return "generate"

builder = StateGraph(RefinementState)

builder.add_node("generate", generate_node)
builder.add_node("evaluate", evaluate_node)

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")

builder.add_conditional_edges(
    "evaluate",
    route_quality,
    {
        "generate": "generate",
        "end": END,
    },
)

graph = builder.compile()

result = graph.invoke({
    "question": "Explain graph orchestration.",
    "answer": "",
    "attempts": 0,
    "quality": "",
})

print(result)
```

### 13.3 Prevent infinite loops

Every cyclic workflow should have:

- Maximum iteration limits.
- Termination conditions.
- Retry limits.
- Failure handling.
- Timeout controls.
- Observability.
- A defined fallback.

Do not assume that a graph will terminate merely because its nodes execute successfully.

---

## 14. Parallel Execution and Fan-Out/Fan-In

LangGraph supports parallel execution through graph scheduling.

### 14.1 Parallel architecture

```text
                START
                  |
                  v
              Dispatcher
                  |
          +-------+-------+
          |       |       |
          v       v       v
       Research  Search  Analysis
          |       |       |
          +-------+-------+
                  |
                  v
               Combine
                  |
                  v
                 END
```

### 14.2 Parallel nodes

```python
import operator

from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

class ResearchState(TypedDict):
    topic: str
    results: Annotated[list[str], operator.add]
    summary: str

def research_a(state: ResearchState):
    return {
        "results": [
            f"Research A: {state['topic']}"
        ]
    }

def research_b(state: ResearchState):
    return {
        "results": [
            f"Research B: {state['topic']}"
        ]
    }

def combine_node(state: ResearchState):
    combined = "\n".join(
        state["results"]
    )

    return {
        "summary": combined
    }

builder = StateGraph(ResearchState)

builder.add_node("research_a", research_a)
builder.add_node("research_b", research_b)
builder.add_node("combine", combine_node)

builder.add_edge(START, "research_a")
builder.add_edge(START, "research_b")

builder.add_edge(
    ["research_a", "research_b"],
    "combine",
)

builder.add_edge("combine", END)

graph = builder.compile()

result = graph.invoke({
    "topic": "AI agents",
    "results": [],
})

print(result["summary"])
```

The two research nodes can execute in parallel.

### 14.3 Parallel execution considerations

- Use reducers for shared state fields.
- Avoid concurrent writes to external resources without coordination.
- Limit the number of concurrent requests.
- Handle partial failures.
- Design fan-in nodes to handle missing or incomplete results.
- Keep output ordering deterministic if required.

---

## 15. Subgraphs and Modular Workflow Design

A subgraph is a compiled graph used inside another graph.

Subgraphs are useful when a workflow has independent logical sections.

Examples:

- Research subgraph.
- Retrieval subgraph.
- Verification subgraph.
- Planning subgraph.
- Specialized agent subgraph.

### 15.1 Parent and child architecture

```text
                 Parent Graph
                      |
             +--------+--------+
             |                 |
             v                 v
        Research Node      Review Node
             |
             v
         Research
          Subgraph
             |
       +-----+-----+
       |           |
       v           v
    Search       Analyze
       |           |
       +-----+-----+
             |
             v
           Merge
             |
             v
        Parent State
```

### 15.2 Build a child graph

```python
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

class ResearchState(TypedDict):
    topic: str
    findings: str

def search_node(state: ResearchState):
    return {
        "findings": f"Findings about {state['topic']}"
    }

child_builder = StateGraph(ResearchState)

child_builder.add_node("search", search_node)

child_builder.add_edge(START, "search")
child_builder.add_edge("search", END)

research_graph = child_builder.compile()
```

### 15.3 Integrate into a parent graph

```python
class ApplicationState(TypedDict):
    topic: str
    findings: str
    final_answer: str

def finalize_node(state: ApplicationState):
    return {
        "final_answer": (
            f"Final result: {state['findings']}"
        )
    }

parent_builder = StateGraph(ApplicationState)

parent_builder.add_node(
    "research",
    research_graph,
)

parent_builder.add_node(
    "finalize",
    finalize_node,
)

parent_builder.add_edge(START, "research")
parent_builder.add_edge("research", "finalize")
parent_builder.add_edge("finalize", END)

parent_graph = parent_builder.compile()
```

The child graph's input and output state schemas must be compatible with the parent node's expected state interface.

### 15.4 Shared state versus separate state

Subgraphs can use:

- Shared state schemas.
- Different internal state schemas.
- Input and output transformations.

Use separate state when the child workflow should have an independent internal representation.

Use shared state when parent and child nodes need to communicate through the same state structure.

---

## 16. Persistence and Checkpointing

Persistence is one of LangGraph's most important capabilities.

A checkpointer saves graph state during execution.

This enables:

- Conversation continuity.
- Recovery after failures.
- Human approval workflows.
- Resuming interrupted execution.
- Time travel.
- Inspection of prior execution states.

### 16.1 What is a checkpoint?

A checkpoint is a persisted snapshot of graph state at an execution boundary.

A thread represents a sequence of related checkpoints.

```text
Thread: conversation-101

Checkpoint 1
    |
    v
Checkpoint 2
    |
    v
Checkpoint 3
    |
    v
Checkpoint 4
```

A checkpoint is not merely a conversation transcript. It can contain the complete persisted graph state and associated execution metadata.

### 16.2 Checkpointer versus store

| Checkpointer                  | Store                                      |
| ----------------------------- | ------------------------------------------ |
| Persists graph state          | Persists application-defined data          |
| Usually thread-scoped         | Can be shared across threads               |
| Supports workflow resumption  | Supports long-term application memory      |
| Used for execution continuity | Used for reusable user or application data |
| Captures graph checkpoints    | Stores key-value records                   |

An application may use both.

### 16.3 In-memory checkpointer

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)
```

In-memory persistence is useful for local development and tests.

It is not durable across process restarts.

### 16.4 Thread ID

A thread ID identifies the execution thread whose checkpointed state should be loaded or updated.

```python
config = {
    "configurable": {
        "thread_id": "conversation-101"
    }
}
```

Use the same thread ID to continue the same conversation.

Use a different thread ID to start an independent thread.

### 16.5 Execute with persistence

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "user-session-001"
    }
}

first_result = graph.invoke(
    {
        "question": "What is LangGraph?"
    },
    config=config,
)
```

The graph can subsequently be invoked with additional input using the same thread configuration.

The correct input shape depends on the graph's state schema.

### 16.6 Multi-turn conversation

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver

from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

def chatbot(state: MessagesState):
    response = model.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }

builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "conversation-001"
    }
}

first = graph.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "My name is Himanshu."
            }
        ]
    },
    config=config,
)

second = graph.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What is my name?"
            }
        ]
    },
    config=config,
)

print(second["messages"][-1].content)
```

The checkpointer preserves the message state associated with the thread.

### 16.7 Production checkpointers

For production, select a durable persistence implementation appropriate to the infrastructure.

Common choices include:

- PostgreSQL.
- SQLite for suitable single-instance use cases.
- Other supported persistence backends.

Example package installation:

```bash
pip install langgraph-checkpoint-postgres
```

The exact saver initialization and database setup should follow the package's current documentation.

Do not use an in-memory checkpointer as the sole persistence mechanism for a multi-instance production service.

### 16.8 Checkpoint inspection

LangGraph exposes graph state inspection APIs.

```python
snapshot = graph.get_state(config)

print(snapshot.values)
print(snapshot.next)
print(snapshot.config)
```

The snapshot can help inspect:

- Current state values.
- Pending nodes.
- Checkpoint metadata.
- Execution configuration.

Check the current API reference for additional history and checkpoint inspection methods.

### 16.9 Long-term memory with stores

A store is appropriate for information that must persist across multiple threads.

Examples:

- User preferences.
- Saved profile facts.
- Application settings.
- Shared knowledge.
- Durable business records.

Conceptual example:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

store.put(
    ("users", "user-101"),
    "preferences",
    {
        "theme": "dark",
        "language": "English",
    },
)

item = store.get(
    ("users", "user-101"),
    "preferences",
)

print(item.value)
```

The in-memory store is for demonstration. Production applications should use an appropriate durable store.

---

## 17. Human-in-the-Loop Workflows

Human-in-the-loop (HITL) workflows allow execution to pause for human review or approval.

Common applications:

- Financial transactions.
- Refund processing.
- Sending emails.
- Publishing content.
- Deleting records.
- Updating production systems.
- Approving sensitive tool calls.

### 17.1 HITL architecture

```text
           User Request
                |
                v
          Prepare Action
                |
                v
          Approval Node
                |
                v
             Interrupt
                |
                v
          Human Review
                |
          +-----+-----+
          |           |
        Approve      Reject
          |           |
          v           v
       Execute       Stop
          |
          v
          END
```

### 17.2 Dynamic interrupt

LangGraph provides the `interrupt()` function.

An interrupt pauses graph execution and surfaces a payload to the caller.

```python
from langgraph.types import interrupt

def approval_node(state):
    approved = interrupt(
        {
            "action": "issue_refund",
            "amount": state["amount"],
            "message": "Approve this refund?"
        }
    )

    return {
        "approved": approved
    }
```

### 17.3 Requirements for interrupts

A working interrupt workflow requires:

1. A checkpointer.
2. A stable thread ID.
3. An interrupt inside a node.
4. An external process to collect human input.
5. A resume operation using `Command`.

The interrupt payload must be serializable by the persistence mechanism.

### 17.4 Resume using Command

```python
from langgraph.types import Command

config = {
    "configurable": {
        "thread_id": "approval-001"
    }
}

result = graph.invoke(
    {
        "amount": 500,
    },
    config=config,
)

print(result.get("__interrupt__"))
```

After a human approves:

```python
result = graph.invoke(
    Command(
        resume=True
    ),
    config=config,
)
```

Use the same thread ID used when execution was interrupted.

### 17.5 Complete approval example

```python
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class ApprovalState(TypedDict):
    amount: float
    approved: bool
    status: str

def approval_node(state: ApprovalState):
    approved = interrupt({
        "amount": state["amount"],
        "question": "Approve this payment?"
    })

    return {
        "approved": approved
    }

def execute_node(state: ApprovalState):
    if not state["approved"]:
        return {
            "status": "rejected"
        }

    # Replace with a real, authorized payment operation.
    return {
        "status": "approved_for_execution"
    }

def route_approval(state: ApprovalState):
    if state["approved"]:
        return "execute"

    return "finish"

builder = StateGraph(ApprovalState)

builder.add_node("approval", approval_node)
builder.add_node("execute", execute_node)

builder.add_edge(START, "approval")

builder.add_conditional_edges(
    "approval",
    route_approval,
    {
        "execute": "execute",
        "finish": END,
    },
)

builder.add_edge("execute", END)

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "payment-001"
    }
}

result = graph.invoke(
    {
        "amount": 500,
        "approved": False,
        "status": "pending",
    },
    config=config,
)

print(result.get("__interrupt__"))

# Human approval received from an external interface.
result = graph.invoke(
    Command(resume=True),
    config=config,
)

print(result["status"])
```

### 17.6 Important interrupt behavior

When a node resumes after an interrupt, the node restarts from its beginning.

Code before the interrupt can therefore execute again.

This has important implications for side effects.

Avoid performing a payment, sending an email, or modifying a record before an interrupt unless the operation is safely idempotent.

### 17.7 Approval security

Never trust a model-generated approval value.

The approval must come from an authenticated and authorized human or trusted approval service.

Validate:

- Approver identity.
- Permission level.
- Requested action.
- Resource ownership.
- Approval expiration.
- Duplicate approval submissions.

---

## 18. Streaming in LangGraph

LangGraph supports several forms of streaming.

### 18.1 Streaming categories

| Mode         | Purpose                               |
| ------------ | ------------------------------------- |
| `updates`  | Stream node state updates             |
| `values`   | Stream complete graph state values    |
| `messages` | Stream model message chunks           |
| `custom`   | Stream application-defined data       |
| `debug`    | Stream detailed execution information |

Available modes and options depend on the installed LangGraph version.

### 18.2 Stream state updates

```python
for update in graph.stream(
    input_data,
    stream_mode="updates",
):
    print(update)
```

Each update describes state changes produced during execution.

### 18.3 Stream complete state

```python
for state in graph.stream(
    input_data,
    stream_mode="values",
):
    print(state)
```

This is useful when a consumer needs the evolving state rather than only individual node updates.

### 18.4 Stream model messages

```python
for message_chunk, metadata in graph.stream(
    input_data,
    stream_mode="messages",
):
    print(message_chunk.content)
```

Message streaming is useful for user-facing token output.

The graph must contain a model invocation that supports streaming.

### 18.5 Stream multiple modes

```python
for chunk in graph.stream(
    input_data,
    stream_mode=["updates", "messages"],
):
    print(chunk)
```

The returned structure depends on the selected stream mode and API version.

### 18.6 Async streaming

```python
async for chunk in graph.astream(
    input_data,
    stream_mode="updates",
):
    print(chunk)
```

### 18.7 Streaming architecture

```text
            Client Request
                  |
                  v
             Graph Runtime
                  |
          +-------+-------+
          |               |
          v               v
        Node A           Node B
          |               |
          v               v
       State Update    Model Tokens
          |               |
          +-------+-------+
                  |
                  v
             Stream Events
                  |
                  v
             Client UI
```

### 18.8 Production streaming considerations

- Handle partial output.
- Distinguish final results from intermediate updates.
- Handle client disconnection.
- Support cancellation.
- Avoid exposing internal state.
- Apply backpressure where required.
- Track execution identifiers.
- Handle interrupt events.
- Ensure the UI can recover from a disconnected stream.

---

## 19. Runtime Context and Dependency Injection

Graph state is not the correct place for every piece of information.

Runtime context provides a way to pass dependencies and trusted application context into graph execution.

### 19.1 State versus context

| Graph state          | Runtime context           |
| -------------------- | ------------------------- |
| Workflow data        | Execution dependencies    |
| User questions       | Database connections      |
| Retrieved documents  | Trusted tenant identity   |
| Generated answers    | Application configuration |
| Approval status      | Service clients           |
| Usually checkpointed | Not ordinary graph state  |

### 19.2 Define runtime context

```python
from dataclasses import dataclass

@dataclass
class Context:
    user_id: str
    tenant_id: str
```

### 19.3 Read runtime context

```python
from langgraph.runtime import Runtime

def user_node(state, runtime: Runtime[Context]):
    context = runtime.context

    return {
        "message": (
            f"Processing request for {context.user_id}"
        )
    }
```

### 19.4 Compile and invoke

```python
graph = builder.compile()

result = graph.invoke(
    input_data,
    context=Context(
        user_id="user-101",
        tenant_id="tenant-001",
    ),
)
```

This example assumes the graph was built with the corresponding context schema.

Use trusted application code to construct the context. Never accept privileged context values directly from an untrusted model response.

---

## 20. Command, Send, and Advanced Control Flow

LangGraph provides control-flow primitives beyond normal edges.

### 20.1 Command

`Command` combines state updates with dynamic routing.

```python
from langgraph.types import Command

def router(state):
    return Command(
        update={
            "status": "processing"
        },
        goto="process",
    )
```

Useful for:

- Dynamic branching.
- Conditional node transitions.
- Returning state updates with routing.
- Sending control to a subgraph or other graph destination where supported.

### 20.2 Send

`Send` supports dynamic fan-out to a node with a specific input.

This is useful when the number of tasks is determined at runtime.

For example, a research workflow may split a topic into several subtopics and dispatch each to the same worker node.

Conceptually:

```text
              Planner
                 |
        +--------+--------+
        |        |        |
        v        v        v
      Send 1   Send 2   Send 3
        |        |        |
        v        v        v
      Worker   Worker   Worker
        |        |        |
        +--------+--------+
                 |
                 v
               Merge
```

Example:

```python
from typing import Annotated
import operator

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class State(TypedDict):
    topics: list[str]
    results: Annotated[list[str], operator.add]

def worker(state):
    topic = state["topic"]

    return {
        "results": [
            f"Completed: {topic}"
        ]
    }

def dispatch(state):
    return [
        Send(
            "worker",
            {
                "topic": topic
            },
        )
        for topic in state["topics"]
    ]
```

The worker can use its own input schema:

```python
class WorkerState(TypedDict):
    topic: str
```

Connect the graph:

```python
builder = StateGraph(State)

builder.add_node("worker", worker)

builder.add_conditional_edges(
    START,
    dispatch,
)

builder.add_edge("worker", END)

graph = builder.compile()
```

The parent state uses a reducer to combine worker results.

### 20.3 Command versus Send

| Command                            | Send                             |
| ---------------------------------- | -------------------------------- |
| Updates state and controls routing | Dispatches work to a node        |
| Useful for dynamic transitions     | Useful for dynamic fan-out       |
| Can choose the next destination    | Can create multiple worker tasks |
| Supports workflow control          | Supports map-reduce patterns     |

---

## 21. Error Handling, Retries, and Timeouts

Production workflows must account for failures.

### 21.1 Common failures

- Model provider unavailable.
- Rate-limit responses.
- Database connection failures.
- Invalid tool arguments.
- Retriever timeout.
- Malformed model output.
- Node execution exceptions.
- External API errors.
- Serialization failures.

### 21.2 Retry policy

LangGraph provides node retry configuration through `RetryPolicy`.

```python
from langgraph.graph import StateGraph
from langgraph.types import RetryPolicy

builder = StateGraph(State)

builder.add_node(
    "retrieve",
    retrieve_node,
    retry_policy=RetryPolicy(
        max_attempts=3,
    ),
)
```

The precise retry configuration can include additional controls such as exception filtering and backoff behavior.

Only retry errors that are plausibly transient.

### 21.3 Timeout policy

Where supported by the installed runtime, node timeout configuration can bound execution time.

Example:

```python
from langgraph.types import TimeoutPolicy

builder.add_node(
    "external_call",
    external_call_node,
    timeout=TimeoutPolicy(
        run_timeout=30,
    ),
)
```

Check the installed LangGraph version for supported timeout fields and runtime behavior.

External SDK timeouts should also be configured directly. A graph-level timeout does not replace dependency-level network timeouts.

### 21.4 Error handling architecture

```text
              Node Execution
                    |
                    v
                Operation
                    |
             +------+------+
             |             |
           Success        Error
             |             |
             v             v
          Continue      Classify
                           |
                  +--------+--------+
                  |                 |
               Transient        Permanent
                  |                 |
                  v                 v
                Retry          Handle Failure
                  |                 |
                  v                 v
                Recover          Fallback / END
```

### 21.5 Idempotency and side effects

Checkpointing and retries do not make external side effects automatically exactly-once.

A node may execute again after a failure or interruption.

For write operations:

- Use idempotency keys.
- Use database uniqueness constraints.
- Prefer safe upserts.
- Record completed operations.
- Separate preparation from execution.
- Keep side effects at clear execution boundaries.

---

## 22. Fault Tolerance and Durable Execution

Durable execution allows workflows to survive interruptions and recover from failures.

### 22.1 Super-steps

LangGraph schedules nodes in execution steps called super-steps.

Nodes that are ready at the same stage may execute concurrently.

Checkpoints are created at super-step boundaries.

### 22.2 Pending writes

LangGraph can persist completed node writes associated with an in-progress super-step.

This helps prevent successfully completed work from being unnecessarily repeated when another node in the same super-step fails.

### 22.3 Failure recovery

```text
             Graph Execution
                    |
                    v
                Super-step
                    |
          +---------+---------+
          |                   |
          v                   v
        Node A              Node B
          |                   |
          v                   v
       Success               Failure
          |                   |
          v                   v
     Pending Write       Error Handling
          |                   |
          +---------+---------+
                    |
                    v
                Recovery
                    |
                    v
             Resume Execution
```

### 22.4 Important distinction

Checkpointing provides durable graph state, but it does not automatically make external systems transactional.

For example, a payment API may have processed a request even if the graph failed before recording the result.

Use idempotency and reconciliation mechanisms to handle these cases.

---

## 23. Multi-Agent Architecture with LangGraph

LangGraph can orchestrate multiple specialized agents.

Each agent may use:

- A different model.
- A different set of tools.
- Different prompts.
- Different state.
- Different execution policies.

### 23.1 Multi-agent patterns

Common architectures include:

1. Supervisor and workers.
2. Sequential agents.
3. Parallel specialist agents.
4. Hierarchical agents.
5. Router-based agents.
6. Collaborative agents.
7. Critic and reviewer agents.

### 23.2 Supervisor architecture

```text
                  User
                   |
                   v
               Supervisor
                   |
         +---------+---------+
         |         |         |
         v         v         v
      Research   Coding   Analysis
       Agent     Agent     Agent
         |         |         |
         +---------+---------+
                   |
                   v
                Supervisor
                   |
                   v
                Finalizer
                   |
                   v
                  END
```

### 23.3 Specialist agent responsibilities

| Agent          | Responsibility                     |
| -------------- | ---------------------------------- |
| Supervisor     | Determines task allocation         |
| Research agent | Retrieves and analyzes information |
| Coding agent   | Produces or reviews code           |
| Analysis agent | Evaluates data and evidence        |
| Critic agent   | Identifies quality problems        |
| Finalizer      | Combines approved results          |

### 23.4 Supervisor routing

The supervisor can return a routing decision based on the task.

```python
from langgraph.types import Command
from typing import Literal

def supervisor(state) -> Command[
    Literal["research", "coding", "analysis", "finalize"]
]:
    task = state["task"].lower()

    if "research" in task:
        return Command(goto="research")

    if "code" in task:
        return Command(goto="coding")

    if "data" in task:
        return Command(goto="analysis")

    return Command(goto="finalize")
```

This is a deterministic routing example.

A model-driven supervisor can make routing decisions, but its output must be validated against an allowed set of destinations.

### 23.5 Multi-agent engineering concerns

- Define ownership of state fields.
- Prevent agents from overwriting unrelated data.
- Limit agent-to-agent loops.
- Restrict tool permissions.
- Use explicit termination criteria.
- Track token consumption per agent.
- Avoid unnecessary agent delegation.
- Validate shared outputs.
- Control parallel execution.

---

## 24. LangGraph Testing

Testing a graph requires more than testing individual node functions.

You must also validate transitions, state updates, persistence, interrupts, and recovery.

### 24.1 Unit tests

Test nodes independently.

```python
def test_generate_node():
    state = {
        "question": "Explain LangGraph",
        "answer": "",
    }

    result = generate_node(state)

    assert "answer" in result
```

### 24.2 Graph integration tests

```python
def test_graph_execution():
    result = graph.invoke({
        "question": "Explain LangGraph",
    })

    assert result["answer"]
```

### 24.3 Routing tests

Test each branch independently.

```python
def test_route_quality():
    assert route_quality({
        "quality": "pass",
        "attempts": 1,
    }) == "end"

    assert route_quality({
        "quality": "retry",
        "attempts": 1,
    }) == "generate"
```

### 24.4 Persistence tests

Verify that:

- State is saved.
- The same thread can resume.
- Different threads remain isolated.
- Checkpoints can be inspected.
- Interrupts survive process-level workflow boundaries when using durable persistence.

### 24.5 Interrupt tests

Verify:

- Execution pauses at the expected node.
- The interrupt payload is correct.
- Resume uses the same thread.
- Rejected approvals do not execute sensitive operations.
- Re-executed nodes do not duplicate side effects.

### 24.6 Mock model providers

Use fake models or mocked model clients to make tests deterministic.

Do not require live LLM API calls for every graph unit test.

### 24.7 Test matrix

| Test                | Expected result             |
| ------------------- | --------------------------- |
| Valid input         | Correct execution           |
| Invalid input       | Validation failure          |
| Conditional route A | Correct destination         |
| Conditional route B | Correct destination         |
| Tool success        | Tool result in state        |
| Tool failure        | Controlled error behavior   |
| Retry               | Bounded retry               |
| Timeout             | Execution terminates safely |
| Interrupt           | Execution pauses            |
| Resume              | Execution continues         |
| Checkpoint          | State persists              |
| Parallel execution  | Results combine correctly   |
| Cross-thread test   | State isolation             |

---

## 25. LangSmith Observability and LangGraph

LangSmith helps inspect and evaluate graph executions.

It can capture traces for:

- Graph runs.
- Node execution.
- Model calls.
- Tool execution.
- Retrieval.
- Errors.
- Latency.
- Token usage.

### 25.1 Enable tracing

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-key
LANGSMITH_PROJECT=langgraph-production
```

### 25.2 Add execution metadata

```python
config = {
    "configurable": {
        "thread_id": "thread-001"
    },
    "tags": [
        "production",
        "rag-workflow",
    ],
    "metadata": {
        "environment": "production",
        "workflow": "knowledge-assistant",
    },
}
```

Execute:

```python
result = graph.invoke(
    input_data,
    config=config,
)
```

### 25.3 Metrics to monitor

| Metric               | Purpose                         |
| -------------------- | ------------------------------- |
| Graph execution time | End-to-end latency              |
| Node execution time  | Identify bottlenecks            |
| Model latency        | Provider performance            |
| Tool latency         | External dependency performance |
| Retry count          | Reliability                     |
| Error rate           | Failure detection               |
| Token usage          | Model consumption               |
| Checkpoint latency   | Persistence performance         |
| Interrupt count      | Human approval activity         |
| Completion rate      | Workflow success                |

### 25.4 Production observability architecture

```text
                 Application
                      |
                      v
                LangGraph Runtime
                      |
          +-----------+-----------+
          |                       |
          v                       v
       Callbacks                Tracing
          |                       |
          v                       v
       Metrics                 LangSmith
          |                       |
          +-----------+-----------+
                      |
                      v
                Monitoring System
                      |
                      v
                  Alerting
```

---

## 26. Production Architecture

A production LangGraph application should separate API handling, workflow execution, persistence, and external integrations.

### 26.1 Reference architecture

```text
                         Client
                           |
                           v
                       API Gateway
                           |
                           v
                     Authentication
                           |
                           v
                    Application API
                           |
                           v
                     Graph Service
                           |
              +------------+------------+
              |            |            |
              v            v            v
           Model        Retriever      Tools
           Layer          Layer        Layer
              |            |            |
              v            v            v
          LLM APIs     Vector DB     External APIs
              |
              v
        LangGraph Runtime
              |
       +------+------+
       |             |
       v             v
  Checkpointer     Store
       |             |
       v             v
   PostgreSQL    Durable DB
       |
       v
    Monitoring
       |
       v
    LangSmith
```

### 26.2 Recommended backend structure

```text
langgraph-service/
│
├── app/
│   │
│   ├── api/
│   │   ├── routes/
│   │   │   ├── chat.py
│   │   │   ├── workflows.py
│   │   │   └── approvals.py
│   │   │
│   │   └── schemas/
│   │       ├── requests.py
│   │       └── responses.py
│   │
│   ├── graphs/
│   │   ├── chatbot/
│   │   │   ├── state.py
│   │   │   ├── nodes.py
│   │   │   ├── routing.py
│   │   │   └── graph.py
│   │   │
│   │   ├── rag/
│   │   │   ├── state.py
│   │   │   ├── nodes.py
│   │   │   └── graph.py
│   │   │
│   │   └── multi_agent/
│   │       ├── state.py
│   │       ├── supervisor.py
│   │       └── graph.py
│   │
│   ├── agents/
│   │   ├── research_agent.py
│   │   └── coding_agent.py
│   │
│   ├── tools/
│   │   ├── search.py
│   │   └── database.py
│   │
│   ├── integrations/
│   │   ├── models.py
│   │   ├── retrievers.py
│   │   └── vectorstores.py
│   │
│   ├── persistence/
│   │   ├── checkpointer.py
│   │   └── store.py
│   │
│   ├── services/
│   │   ├── graph_service.py
│   │   └── approval_service.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   └── main.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── workflows/
│
├── .env.example
├── pyproject.toml
└── README.md
```

### 26.3 Graph service responsibilities

The graph service should:

- Resolve authenticated users.
- Validate request input.
- Select the correct graph.
- Generate or validate thread IDs.
- Apply runtime context.
- Invoke or stream graph execution.
- Detect interrupts.
- Persist workflow state.
- Return a stable API response.

### 26.4 API and graph separation

Do not put graph construction inside every API request.

Compile graphs during application startup or through a controlled graph factory.

Reuse the compiled graph and configure per-request state through invocation configuration and runtime context.

---

## 27. Security and Isolation

LangGraph applications can execute tools, persist state, and interact with external services.

Security must be enforced at every boundary.

### 27.1 Thread isolation

A thread ID is a state lookup key, not an authorization mechanism.

Never allow a client to access another user's thread merely by guessing or submitting its identifier.

The server must verify:

```text
Authenticated User
       |
       v
Resolve Thread Ownership
       |
       v
Authorize Operation
       |
       v
Load Graph State
       |
       v
Execute Graph
```

### 27.2 State security

Do not place these values in graph state without a specific, justified need:

- API keys.
- Passwords.
- Access tokens.
- Private credentials.
- Unnecessary personal data.

Remember that state may be checkpointed and retained.

### 27.3 Tool security

- Apply server-side authorization.
- Validate tool arguments.
- Restrict high-impact operations.
- Use approval workflows.
- Enforce tenant boundaries.
- Log sensitive operations.
- Make side effects idempotent.

### 27.4 Checkpoint security

- Restrict database access.
- Encrypt data at rest where required.
- Use secure transport.
- Apply retention policies.
- Control access to checkpoint inspection.
- Avoid storing unnecessary sensitive data.
- Plan thread deletion and data lifecycle operations.

### 27.5 Prompt injection

Retrieved content and tool output are untrusted.

A malicious document may attempt to influence the agent to:

- Reveal secrets.
- Call unauthorized tools.
- Modify application state.
- Access another tenant.
- Execute harmful operations.

The graph must enforce security independently of model instructions.

---

## 28. Performance and Cost Optimization

### 28.1 Reduce unnecessary model calls

Use deterministic nodes for deterministic operations.

Examples:

- Input validation.
- Schema checks.
- Simple classification.
- Permission checks.
- Routing.
- Formatting.

Use LLM calls only when language understanding or generation is required.

### 28.2 Parallelize independent work

When tasks do not depend on one another, consider parallel graph branches.

Examples:

- Search multiple knowledge sources.
- Analyze independent documents.
- Call independent APIs.
- Run separate evaluation tasks.

### 28.3 Optimize state size

Large graph states can increase persistence and serialization overhead.

Avoid storing:

- Entire raw files unnecessarily.
- Large binary objects.
- Duplicate document content.
- Redundant intermediate model responses.

Store references to external objects where appropriate.

### 28.4 Manage conversation history

Long conversations can increase token usage.

Use:

- Message trimming.
- Summarization.
- Retrieval-based history.
- Selective state retention.

Do not discard messages required for tool-call consistency or application correctness.

### 28.5 Cache expensive operations

Potential cache targets:

- Embeddings.
- Retrieval results.
- Model outputs where safe.
- External API results.

Include relevant model, tenant, authorization, and data-version information in cache keys.

### 28.6 Performance metrics

Measure:

- Total graph latency.
- Node latency.
- Model token usage.
- Number of graph steps.
- Retry count.
- Checkpoint write time.
- Tool execution time.
- Parallel execution efficiency.

---

## 29. Common LangGraph Mistakes

| Mistake                                   | Why it happens                       | Better approach                             |
| ----------------------------------------- | ------------------------------------ | ------------------------------------------- |
| Using LangGraph for every simple chain    | Overengineering                      | Use Runnables for linear workflows          |
| Confusing state with context              | Unclear data ownership               | Separate workflow data from dependencies    |
| Replacing messages accidentally           | Incorrect reducer                    | Use `MessagesState` or `add_messages`   |
| Missing reducer for parallel updates      | Concurrent state updates             | Define explicit reducers                    |
| Infinite agent loops                      | Missing termination criteria         | Add limits and routing conditions           |
| Using in-memory persistence in production | Development example copied directly  | Use durable persistence                     |
| Reusing thread IDs incorrectly            | Thread identity misunderstood        | Enforce ownership and lifecycle             |
| Trusting client-provided thread IDs       | Missing authorization                | Verify thread ownership                     |
| Non-idempotent nodes                      | Retry and resume behavior overlooked | Use idempotency keys                        |
| Performing side effects before interrupt  | Node re-execution misunderstood      | Separate preparation and execution          |
| Assuming exactly-once side effects        | Checkpointing misunderstood          | Use external idempotency and reconciliation |
| Storing large files in state              | Poor persistence design              | Store external references                   |
| Using model decisions for authorization   | Trust boundary failure               | Enforce permissions server-side             |
| Ignoring parallel failure behavior        | Fan-out complexity                   | Design partial-failure handling             |
| Treating every node as a model call       | Inefficient architecture             | Use deterministic Python nodes              |
| Not testing graph transitions             | Only node functions tested           | Add workflow-level tests                    |

---

## 30. LangGraph vs Runnable Pipelines vs LangChain Agents

Choose the abstraction according to the complexity of the workflow.

| Requirement                  | Runnable pipeline          | LangChain agent               | Custom LangGraph          |
| ---------------------------- | -------------------------- | ----------------------------- | ------------------------- |
| Linear processing            | Excellent                  | Possible                      | Possible                  |
| Prompt/model composition     | Excellent                  | Built in                      | Integrated                |
| Basic tool-calling loop      | Possible                   | Excellent                     | Excellent                 |
| Explicit conditional routing | Possible                   | Agent-managed                 | Excellent                 |
| Custom cycles                | Limited or manual          | Agent-managed                 | Excellent                 |
| Stateful multi-step workflow | Limited                    | Supported through runtime     | Excellent                 |
| Human approval               | Requires additional design | Supported through integration | Explicit control          |
| Custom parallel branches     | Possible                   | Not the primary abstraction   | Excellent                 |
| Complex recovery             | Additional design          | Runtime-backed                | Explicit workflow control |
| Multi-agent orchestration    | Possible                   | Higher-level composition      | Explicit graph design     |

### Decision rule

```text
Is the workflow linear?
       |
    Yes|No
       |
       v
   Use Runnable
       |
       No
       v
Is a standard tool-calling agent sufficient?
       |
    Yes|No
       |
       v
 Use LangChain Agent
       |
       No
       v
 Use Custom LangGraph
```

---

## 31. Advanced Design Patterns

### 31.1 Router pattern

A classifier selects a specialized workflow.

```text
          Request
             |
             v
           Router
             |
      +------+------+------+
      |      |      |      |
      v      v      v      v
     RAG   Coding  Search  Support
      |      |      |      |
      +------+------+------+
             |
             v
          Response
```

### 31.2 Planner-executor pattern

A planner creates tasks and an executor performs them.

```text
         User Request
               |
               v
             Planner
               |
               v
           Task List
               |
               v
            Executor
               |
               v
            Evaluator
               |
        +------+------+
        |             |
      Complete      Retry
        |             |
        v             v
       END          Planner
```

### 31.3 Critic-reviewer pattern

One model generates output and another evaluates it.

```text
        Generator
            |
            v
          Draft
            |
            v
          Critic
            |
      +-----+-----+
      |           |
    Pass         Fail
      |           |
      v           v
     END        Revise
                  |
                  v
              Generator
```

### 31.4 Human approval pattern

Use an interrupt before a sensitive operation.

```text
       Prepare Action
             |
             v
         Validate
             |
             v
          Interrupt
             |
             v
        Human Approval
             |
        +----+----+
        |         |
      Approve   Reject
        |         |
        v         v
     Execute     Stop
```

### 31.5 Hierarchical subgraph pattern

Use parent graphs to coordinate independent child workflows.

```text
               Root Graph
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Research  Planning  Evaluation
       Subgraph  Subgraph   Subgraph
          |        |        |
          +--------+--------+
                   |
                   v
                Finalize
```

---

## 32. Practical Projects

### Project 1: Stateful Chatbot

**Objective:** Build a chatbot that remembers conversation history per thread.

Requirements:

- Chat model integration.
- `MessagesState`.
- Message reducer.
- Checkpointer.
- Thread ID management.
- Multi-turn conversations.
- Basic streaming.

### Project 2: Advanced RAG Workflow

**Objective:** Build a RAG application using explicit graph stages.

Requirements:

- Query analysis.
- Query rewriting.
- Hybrid retrieval.
- Reranking.
- Context construction.
- Answer generation.
- Citation validation.
- Grounding evaluation.
- Retry routing.

### Project 3: Human-Approved AI Assistant

**Objective:** Build an agent that can propose sensitive actions but requires approval before execution.

Requirements:

- Tool integration.
- Approval node.
- Dynamic interrupt.
- Durable checkpointer.
- Authenticated approval endpoint.
- Idempotent operation execution.
- Audit logging.

### Project 4: Multi-Agent Research System

**Objective:** Build a supervisor-based research workflow.

Requirements:

- Supervisor.
- Research agent.
- Search integration.
- Analysis agent.
- Critic agent.
- Shared state.
- Conditional routing.
- Iteration limit.
- Final synthesis.

### Project 5: Production Workflow Engine

**Objective:** Build a reliable workflow service using LangGraph.

Requirements:

- FastAPI.
- Multiple graph definitions.
- PostgreSQL checkpointer.
- Runtime context.
- User and tenant isolation.
- Streaming endpoints.
- Interrupt and resume endpoints.
- Retry policies.
- Metrics and tracing.
- Integration tests.
- Deployment configuration.

---

## 33. Expert-Level Exercises

1. Implement a graph with multiple conditional routes and typed state.
2. Build a chatbot using `MessagesState` and `add_messages`.
3. Add a custom reducer to merge parallel results.
4. Integrate a LangChain Runnable into a graph node.
5. Build a tool-calling loop with `ToolNode` and `tools_condition`.
6. Implement a retrieval workflow with conditional fallback.
7. Build a graph with iterative answer refinement.
8. Implement a dynamic fan-out workflow using `Send`.
9. Build a parent graph containing multiple subgraphs.
10. Implement persistent conversation history using a durable checkpointer.
11. Build a human approval workflow using `interrupt` and `Command(resume=...)`.
12. Add retry and timeout policies to external service nodes.
13. Implement idempotent tool execution.
14. Build a supervisor and specialist multi-agent architecture.
15. Implement graph-level streaming and client reconnection behavior.
16. Build workflow tests for parallel execution and partial failures.
17. Add per-tenant state isolation.
18. Design a graph migration strategy for active interrupted threads.

---

## 34. Interview Questions and Answers

### Q1. What is LangGraph?

LangGraph is a graph-based orchestration framework and runtime for building stateful, long-running workflows and agents. It provides state management, nodes, edges, persistence, streaming, and human-in-the-loop capabilities.

### Q2. What is the difference between LangChain and LangGraph?

LangChain provides model, prompt, tool, retriever, and agent abstractions. LangGraph provides explicit control over stateful execution and workflow orchestration.

### Q3. What are the three fundamental LangGraph concepts?

State, nodes, and edges.

### Q4. What is StateGraph?

`StateGraph` is a graph builder that defines nodes, state schemas, and transitions before compilation.

### Q5. What is a node?

A node is a function or Runnable that performs one workflow operation and returns state updates.

### Q6. What is an edge?

An edge defines a transition between nodes.

### Q7. What is a conditional edge?

A conditional edge uses a routing function to choose the next destination based on the current state.

### Q8. What is a reducer?

A reducer controls how updates to a state field are combined with existing values.

### Q9. What is `MessagesState`?

It is a built-in message-oriented state schema that uses message-aware merging behavior for conversation histories.

### Q10. What is `add_messages`?

It is a reducer for merging message updates while supporting message identity and replacement behavior.

### Q11. What is `Command`?

`Command` combines state updates with dynamic control-flow decisions, such as selecting the next node or resuming an interrupted graph.

### Q12. What is `Send`?

`Send` dispatches work dynamically to a node with a specific input. It is useful for map-reduce and fan-out patterns.

### Q13. What is a subgraph?

A subgraph is a compiled graph used as a component inside another graph.

### Q14. What is checkpointing?

Checkpointing persists graph state at execution boundaries so workflows can resume, recover, or be inspected.

### Q15. What is a thread ID?

A thread ID identifies the execution thread associated with persisted graph state.

### Q16. What is the difference between a checkpointer and a store?

A checkpointer persists graph execution state, generally per thread. A store persists application-defined data that can be shared across threads.

### Q17. What is an interrupt?

An interrupt pauses execution and requests external input. The graph can resume using `Command(resume=...)` and the same thread ID.

### Q18. What happens when a node resumes after an interrupt?

The node restarts from the beginning, so code executed before the interrupt may run again. Side effects must therefore be idempotent or carefully separated.

### Q19. How does LangGraph support parallel execution?

It can schedule independent nodes in the same super-step. Reducers combine updates to shared state fields.

### Q20. What is a super-step?

A super-step is an execution tick in which all currently scheduled nodes run. Checkpoints are created at super-step boundaries.

### Q21. What is ToolNode?

`ToolNode` is a LangGraph prebuilt component that executes LangChain tools inside a graph.

### Q22. What is tools_condition?

It is a routing helper used to determine whether an assistant message contains tool calls and should be routed to tool execution or graph completion.

### Q23. How do LangChain agents relate to LangGraph?

Modern LangChain agents use LangGraph as their underlying orchestration runtime. Developers can use a high-level agent API or build custom graphs for more explicit control.

### Q24. Why is idempotency important in LangGraph?

Nodes can be retried or re-executed after interruptions and failures. Idempotency prevents duplicate external side effects.

### Q25. How do you implement long-term memory?

Use a store for application data that must persist across multiple threads. Use a checkpointer for thread-specific workflow state.

### Q26. How do you stream graph execution?

Use graph streaming methods such as `stream` or `astream` with the required stream modes.

### Q27. How do you test a LangGraph workflow?

Test nodes, transitions, reducers, parallel execution, checkpointing, interrupts, recovery, and end-to-end graph execution independently.

### Q28. When should you use a custom LangGraph instead of create_agent?

Use a custom graph when the application requires explicit state transitions, specialized routing, parallel workflows, custom approval logic, or complex execution policies.

### Q29. Does LangGraph require LangChain?

No. LangGraph can orchestrate ordinary Python functions and other integrations. LangChain components are optional integrations that can be used inside the graph.

### Q30. What makes a LangGraph application production-ready?

Durable persistence, secure thread ownership, idempotent side effects, bounded execution, controlled retries, authorization, observability, testing, and reliable deployment.

---

## 35. Final Revision Checklist

### Core concepts

- [ ] Understand LangChain versus LangGraph.
- [ ] Understand state, nodes, and edges.
- [ ] Create and compile a `StateGraph`.
- [ ] Use `START` and `END`.
- [ ] Define typed state schemas.
- [ ] Understand reducers.
- [ ] Use `MessagesState` and `add_messages`.

### Workflow orchestration

- [ ] Build sequential workflows.
- [ ] Build conditional workflows.
- [ ] Use `Command`.
- [ ] Understand cycles.
- [ ] Implement iteration limits.
- [ ] Build parallel branches.
- [ ] Understand fan-out and fan-in.
- [ ] Use `Send`.
- [ ] Build subgraphs.

### LangChain integration

- [ ] Integrate chat models.
- [ ] Integrate Runnables.
- [ ] Integrate retrievers.
- [ ] Integrate vector stores.
- [ ] Integrate tools.
- [ ] Use `ToolNode`.
- [ ] Use `tools_condition`.
- [ ] Understand LangChain `create_agent`.

### Persistence and interaction

- [ ] Understand checkpoints.
- [ ] Use thread IDs correctly.
- [ ] Implement multi-turn conversations.
- [ ] Inspect graph state.
- [ ] Understand stores.
- [ ] Implement durable persistence.
- [ ] Use interrupts.
- [ ] Resume with `Command(resume=...)`.
- [ ] Implement human approval.

### Production engineering

- [ ] Implement async nodes.
- [ ] Implement streaming.
- [ ] Add retry policies.
- [ ] Configure timeouts.
- [ ] Make side effects idempotent.
- [ ] Implement tenant isolation.
- [ ] Add tracing.
- [ ] Add metrics.
- [ ] Test recovery behavior.
- [ ] Optimize state size.
- [ ] Implement secure deployment.

---

## 36. Official Documentation and References

### LangGraph fundamentals

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)

### State and workflow execution

- [State management](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Graph execution and control flow](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api)

### Agents and tools

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [Tool calling](https://docs.langchain.com/oss/python/langchain/tools)

### Persistence and human-in-the-loop

- [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Checkpointing reference](https://reference.langchain.com/python/langgraph/checkpoints)

### Streaming and observability

- [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangSmith observability](https://docs.langchain.com/langsmith/observability)
- [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)

### API references

- [LangGraph Python API](https://reference.langchain.com/python/langgraph)
- [LangGraph types](https://reference.langchain.com/python/langgraph/types)
- [LangGraph graph API](https://reference.langchain.com/python/langgraph/graph)

---

**Chapter 23 complete: LangGraph Integration for LangChain.**

**Next chapter:** `24-langsmith-observability-and-evaluation.md` — LangSmith tracing, monitoring, datasets, experiments, evaluation pipelines, LLM-as-a-judge, feedback collection, production quality monitoring, and continuous evaluation.
