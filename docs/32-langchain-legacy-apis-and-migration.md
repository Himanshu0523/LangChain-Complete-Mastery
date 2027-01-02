

# 32 — LangChain Legacy APIs and Migration

> **Integration lifecycle warning (2027):** The official `langchain-community` repository was sunset on May 22, 2026 and archived read-only on June 19, 2026. Treat its integrations as legacy compatibility components, not as the default for new production systems. Prefer dedicated provider/partner packages listed in the [official integration catalog](https://docs.langchain.com/oss/python/integrations/providers/overview). Where no maintained replacement exists, isolate the dependency behind an application-owned adapter, pin its version, assess security and maintenance risk, and test it explicitly. Do not assume every community integration has a direct replacement.


> **Objective:** Understand legacy LangChain APIs, identify deprecated patterns, migrate existing applications to LangChain v1.x, and maintain backward compatibility without carrying unnecessary technical debt into new development.

---

## 1. Introduction to Legacy LangChain

LangChain has evolved significantly from its original chain-oriented architecture.

Earlier versions focused heavily on:

- `LLMChain`
- `ConversationChain`
- `RetrievalQA`
- `ConversationalRetrievalChain`
- `ConversationBufferMemory`
- `ConversationSummaryMemory`
- `create_react_agent`
- Legacy retriever abstractions
- Legacy indexing APIs

Modern LangChain focuses on:

- Standardized model interfaces.
- Runnable composition.
- High-level agent creation.
- Middleware-based customization.
- Structured output strategies.
- Explicit state management.
- LangGraph-based orchestration.
- Provider-specific integration packages.

The transition to LangChain v1 introduced a simplified package namespace and moved many legacy features into a separate compatibility package: `langchain-classic`.

This allows existing applications to continue using older functionality while developers gradually modernize their architecture.

**Important:** Legacy APIs are not automatically unusable. The correct migration decision depends on whether an API is deprecated, removed, moved to a compatibility package, or still supported.

Official reference: [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1).

---

## 2. Evolution of LangChain Architecture

### 2.1 Earlier architecture

The original architecture emphasized specialized chain classes.

```text
                  Application
                       |
                       v
                LangChain Chains
                       |
          +------------+------------+
          |            |            |
          v            v            v
       LLMChain     RetrievalQA   ConversationChain
          |            |            |
          +------------+------------+
                       |
                       v
                    LLMs
                       |
                       v
                 External Data
```

Common characteristics:

- Prebuilt chain abstractions.
- Specialized memory classes.
- Chain-specific configuration.
- Higher-level wrappers around prompts and models.
- Multiple APIs for similar workflows.

These abstractions were convenient but could become difficult to customize and maintain in complex applications.

### 2.2 Modern architecture

```text
                    Application
                         |
             +-----------+-----------+
             |                       |
             v                       v
        Runnable Pipelines       Agent Runtime
             |                       |
             v                       v
        LangChain Core          create_agent
             |                       |
             |                  Middleware
             |                       |
             +-----------+-----------+
                         |
                         v
                      Models
                         |
                         v
                    Integrations

               Complex Workflows
                         |
                         v
                     LangGraph

              Tracing and Evaluation
                         |
                         v
                     LangSmith
```

The modern architecture separates reusable abstractions, agent execution, workflow orchestration, integrations, and observability.

### 2.3 Architectural evolution

| Earlier approach                  | Modern direction                              |
| --------------------------------- | --------------------------------------------- |
| Specialized chain classes         | Runnable composition                          |
| `LLMChain`                      | Prompt → model → parser                     |
| `RetrievalQA`                   | Explicit retrieval and generation pipeline    |
| Legacy memory classes             | Message history, checkpointers, stores        |
| `create_react_agent`            | `create_agent` for standard agents          |
| Pre-model hooks                   | Middleware                                    |
| Post-model hooks                  | Middleware                                    |
| Prompted structured output        | Tool or provider structured-output strategies |
| Provider-specific content parsing | Standard content blocks                       |
| Implicit context configuration    | Explicit runtime context                      |

Not every older abstraction has a direct one-to-one replacement. Some migrations require redesigning the workflow.

---

## 3. Understanding the LangChain v1 Package Structure

One of the most important changes in v1 is the simplified package namespace.

### 3.1 Modern package responsibilities

| Package                    | Responsibility                                                       |
| -------------------------- | -------------------------------------------------------------------- |
| `langchain`              | High-level agents and modern application abstractions                |
| `langchain-core`         | Messages, prompts, runnables, tools, documents, and core interfaces  |
| `langchain-community`    | Community-maintained integrations                                    |
| `langchain-classic`      | Legacy chains, retrievers, indexing, and compatibility functionality |
| `langchain-openai`       | OpenAI integrations                                                  |
| `langchain-anthropic`    | Anthropic integrations                                               |
| `langchain-google-genai` | Google Gemini integrations                                           |
| `langgraph`              | Stateful workflow orchestration                                      |
| `langsmith`              | Tracing, evaluation, and observability                               |

### 3.2 Modern imports

```python
# Agents
from langchain.agents import create_agent

# Models
from langchain.chat_models import init_chat_model

# Messages
from langchain.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)

# Tools
from langchain.tools import tool

# Core abstractions
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# Legacy compatibility
from langchain_classic.chains import LLMChain
```

### 3.3 Install packages

Using pip:

```bash
pip install --upgrade langchain langchain-core
pip install langchain-classic
```

Using uv:

```bash
uv add --upgrade langchain langchain-core
uv add langchain-classic
```

Install provider integrations separately:

```bash
pip install langchain-openai
pip install langchain-anthropic
```

Only install the integrations your application actually uses.

### 3.4 What moved to `langchain-classic`?

The compatibility package includes functionality such as:

- Legacy chains.
- Legacy retrievers.
- Indexing API.
- Hub functionality.
- Certain embedding utilities.
- Legacy output parsers.
- Previous `langchain-community` re-exports.
- Other deprecated functionality.

Examples:

```python
from langchain_classic.chains import LLMChain

from langchain_classic.retrievers import (
    MultiQueryRetriever,
)

from langchain_classic.indexes import (
    SQLRecordManager,
)

from langchain_classic import hub

from langchain_classic.output_parsers import (
    OutputFixingParser,
)
```

Use the compatibility package when maintaining existing code that depends on these APIs.

Do not treat it as the default package for new application development.

Reference: [LangChain v1 package migration](https://docs.langchain.com/oss/python/migrate/langchain-v1#simplified-package).

---

## 4. Legacy API Classification

Before migrating, classify the APIs used by the application.

| API or feature                   | Earlier usage                      | Migration direction                                    |
| -------------------------------- | ---------------------------------- | ------------------------------------------------------ |
| `LLMChain`                     | Prompt and model wrapper           | Runnable composition                                   |
| `ConversationChain`            | Conversational chain               | Explicit message history and orchestration             |
| `RetrievalQA`                  | Retrieval-based question answering | Explicit RAG pipeline                                  |
| `ConversationalRetrievalChain` | History-aware retrieval            | Query rewriting + retrieval + generation               |
| `StuffDocumentsChain`          | Combine documents into a prompt    | Explicit document formatting and Runnable composition  |
| `MapReduceDocumentsChain`      | Map-reduce document processing     | Runnable or LangGraph workflow                         |
| `RefineDocumentsChain`         | Iterative document refinement      | Explicit iterative workflow                            |
| `ConversationBufferMemory`     | Store conversation messages        | Message history and persistence                        |
| `ConversationSummaryMemory`    | Summarize old messages             | Explicit summarization or middleware                   |
| `create_react_agent`           | Build a ReAct agent                | `create_agent`                                       |
| `pre_model_hook`               | Pre-model customization            | Middleware `before_model`                            |
| `post_model_hook`              | Post-model customization           | Middleware `after_model`                             |
| Legacy retriever imports         | Retrieval abstractions             | Modern retriever integrations or `langchain-classic` |
| `OutputFixingParser`           | Repair parsing errors              | Schema-first structured output or compatibility parser |

**Migration rule:** A compatibility import change is not the same as a complete architectural migration.

Moving `LLMChain` to `langchain_classic` preserves legacy behavior. Replacing it with a Runnable pipeline modernizes the application.

---

# PART I — LEGACY CHAIN MIGRATION

## 5. Migrating LLMChain to LCEL

`LLMChain` was commonly used to combine a prompt template and an LLM.

### 5.1 Legacy implementation

```python
from langchain_classic.chains import LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="YOUR_MODEL_NAME",
)

prompt = PromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

chain = LLMChain(
    llm=model,
    prompt=prompt,
)

result = chain.invoke({
    "topic": "Retrieval-Augmented Generation"
})

print(result)
```

The compatibility package allows this older implementation to continue running.

### 5.2 Modern implementation

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="YOUR_MODEL_NAME",
)

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "Retrieval-Augmented Generation"
})

print(result)
```

### 5.3 Architecture comparison

```text
LEGACY

Input
  |
  v
LLMChain
  |
  +-- Prompt
  |
  +-- Model
  |
  v
Output


MODERN

Input
  |
  v
Prompt Template
  |
  v
Chat Model
  |
  v
Output Parser
  |
  v
Output
```

### 5.4 Why migrate?

- Each component can be independently tested.
- Components can be replaced without rewriting the entire chain.
- Parallel and conditional composition becomes easier.
- Streaming and asynchronous execution can be integrated.
- Runnable configuration can be propagated through the pipeline.

### 5.5 When to retain `LLMChain`

Retain it temporarily when:

- The application has extensive legacy dependencies.
- A migration deadline is approaching.
- Existing behavior must remain stable.
- A complete rewrite would introduce unnecessary risk.

Use a migration plan rather than replacing every legacy chain simultaneously.

---

## 6. Migrating Sequential Chains

Legacy sequential chains connected multiple operations.

### 6.1 Legacy conceptual workflow

```text
Input
  |
  v
Chain A
  |
  v
Chain B
  |
  v
Chain C
  |
  v
Final Output
```

Example using the compatibility package:

```python
from langchain_classic.chains import (
    LLMChain,
    SimpleSequentialChain,
)
```

### 6.2 Modern Runnable composition

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

outline_prompt = ChatPromptTemplate.from_template(
    "Create an outline for: {topic}"
)

content_prompt = ChatPromptTemplate.from_template(
    """
    Write a detailed explanation using this outline:

    {outline}
    """
)

outline_chain = (
    outline_prompt
    | model
    | StrOutputParser()
)

content_chain = (
    content_prompt
    | model
    | StrOutputParser()
)

workflow = outline_chain | content_chain

result = workflow.invoke({
    "topic": "Distributed Systems"
})
```

For more complex workflows, pass named intermediate values explicitly using Runnable composition.

### 6.3 Preserve intermediate state

Avoid relying on undocumented assumptions about input and output keys.

Use explicit mappings:

```python
from langchain_core.runnables import RunnableLambda

def create_outline_input(data):
    return {
        "outline": data["outline"],
        "topic": data["topic"],
    }

outline_to_content = RunnableLambda(
    create_outline_input
)
```

For stateful workflows with branching, retries, persistence, or human approval, consider LangGraph rather than creating an unnecessarily complicated Runnable pipeline.

---

## 7. Migrating RetrievalQA

`RetrievalQA` provided a convenient abstraction for retrieving documents and generating answers.

### 7.1 Legacy architecture

```text
Question
   |
   v
RetrievalQA
   |
   +-- Retriever
   |
   +-- Document Combination
   |
   +-- LLM
   |
   v
Answer
```

### 7.2 Compatibility implementation

Existing applications can retain the legacy chain through:

```python
from langchain_classic.chains import RetrievalQA
```

The exact construction parameters depend on the legacy version used by the application.

### 7.3 Modern RAG implementation

Use explicit retrieval and generation steps.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

def retrieve_documents(data):
    return retriever.invoke(data["question"])

def format_documents(documents):
    return "\n\n".join(
        document.page_content
        for document in documents
    )

rag_prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using only the context below.

    Context:
    {context}

    Question:
    {question}

    If the context does not contain the answer,
    explicitly state that the information is unavailable.
    """
)

rag_chain = (
    {
        "context": (
            RunnableLambda(retrieve_documents)
            | RunnableLambda(format_documents)
        ),
        "question": RunnableLambda(
            lambda data: data["question"]
        ),
    }
    | rag_prompt
    | model
    | StrOutputParser()
)

result = rag_chain.invoke({
    "question": "What is hybrid retrieval?"
})
```

### 7.4 What changed?

The modern implementation makes the pipeline explicit:

1. Accept the question.
2. Retrieve relevant documents.
3. Format the retrieved documents.
4. Construct the prompt.
5. Invoke the model.
6. Parse the response.

This makes it easier to add:

- Metadata filtering.
- Tenant authorization.
- Hybrid retrieval.
- Reranking.
- Context compression.
- Citation generation.
- Retrieval evaluation.
- Custom fallback behavior.

### 7.5 Production improvement: preserve source documents

Do not discard retrieval metadata when migrating.

A production RAG pipeline should preserve:

- Document identifiers.
- Source URLs or paths.
- Page numbers.
- Document versions.
- Retrieval scores where available.
- Access-control metadata.
- Provenance.

This is important for citations, debugging, and access-control enforcement.

---

## 8. Migrating ConversationalRetrievalChain

Legacy conversational retrieval combined conversation history, query rewriting, document retrieval, and answer generation.

### 8.1 Legacy architecture

```text
Conversation History
        |
        v
Current Question
        |
        v
Question Condensation
        |
        v
Standalone Question
        |
        v
Document Retrieval
        |
        v
Answer Generation
        |
        v
Final Response
```

### 8.2 Modern architecture

Build the stages explicitly.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

rewrite_prompt = ChatPromptTemplate.from_template(
    """
    Rewrite the user's question as a standalone question.

    Conversation history:
    {history}

    Current question:
    {question}

    Return only the standalone question.
    """
)

rewrite_chain = (
    rewrite_prompt
    | model
    | StrOutputParser()
)

answer_prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using the retrieved context.

    Context:
    {context}

    Question:
    {question}
    """
)

def conversational_rag(data):
    standalone_question = rewrite_chain.invoke({
        "history": data["history"],
        "question": data["question"],
    })

    documents = retriever.invoke(
        standalone_question
    )

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    return answer_prompt.invoke({
        "context": context,
        "question": data["question"],
    })

```

For a complete implementation, connect the final prompt to the model and parser:

```python
answer_chain = (
    answer_prompt
    | model
    | StrOutputParser()
)

def conversational_rag(data):
    standalone_question = rewrite_chain.invoke({
        "history": data["history"],
        "question": data["question"],
    })

    documents = retriever.invoke(
        standalone_question
    )

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    return answer_chain.invoke({
        "context": context,
        "question": data["question"],
    })
```

### 8.3 Migration considerations

- Preserve the original conversation history.
- Do not confuse the rewritten query with the user's original question.
- Apply authorization filters before returning documents.
- Preserve source metadata.
- Test follow-up questions and ambiguous references.
- Avoid sending unbounded history to the model.

---

## 9. Migrating Document Combination Chains

Legacy document combination patterns include:

- Stuff documents.
- Map-reduce documents.
- Refine documents.
- Reduce documents.

These patterns remain useful conceptually, but the implementation can be expressed with explicit Runnables or LangGraph workflows.

### 9.1 Stuff documents

**Legacy idea:** Put all retrieved documents into one prompt.

Modern implementation:

```python
def format_docs(documents):
    return "\n\n".join(
        doc.page_content
        for doc in documents
    )

stuff_chain = (
    RunnableLambda(
        lambda data: {
            "context": format_docs(data["documents"]),
            "question": data["question"],
        }
    )
    | answer_prompt
    | model
    | StrOutputParser()
)
```

### 9.2 Map-reduce

**Legacy idea:** Process individual documents and combine the results.

Modern architecture:

```text
Documents
    |
    v
Map Each Document
    |
    v
Intermediate Results
    |
    v
Reduce Results
    |
    v
Final Answer
```

### 9.3 Refine

**Legacy idea:** Generate an initial answer and iteratively improve it using additional documents.

Modern architecture:

```text
Document 1
    |
    v
Initial Answer
    |
    v
Document 2
    |
    v
Refinement
    |
    v
Document 3
    |
    v
Refinement
    |
    v
Final Answer
```

### 9.4 Which implementation should you choose?

| Requirement                     | Recommended implementation    |
| ------------------------------- | ----------------------------- |
| Small context collection        | Stuff                         |
| Independent document processing | Map-reduce                    |
| Iterative answer refinement     | Refine workflow               |
| Conditional processing          | Runnable branching            |
| Persistent iterative processing | LangGraph                     |
| Large asynchronous ingestion    | Background workers and queues |

---

# PART II — MEMORY AND STATE MIGRATION

## 10. Legacy Memory Architecture

Earlier LangChain applications frequently used dedicated memory classes.

Examples:

- `ConversationBufferMemory`
- `ConversationBufferWindowMemory`
- `ConversationSummaryMemory`
- `ConversationSummaryBufferMemory`
- `VectorStoreRetrieverMemory`
- `ConversationEntityMemory`

These classes provided convenient abstractions for storing and injecting conversation context.

However, modern applications should make state ownership and persistence more explicit.

### 10.1 Legacy memory architecture

```text
User Message
     |
     v
ConversationChain
     |
     +------> Memory Load
     |             |
     |             v
     |        Conversation History
     |             |
     +-------------+
     |
     v
    LLM
     |
     v
Response
     |
     v
Memory Save
```

### 10.2 Modern state architecture

```text
                 User Request
                       |
                       v
                Application API
                       |
                       v
                Conversation ID
                       |
                       v
                State Persistence
                       |
             +---------+---------+
             |                   |
             v                   v
        Message History      Workflow State
             |                   |
             +---------+---------+
                       |
                       v
                  Agent / Graph
                       |
                       v
                  New Messages
                       |
                       v
                State Persistence
```

### 10.3 State categories

| State                        | Modern approach                 |
| ---------------------------- | ------------------------------- |
| Current request              | Request-local variables         |
| Conversation messages        | Message history                 |
| Workflow progress            | LangGraph state                 |
| Durable execution            | Checkpointer                    |
| Long-term application memory | Store or application database   |
| Business records             | Authoritative business database |

A conversation history is not a replacement for a business database.

---

## 11. Migrating ConversationBufferMemory

### 11.1 Legacy example

```python
from langchain_classic.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    return_messages=True,
)
```

A legacy conversational chain could load previous messages and append new interactions automatically.

### 11.2 Modern message history

For simple applications, use an explicit chat history abstraction.

```python
from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()

history.add_user_message("What is LangGraph?")
history.add_ai_message(
    "LangGraph is a framework for stateful orchestration."
)

messages = history.messages
```

This example uses in-memory history. It is not durable across application restarts.

### 11.3 Persistent message history

For multi-user applications, persist history using an appropriate database-backed implementation.

Conceptually:

```text
User
  |
  v
Conversation ID
  |
  v
History Repository
  |
  v
Database
  |
  v
Previous Messages
```

Important requirements:

- Unique conversation identifiers.
- User and tenant ownership checks.
- Message ordering.
- Retention and deletion policies.
- Concurrent update handling.
- Serialization compatibility.

### 11.4 LangGraph checkpointer

For stateful workflows and agents, a checkpointer can persist execution state.

Conceptual example:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

checkpointer = InMemorySaver()

# After constructing a StateGraph:
graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "conversation-123"
    }
}

result = graph.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Explain LangChain memory."
            }
        ]
    },
    config=config,
)
```

Use an appropriate production checkpointer for durable persistence. `InMemorySaver` is useful for development and testing, not as a production database.

### 11.5 Important distinction

A checkpointer persists graph execution state. It does not automatically implement every application-level memory requirement.

You still need to define:

- Memory ownership.
- Retention.
- Search and retrieval.
- User preferences.
- Tenant boundaries.
- Data deletion.
- Business record consistency.

---

## 12. Migrating ConversationSummaryMemory

Legacy summary memory compressed older conversation messages into a shorter representation.

Modern alternatives include:

1. Explicit summarization chains.
2. LangChain summarization middleware.
3. LangGraph state transformations.
4. Application-managed conversation summaries.

### 12.1 Modern summarization middleware

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model="YOUR_MODEL_NAME",
            trigger={"tokens": 1000},
        )
    ],
)
```

The token threshold is an example configuration. Tune it against the model context window, workload, and quality requirements.

### 12.2 When explicit summarization is preferable

Use an application-managed summarization workflow when:

- Summaries must be independently stored.
- Users need to inspect or edit memory.
- Summaries must follow business-specific schemas.
- Multiple workflows share the same summary.
- Retention or deletion must be tightly controlled.

### 12.3 Summary quality requirements

A useful summary should preserve:

- User intent.
- Important entities.
- Decisions already made.
- Unresolved questions.
- Relevant constraints.
- Important dates and quantities.
- Source references where needed.

Do not treat a generated summary as a fully authoritative record.

---

# PART III — AGENT MIGRATION

## 13. Migrating create_react_agent to create_agent

This is one of the most important v1 migrations.

Before v1, developers commonly used:

```python
from langgraph.prebuilt import create_react_agent
```

In v1, the recommended high-level agent API is:

```python
from langchain.agents import create_agent
```

### 13.1 Legacy implementation

```python
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="YOUR_MODEL_NAME",
)

agent = create_react_agent(
    model=model,
    tools=tools,
    prompt="You are a helpful assistant.",
)
```

### 13.2 Modern implementation

```python
from langchain.agents import create_agent

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    system_prompt="You are a helpful assistant.",
)
```

### 13.3 Key changes

| Legacy                             | Modern                                  |
| ---------------------------------- | --------------------------------------- |
| `langgraph.prebuilt`             | `langchain.agents`                    |
| `create_react_agent`             | `create_agent`                        |
| `prompt`                         | `system_prompt`                       |
| `pre_model_hook`                 | Middleware `before_model`             |
| `post_model_hook`                | Middleware `after_model`              |
| Dynamic model callable             | Model-selection middleware              |
| `ToolNode` in tools argument     | List of tools                           |
| Prompted structured output         | `ToolStrategy` / `ProviderStrategy` |
| `"agent"` streaming node         | `"model"` streaming node              |
| Static context in `configurable` | Explicit `context` argument           |

The legacy API may still be encountered in older projects and archived documentation. Use the current migration guide to verify the supported compatibility path for the exact installed version.

Reference: [Migrate to create_agent](https://docs.langchain.com/oss/python/migrate/langchain-v1#migrate-to-create_agent).

---

## 14. Migrating Agent Prompts

### 14.1 Legacy prompt parameter

```python
agent = create_react_agent(
    model=model,
    tools=tools,
    prompt="You are a technical assistant.",
)
```

### 14.2 Modern system_prompt

```python
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="You are a technical assistant.",
)
```

### 14.3 Migrating SystemMessage

Earlier implementations could pass a `SystemMessage` as the agent prompt.

Modern `create_agent` uses a string for a static system prompt.

```python
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=(
        "You are a technical assistant. "
        "Explain concepts accurately."
    ),
)
```

### 14.4 Dynamic prompts

For prompts that depend on runtime context, use dynamic prompt middleware.

```python
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (
    dynamic_prompt,
    ModelRequest,
)

@dataclass
class Context:
    user_role: str = "user"

@dynamic_prompt
def select_prompt(request: ModelRequest) -> str:
    role = request.runtime.context.user_role

    base = "You are a helpful technical assistant."

    if role == "expert":
        return base + " Provide detailed technical explanations."

    if role == "beginner":
        return base + " Explain concepts with simple examples."

    return base

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    middleware=[select_prompt],
    context_schema=Context,
)
```

Invocation:

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Explain asynchronous programming.",
            }
        ]
    },
    context=Context(user_role="expert"),
)
```

Use trusted application context to determine roles. Do not allow a user to elevate their privileges by submitting a role name in a message.

---

## 15. Migrating Pre-model and Post-model Hooks

Legacy agent implementations used hooks to customize execution before and after model calls.

In v1, middleware provides a more extensible lifecycle interface.

### 15.1 Pre-model hook migration

Legacy:

```python
def pre_model_hook(state):
    # Custom state transformation
    ...
```

Modern direction:

```python
from langchain.agents.middleware import (
    AgentMiddleware,
)

class RequestPreparationMiddleware(AgentMiddleware):

    def before_model(self, state, runtime):
        # Validate or prepare model input.
        return None
```

### 15.2 Post-model hook migration

Legacy:

```python
def post_model_hook(state):
    # Custom post-model processing
    ...
```

Modern direction:

```python
class ResponseValidationMiddleware(AgentMiddleware):

    def after_model(self, state, runtime):
        # Inspect or validate model output.
        return None
```

These are structural examples. Implement the appropriate state updates, error behavior, and response handling for the installed middleware API.

### 15.3 Why middleware?

Middleware supports reusable behavior such as:

- Input validation.
- Conversation summarization.
- PII processing.
- Dynamic model selection.
- Human approval.
- Output validation.
- Tool error handling.
- Usage limits.

### 15.4 Built-in middleware examples

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
)

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=[read_email, send_email],
    middleware=[
        SummarizationMiddleware(
            model="YOUR_MODEL_NAME",
            trigger={"tokens": 1000},
        ),
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ],
                }
            }
        ),
    ],
)
```

Ensure the application has durable persistence and a correct resume/approval process when implementing human-in-the-loop execution.

---

## 16. Migrating Custom Agent State

Legacy custom state implementations could use different schema approaches.

The v1 `create_agent` API supports `TypedDict`-based state schemas.

### 16.1 Legacy conceptual approach

```python
from pydantic import BaseModel

class CustomState(BaseModel):
    user_id: str
    messages: list
```

### 16.2 Modern approach

```python
from langchain.agents import AgentState, create_agent

class CustomAgentState(AgentState):
    user_id: str

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    state_schema=CustomAgentState,
)
```

### 16.3 State managed by middleware

For state that belongs to a particular middleware component, define the state extension within that middleware.

This keeps unrelated state out of the main agent schema.

### 16.4 Important restriction

For v1 `create_agent`, state schemas use `TypedDict` rather than Pydantic models or dataclasses.

This restriction applies to the agent state schema. It does not mean Pydantic models are no longer useful for:

- Tool input schemas.
- Structured responses.
- API validation.
- Application domain models.

---

## 17. Migrating Dynamic Model Selection

Earlier versions could select a model through a callable passed to the agent's model parameter.

Modern agent applications use middleware for dynamic model selection.

### 17.1 Legacy conceptual implementation

```python
def select_model(state):
    if len(state["messages"]) > 10:
        return advanced_model

    return basic_model
```

### 17.2 Modern implementation

```python
from typing import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
)
from langchain.agents.middleware.types import ModelResponse

class DynamicModelMiddleware(AgentMiddleware):

    def __init__(
        self,
        basic_model,
        advanced_model,
        threshold: int = 10,
    ):
        self.basic_model = basic_model
        self.advanced_model = advanced_model
        self.threshold = threshold

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:

        if len(request.state.messages) > self.threshold:
            selected_model = self.advanced_model
        else:
            selected_model = self.basic_model

        return handler(
            request.override(model=selected_model)
        )
```

Usage:

```python
agent = create_agent(
    model=basic_model,
    tools=tools,
    middleware=[
        DynamicModelMiddleware(
            basic_model=basic_model,
            advanced_model=advanced_model,
            threshold=10,
        )
    ],
)
```

This example illustrates routing based on conversation length. A production implementation should consider task complexity, token usage, tenant policy, latency, and cost rather than using message count alone.

### 17.3 Pre-bound models

The v1 `create_agent` API does not accept pre-bound models with tools or configuration in the same way as older implementations.

Prefer passing the model and tools separately:

```python
agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=[search_tool, calculate_tool],
)
```

---

## 18. Migrating ToolNode and Tool Error Handling

### 18.1 Legacy ToolNode usage

```python
from langgraph.prebuilt import (
    create_react_agent,
    ToolNode,
)

agent = create_react_agent(
    model=model,
    tools=ToolNode(tools),
)
```

### 18.2 Modern tools argument

```python
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=tools,
)
```

The v1 agent API accepts tool objects, appropriately typed callables, and supported provider tool definitions. It does not accept `ToolNode` instances as the `tools` argument.

### 18.3 Modern tool error middleware

```python
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage

@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)

    except ValueError:
        return ToolMessage(
            content="The supplied tool parameters are invalid.",
            tool_call_id=request.tool_call["id"],
        )
```

Attach it to the agent:

```python
agent = create_agent(
    model=model,
    tools=tools,
    middleware=[handle_tool_errors],
)
```

### 18.4 Error-handling policy

Do not convert every exception into a friendly message.

| Failure               | Recommended handling                 |
| --------------------- | ------------------------------------ |
| Invalid tool input    | Return a controlled validation error |
| Authorization failure | Reject and record the event          |
| Network failure       | Apply bounded retry policy           |
| Provider outage       | Apply fallback or fail safely        |
| Programming bug       | Surface to monitoring and fail       |
| Unknown exception     | Avoid hiding the underlying problem  |

Never expose secrets, database credentials, or sensitive exception details to the model.

---

# PART IV — STRUCTURED OUTPUT AND MESSAGE MIGRATION

## 19. Migrating Structured Output

Earlier agent implementations could use schema-based output or prompted structured output.

LangChain v1 introduces explicit structured-output strategies.

### 19.1 Define a schema

```python
from pydantic import BaseModel, Field

class TicketResult(BaseModel):
    category: str
    priority: str
    confidence: float = Field(
        ge=0,
        le=1,
    )
```

### 19.2 Modern ToolStrategy

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    response_format=ToolStrategy(TicketResult),
)
```

### 19.3 ProviderStrategy

```python
from langchain.agents.structured_output import ProviderStrategy

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    response_format=ProviderStrategy(TicketResult),
)
```

Use provider-native structured output when the selected model/provider supports the required schema.

### 19.4 Automatic strategy selection

The framework can also select an appropriate strategy when given a schema:

```python
agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    response_format=TicketResult,
)
```

### 19.5 Legacy prompted output

An older pattern instructed the model to return JSON using a custom prompt and schema combination.

That prompted-output approach is no longer supported through the v1 agent `response_format` argument.

### 19.6 Migration decision

| Earlier approach                | Modern approach                          |
| ------------------------------- | ---------------------------------------- |
| Prompt asks for JSON            | Structured output strategy               |
| Manual JSON parsing             | Schema validation                        |
| Prompt-based format repair      | Retry or validation policy               |
| Custom formatting instructions  | Explicit schema and descriptions         |
| Separate output generation node | Structured output within agent execution |

Structured output does not replace business validation. Always validate whether the resulting data is authorized and valid for the intended operation.

---

## 20. Migrating Message Content

LangChain v1 introduces provider-agnostic standardized content blocks.

### 20.1 Earlier content access

```python
response = model.invoke(
    "Explain artificial intelligence."
)

content = response.content
```

Provider-specific multimodal responses could contain different structures.

### 20.2 Modern content blocks

```python
response = model.invoke(
    "Explain artificial intelligence."
)

for block in response.content_blocks:

    if block["type"] == "text":
        print(block["text"])

    elif block["type"] == "reasoning":
        print("Reasoning block received")
```

The exact block types depend on model capabilities and provider support.

### 20.3 Multimodal messages

Modern example:

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content_blocks=[
        {
            "type": "text",
            "text": "Describe this image.",
        },
        {
            "type": "image",
            "url": "https://example.com/image.jpg",
        },
    ]
)

response = model.invoke([message])
```

Use the content-block format documented for the selected provider and model.

### 20.4 Output serialization

Standard content blocks are not necessarily serialized into the message's `content` field by default.

If an application depends on serialized v1 content, configure it explicitly:

```bash
export LC_OUTPUT_VERSION=v1
```

Or during model initialization:

```python
model = init_chat_model(
    "YOUR_MODEL_NAME",
    output_version="v1",
)
```

### 20.5 Migration requirements

- Review code that directly inspects provider-native content.
- Prefer `content_blocks` for normalized content access.
- Test text, image, audio, and other supported modalities.
- Review API serialization behavior.
- Update frontend consumers that assume a specific content shape.

---

## 21. Migrating Message Properties and Constructors

### 21.1 Message text property

The message `.text()` method is moving toward property access.

Earlier:

```python
text = response.text()
```

Modern:

```python
text = response.text
```

The method form may continue to work with a deprecation warning in applicable versions, but it should be replaced before a future major-version removal.

### 21.2 AIMessage example parameter

The `example` parameter was removed from `AIMessage`.

Earlier:

```python
from langchain_core.messages import AIMessage

message = AIMessage(
    content="Hello",
    example=True,
)
```

Modern:

```python
from langchain_core.messages import AIMessage

message = AIMessage(
    content="Hello",
    additional_kwargs={
        "example": True,
    },
)
```

Use `additional_kwargs` only for appropriate extra metadata. Do not assume that arbitrary metadata has standardized semantics across providers.

---

# PART V — LANGGRAPH AND RUNTIME MIGRATION

## 22. Choosing Between create_agent and LangGraph

LangChain agents are built on LangGraph.

This means developers can use a high-level agent API for standard patterns and LangGraph directly when more control is required.

### 22.1 Use create_agent when

- You need a standard tool-calling agent.
- The agent follows a common model-tool loop.
- Middleware provides sufficient customization.
- You want a high-level API.

### 22.2 Use LangGraph directly when

- You need explicit graph state.
- You need deterministic and agentic nodes together.
- You need custom routing.
- You need cycles and loops.
- You need complex human approval.
- You need durable multi-step workflows.
- You need custom recovery logic.

### 22.3 Decision diagram

```text
                 Application Requirement
                           |
                           v
                  Standard Agent Loop?
                           |
                 +---------+---------+
                 |                   |
                Yes                  No
                 |                   |
                 v                   v
            create_agent         LangGraph
                 |                   |
                 v                   v
             Middleware        Custom Graph
                 |                   |
                 +---------+---------+
                           |
                           v
                       Application
```

### 22.4 Important distinction

Do not migrate every `create_react_agent` implementation to `create_agent` mechanically.

If the original application depends heavily on custom graph topology, custom nodes, specialized state transitions, or other LangGraph functionality, it may be more appropriate to retain or redesign the workflow directly with LangGraph.

---

## 23. Migrating Runtime Context

Earlier applications commonly passed static context through:

```python
config={
    "configurable": {
        "user_id": "user-123",
        "session_id": "session-456",
    }
}
```

Modern `create_agent` supports a dedicated `context` argument for static runtime context.

### 23.1 Define context

```python
from dataclasses import dataclass

@dataclass
class RequestContext:
    user_id: str
    tenant_id: str
    session_id: str
```

### 23.2 Configure the agent

```python
agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=tools,
    context_schema=RequestContext,
)
```

### 23.3 Invoke with context

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Find my recent support tickets.",
            }
        ]
    },
    context=RequestContext(
        user_id="user-123",
        tenant_id="tenant-456",
        session_id="session-789",
    ),
)
```

### 23.4 Why use explicit context?

- Separates static request metadata from conversation state.
- Makes dependencies clearer.
- Supports middleware and tools.
- Reduces reliance on generic configuration dictionaries.
- Makes authorization context easier to reason about.

The old `configurable` pattern remains compatible in applicable workflows. Migrate new agent code to explicit context where appropriate.

Never trust identifiers supplied directly by the model or user as proof of identity or tenant ownership.

---

## 24. Migrating Streaming Event Consumers

Agent streaming consumers sometimes depend on internal node names.

In v1, the agent model node is named `"model"` rather than `"agent"` in the relevant streaming event metadata.

### 24.1 Earlier event filtering

```python
if event_node == "agent":
    process_event(event)
```

### 24.2 Updated filtering

```python
if event_node == "model":
    process_event(event)
```

### 24.3 Migration checklist

- Search for hardcoded `"agent"` node names.
- Review event filtering.
- Review custom dashboards.
- Review streaming UI adapters.
- Test tool events separately from model events.
- Test partial and final message chunks.

Do not assume all event names in every custom LangGraph workflow change. Update only the event identifiers affected by the migration.

---

# PART VI — PACKAGE AND API BREAKING CHANGES

## 25. Python Version Compatibility

LangChain v1 introduced higher minimum Python requirements.

| Version                                | Minimum Python requirement |
| -------------------------------------- | -------------------------- |
| LangChain 1.0 / `langchain-core` 1.0 | Python 3.10                |
| LangChain 1.5 / `langchain-core` 1.8 | Python 3.11                |

Verify the exact package requirements for the version you plan to install.

Before upgrading:

```bash
python --version
```

If required, create a new environment using a supported Python version.

### 25.1 Virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

Linux/macOS:

```bash
python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip
```

---

## 26. Updated Chat Model Return Types

Chat model invocation now has a more specific return type signature.

The expected return type is `AIMessage` rather than the broader `BaseMessage` in the relevant chat model interfaces.

This particularly affects custom chat model implementations.

### Earlier conceptual signature

The following is pseudocode illustrating the return-type distinction; it is not a complete implementation:

```text
bind_tools(...) -> Runnable[..., BaseMessage]
```

### Modern signature

The following is also pseudocode, not a copy-ready method implementation:

```text
bind_tools(...) -> Runnable[..., AIMessage]
```

When implementing custom chat models:

- Review type annotations.
- Review custom message handling.
- Check tool-call metadata.
- Test streaming chunks.
- Verify serialization.
- Ensure compatibility with the current core interfaces.

Do not change custom model return types blindly without reviewing the base class contract.

---

## 27. Provider-Specific Migration Considerations

Not all migration changes are part of the central `langchain` package.

Provider integrations can change defaults independently.

### 27.1 OpenAI Responses API output

For `langchain-openai`, the default representation of Responses API output changed in v1-related behavior.

If an existing application depends on the previous output format, explicitly select the compatible version where supported:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="YOUR_MODEL_NAME",
    output_version="v0",
)
```

For new development, review standardized content-block handling and the selected output version.

### 27.2 Anthropic max_tokens default

The default `max_tokens` behavior in `langchain-anthropic` changed to use higher values based on the selected model rather than always relying on the earlier default of `1024`.

If your application depends on the old limit, configure it explicitly:

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(
    model="YOUR_MODEL_NAME",
    max_tokens=1024,
)
```

### 27.3 Migration principle

Provider defaults are part of application behavior.

Always review:

- Model parameters.
- Maximum output tokens.
- Tool-calling behavior.
- Structured output support.
- Streaming event structure.
- Content serialization.
- Usage metadata.
- Provider-specific error handling.

---

# PART VII — PRACTICAL MIGRATION WORKFLOW

## 28. Step-by-Step Migration Strategy

Do not upgrade a large production application by changing every import and API at once.

Use an incremental migration.

### Phase 1: Inventory

Identify:

- Installed LangChain packages.
- Python version.
- Legacy imports.
- Deprecated APIs.
- Custom model implementations.
- Memory implementations.
- Agent creation functions.
- Streaming consumers.
- Provider-specific configuration.

Useful commands:

```bash
pip freeze
```

```bash
pip show langchain
pip show langchain-core
pip show langgraph
pip show langchain-classic
```

### Phase 2: Establish a baseline

Before changing dependencies, record:

- Current test results.
- Existing application behavior.
- Model outputs on representative examples.
- Retrieval quality.
- Tool execution behavior.
- Latency.
- Token usage.
- Error rates.

This baseline is essential for detecting regressions.

### Phase 3: Create a migration branch

```bash
git checkout -b migration/langchain-v1
```

Commit the current working state before upgrading.

### Phase 4: Upgrade dependencies in an isolated environment

```bash
pip install --upgrade langchain langchain-core langgraph
pip install langchain-classic
```

Install the provider integrations used by the application.

Avoid uncontrolled upgrades in the production environment.

### Phase 5: Repair imports

Move imports for retained legacy features to `langchain_classic`.

Move new agent implementations to `langchain.agents`.

Update other imports according to the official migration guide.

### Phase 6: Migrate critical APIs

Recommended order:

1. Model and provider initialization.
2. Prompts and Runnable composition.
3. Legacy chains.
4. Retrievers and RAG.
5. Conversation history and memory.
6. Agent creation.
7. Middleware and custom state.
8. Structured output.
9. Streaming consumers.
10. Persistence and deployment integration.

### Phase 7: Validate behavior

Run:

- Unit tests.
- Integration tests.
- Agent behavior tests.
- Retrieval evaluations.
- Tool authorization tests.
- Streaming tests.
- Load tests.
- Cost comparisons.

### Phase 8: Canary deployment

Deploy the migrated application to a limited percentage of traffic.

Compare:

- Error rates.
- Latency.
- Model usage.
- Token consumption.
- Retrieval quality.
- Tool failures.
- User-reported issues.

### Phase 9: Rollout and cleanup

After successful validation:

- Complete the rollout.
- Remove unused legacy dependencies.
- Remove compatibility wrappers no longer needed.
- Update documentation.
- Lock dependency versions.
- Archive the migration branch after merging.

---

## 29. Automated Legacy API Discovery

Before migration, search the repository for older APIs.

### 29.1 PowerShell search

From the project root:

```powershell
$patterns = @(
    "LLMChain",
    "ConversationChain",
    "RetrievalQA",
    "ConversationalRetrievalChain",
    "ConversationBufferMemory",
    "ConversationSummaryMemory",
    "create_react_agent",
    "pre_model_hook",
    "post_model_hook",
    "OutputFixingParser",
    "langchain\.chains",
    "langchain\.retrievers",
    "langchain\.indexes",
    "langchain import hub"
)

Get-ChildItem -Recurse -File -Include *.py |
    Select-String -Pattern $patterns
```

### 29.2 ripgrep search

```bash
rg -n \
"LLMChain|ConversationChain|RetrievalQA|ConversationalRetrievalChain|ConversationBufferMemory|ConversationSummaryMemory|create_react_agent|pre_model_hook|post_model_hook|OutputFixingParser" \
.
```

Search imports separately:

```bash
rg -n \
"from langchain\.(chains|retrievers|indexes)|from langchain import hub" \
.
```

### 29.3 Classify results

Create a migration inventory:

| File             | Legacy API                   | Migration                         | Priority |
| ---------------- | ---------------------------- | --------------------------------- | -------- |
| `chains.py`    | `LLMChain`                 | Runnable pipeline                 | High     |
| `rag.py`       | `RetrievalQA`              | Explicit RAG                      | High     |
| `memory.py`    | `ConversationBufferMemory` | Message history                   | High     |
| `agent.py`     | `create_react_agent`       | `create_agent`                  | High     |
| `parser.py`    | `OutputFixingParser`       | Structured output                 | Medium   |
| `retriever.py` | Legacy retriever             | Modern retriever or compatibility | Medium   |

A search result does not automatically mean the code is broken. Review the installed version and usage context.

---

## 30. Dependency Management and Version Pinning

A successful migration requires reproducible dependency versions.

### 30.1 Why pin versions?

Uncontrolled package upgrades can introduce:

- API changes.
- Provider integration changes.
- Dependency conflicts.
- Different model defaults.
- Serialization changes.
- Runtime incompatibilities.

### 30.2 Example requirements file

The following is a structural example. Replace placeholders with versions tested and approved for the application.

```text
langchain==<validated-version>
langchain-core==<compatible-version>
langchain-classic==<validated-version>
langgraph==<validated-version>

langchain-openai==<validated-version>
langsmith==<validated-version>

pydantic==<validated-version>
python-dotenv==<validated-version>
```

Do not copy placeholder versions into a production requirements file.

### 30.3 Check dependency consistency

```bash
pip check
```

### 30.4 Rebuild from a clean environment

```bash
python -m pip install -r requirements.txt
```

Run this in a fresh environment before declaring the migration complete.

---

## 31. Compatibility Layer Pattern

A compatibility layer helps applications migrate gradually.

Instead of changing every service at once, define a stable application-facing interface.

### 31.1 Architecture

```text
              Application Services
                       |
                       v
               Model / RAG Interface
                       |
             +---------+---------+
             |                   |
             v                   v
        Legacy Adapter       Modern Adapter
             |                   |
             v                   v
       Classic API         Runnable / Agent
             |                   |
             +---------+---------+
                       |
                       v
                   Providers
```

### 31.2 Example model interface

```python
from typing import Protocol

class TextGenerator(Protocol):

    def generate(self, question: str) -> str:
        ...
```

### 31.3 Modern implementation

```python
class RunnableGenerator:

    def __init__(self, chain):
        self.chain = chain

    def generate(self, question: str) -> str:
        return self.chain.invoke({
            "question": question,
        })
```

### 31.4 Service depends on interface

```python
class QuestionService:

    def __init__(self, generator):
        self.generator = generator

    def answer(self, question: str) -> str:
        return self.generator.generate(question)
```

This reduces the number of modules that must change during migration.

Keep compatibility layers temporary and remove them once all consumers have migrated.

---

# PART VIII — TESTING AND MIGRATION SAFETY

## 32. Migration Testing Strategy

A successful migration means preserving intended application behavior, not simply eliminating import errors.

### 32.1 Unit testing

Test:

- Prompt construction.
- Input validation.
- Output parsing.
- Data transformation.
- State updates.
- Routing.
- Business logic.

### 32.2 Integration testing

Test:

- Model invocation.
- Provider authentication.
- Tool execution.
- Retriever integration.
- Database persistence.
- Checkpoint recovery.
- Streaming.

### 32.3 Regression testing

Run the same representative dataset against the old and new implementations.

Compare:

| Metric             | Purpose                                           |
| ------------------ | ------------------------------------------------- |
| Answer correctness | Does the system answer correctly?                 |
| Groundedness       | Is the answer supported by retrieved information? |
| Retrieval recall   | Are relevant documents retrieved?                 |
| Tool accuracy      | Does the agent choose the correct tools?          |
| Schema validity    | Is structured output valid?                       |
| Latency            | Did execution become slower?                      |
| Token usage        | Did model consumption increase?                   |
| Cost               | Did total cost change?                            |
| Error rate         | Are failures more frequent?                       |

### 32.4 Semantic equivalence

Do not expect identical generated text after changing models, prompts, middleware, or orchestration.

Evaluate equivalent behavior rather than exact string equality.

For deterministic components, exact assertions remain appropriate.

### 32.5 Rollback readiness

Before production deployment:

- Preserve the previous dependency lockfile.
- Preserve the previous deployment artifact.
- Maintain a rollback procedure.
- Keep database migrations backward-compatible where possible.
- Avoid irreversible state transformations during rollout.

---

## 33. Common Migration Failures

### 33.1 Updating imports without updating architecture

**Problem:** Moving every legacy import into `langchain_classic` and calling the application modernized.

**Why it fails:** The code continues to rely on legacy abstractions and may retain the same maintenance problems.

**Better:** Use the compatibility package temporarily, then migrate important workflows to current APIs.

### 33.2 Migrating all components simultaneously

**Problem:** Updating agents, memory, retrievers, models, and streaming in one large change.

**Why it fails:**

- Difficult fault isolation.
- Larger regression surface.
- Harder rollback.
- More difficult code review.

**Better:** Migrate incrementally, with tests at each stage.

### 33.3 Assuming legacy memory equals a checkpointer

**Problem:** Replacing `ConversationBufferMemory` with a checkpointer and assuming all previous memory behavior is preserved.

**Why it fails:** Message history, long-term memory, workflow checkpoints, and business records have different responsibilities.

**Better:** Define state ownership and persistence requirements explicitly.

### 33.4 Replacing every chain with an agent

**Problem:** Converting predictable pipelines into agentic workflows.

**Why it fails:**

- More model calls.
- Higher cost.
- Less deterministic execution.
- More complicated failure handling.

**Better:** Use LCEL for straightforward composition and LangGraph for complex orchestration.

### 33.5 Assuming structured output guarantees correctness

**Problem:** Accepting every schema-valid response.

**Why it fails:** Valid structure does not prove factual correctness or business authorization.

**Better:** Apply domain validation and policy enforcement.

### 33.6 Ignoring streaming changes

**Problem:** Migrating agent creation but leaving streaming consumers unchanged.

**Why it fails:** Event filters and UI integrations may depend on old node names or content structures.

**Better:** Test streaming end to end.

### 33.7 Ignoring provider defaults

**Problem:** Assuming a package upgrade changes only imports.

**Why it fails:** Token limits, content formats, and provider behavior may also change.

**Better:** Explicitly configure behavior that matters to the application.

### 33.8 Upgrading dependencies without a lockfile

**Problem:** Using unconstrained latest dependencies in production.

**Why it fails:** Reproducibility and rollback become difficult.

**Better:** Pin and test a compatible package set.

---

# PART IX — COMPLETE MIGRATION EXAMPLE

## 34. Legacy Support Assistant

Consider an older application that uses:

- `LLMChain`
- `ConversationBufferMemory`
- `RetrievalQA`
- `create_react_agent`

Its architecture:

```text
               User Question
                      |
                      v
             ConversationChain
                      |
              +-------+-------+
              |               |
              v               v
            Memory         RetrievalQA
              |               |
              |               v
              |            Retriever
              |               |
              |               v
              |             LLM
              |               |
              +-------+-------+
                      |
                      v
                    Agent
                      |
                      v
                   Response
```

### 34.1 Migration target

```text
                  User Request
                        |
                        v
                 Request Validation
                        |
                        v
                 Trusted User Context
                        |
                        v
                Conversation Persistence
                        |
                        v
                 LangChain Application
                        |
             +----------+----------+
             |                     |
             v                     v
         RAG Pipeline          Agent Tools
             |                     |
             v                     v
         Retriever           Authorized Services
             |                     |
             +----------+----------+
                        |
                        v
                  Output Validation
                        |
                        v
                     Response
```

### 34.2 Modern RAG component

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

def retrieve_context(data):
    documents = retriever.invoke(
        data["question"]
    )

    return {
        "question": data["question"],
        "context": "\n\n".join(
            doc.page_content
            for doc in documents
        ),
    }

rag_prompt = ChatPromptTemplate.from_template(
    """
    You are a support assistant.

    Answer using the supplied knowledge.

    Context:
    {context}

    Question:
    {question}

    If the answer is not present in the context,
    say that you do not have sufficient information.
    """
)

rag_chain = (
    RunnableLambda(retrieve_context)
    | rag_prompt
    | model
    | StrOutputParser()
)
```

### 34.3 Modern agent component

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def search_ticket(ticket_id: str) -> str:
    """Search for a support ticket by its identifier."""
    # Call the authorized ticket service here.
    return "Ticket status: In Progress"

agent = create_agent(
    model="YOUR_MODEL_NAME",
    tools=[search_ticket],
    system_prompt=(
        "You are a customer support assistant. "
        "Use authorized tools when appropriate."
    ),
)
```

The ticket service must independently enforce user authorization and tenant ownership.

### 34.4 Application service

```python
class SupportAssistant:

    def __init__(self, rag_chain, agent):
        self.rag_chain = rag_chain
        self.agent = agent

    def answer_knowledge_question(self, question):
        return self.rag_chain.invoke({
            "question": question,
        })

    def answer_with_tools(self, question):
        return self.agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        })
```

### 34.5 Further production work

This example is intentionally modular. A complete application should additionally implement:

- Authentication.
- Tenant isolation.
- Persistent conversation history.
- Workflow checkpoints where required.
- Tool authorization.
- Human approval for sensitive operations.
- Error handling.
- Observability.
- Evaluation.
- Rate limits and budgets.

---

## 35. Migration Decision Matrix

| Situation                            | Recommended decision                                                  |
| ------------------------------------ | --------------------------------------------------------------------- |
| Existing `LLMChain` application    | Temporarily retain through `langchain-classic`; migrate to Runnable |
| Existing `RetrievalQA` application | Build explicit RAG pipeline                                           |
| Existing conversation memory         | Design explicit message history and persistence                       |
| Standard ReAct agent                 | Migrate to `create_agent`                                           |
| Complex custom agent graph           | Evaluate direct LangGraph usage                                       |
| Legacy retriever still required      | Retain compatibility package                                          |
| New retrieval implementation         | Use current retriever and vector-store integrations                   |
| Legacy output parser                 | Evaluate structured output or retain compatibility temporarily        |
| Custom pre/post hooks                | Migrate to middleware                                                 |
| Custom agent state                   | Use supported `TypedDict` state design                              |
| Dynamic model routing                | Use middleware                                                        |
| Old streaming event filters          | Review node and content changes                                       |
| Provider-specific content processing | Evaluate standard content blocks                                      |
| Large production application         | Incremental migration with compatibility boundaries                   |

---

## 36. Enterprise Migration Checklist

### Environment

- [ ] Python version is supported.
- [ ] Virtual environment is isolated.
- [ ] Dependencies are reviewed.
- [ ] Package versions are pinned.
- [ ] Dependency conflicts are resolved.
- [ ] Clean installation succeeds.

### Package migration

- [ ] Legacy imports identified.
- [ ] Compatibility imports updated.
- [ ] Provider integrations installed separately.
- [ ] Unnecessary community re-exports removed.
- [ ] New application code uses modern package namespaces.

### Chain migration

- [ ] `LLMChain` reviewed.
- [ ] Sequential chains reviewed.
- [ ] `RetrievalQA` reviewed.
- [ ] Conversational retrieval reviewed.
- [ ] Document combination chains reviewed.
- [ ] Runnable composition tested.

### Memory migration

- [ ] Legacy memory dependencies identified.
- [ ] Message history ownership defined.
- [ ] Checkpointer requirements defined.
- [ ] Long-term memory separated from conversation state.
- [ ] Retention and deletion policies reviewed.
- [ ] Multi-tenant isolation tested.

### Agent migration

- [ ] `create_react_agent` reviewed.
- [ ] `create_agent` adopted where appropriate.
- [ ] `prompt` changed to `system_prompt`.
- [ ] Dynamic prompts migrated.
- [ ] Pre-model hooks migrated.
- [ ] Post-model hooks migrated.
- [ ] ToolNode usage reviewed.
- [ ] Tool error middleware tested.
- [ ] Custom state uses supported schemas.
- [ ] Dynamic model selection migrated.
- [ ] Human approval behavior tested.

### Structured output and messages

- [ ] Structured output strategy selected.
- [ ] Prompted output dependencies removed.
- [ ] Provider content formats reviewed.
- [ ] `content_blocks` evaluated.
- [ ] `.text()` usage reviewed.
- [ ] Removed `AIMessage` parameters addressed.
- [ ] Serialization behavior tested.

### Runtime and streaming

- [ ] Static runtime context reviewed.
- [ ] Streaming node filters updated.
- [ ] Tool streaming tested.
- [ ] Message chunk handling tested.
- [ ] Async execution tested.
- [ ] Persistence and recovery tested.

### Production readiness

- [ ] Unit tests pass.
- [ ] Integration tests pass.
- [ ] Regression evaluations pass.
- [ ] Security tests pass.
- [ ] Retrieval quality verified.
- [ ] Cost and latency measured.
- [ ] Canary deployment completed.
- [ ] Rollback plan tested.
- [ ] Documentation updated.

---

## 37. Expert Interview Questions and Answers

### Q1. What changed in LangChain v1?

**Answer:** LangChain v1 streamlined the main package namespace around modern agent-building abstractions. Legacy chains, retrievers, indexing, and other functionality moved to `langchain-classic`. The agent API now recommends `create_agent`, with middleware-based customization and updated structured-output strategies.

### Q2. What is `langchain-classic`?

**Answer:** It is a compatibility package containing legacy LangChain functionality that was moved out of the main package in v1. It supports maintenance and gradual migration of existing applications.

### Q3. Should new projects use `langchain-classic`?

**Answer:** Generally no. New projects should prefer current LangChain interfaces, Runnable composition, modern agents, and LangGraph where appropriate. Use `langchain-classic` when an existing dependency requires legacy functionality.

### Q4. What replaces `LLMChain`?

**Answer:** In most straightforward cases, use LCEL composition:

```python
chain = prompt | model | output_parser
```

This makes each stage explicit and composable.

### Q5. What replaces `RetrievalQA`?

**Answer:** An explicit RAG pipeline containing retrieval, document formatting, prompt construction, model invocation, and output processing. This makes retrieval and authorization behavior easier to customize.

### Q6. Does `create_agent` replace LangGraph?

**Answer:** No. `create_agent` is a higher-level agent API built on LangGraph. LangGraph remains appropriate for complex stateful workflows, custom graph topologies, conditional transitions, and durable orchestration.

### Q7. What replaces `create_react_agent`?

**Answer:** For standard agent workflows, use `langchain.agents.create_agent`. Applications that rely on specialized graph behavior should evaluate direct LangGraph usage instead of mechanically replacing the API.

### Q8. What replaces `pre_model_hook` and `post_model_hook`?

**Answer:** Middleware methods such as `before_model` and `after_model` provide the modern customization approach. Middleware can also implement model and tool-call wrappers.

### Q9. What replaces legacy conversation memory?

**Answer:** There is no single universal replacement. Use message history for conversation messages, checkpointers for durable workflow state, stores for longer-term memory, and application databases for authoritative business records.

### Q10. Why is `TypedDict` important in agent migration?

**Answer:** LangChain v1 `create_agent` uses `TypedDict`-based state schemas. Older Pydantic-based or dataclass agent state definitions need to be reviewed and adapted.

### Q11. What replaces prompted JSON output?

**Answer:** Use structured output strategies such as `ToolStrategy` or `ProviderStrategy`, depending on model/provider capabilities.

### Q12. What is the difference between `content` and `content_blocks`?

**Answer:** `content` retains the message's existing content representation, while `content_blocks` provides a standardized provider-agnostic view of supported message content.

### Q13. Why is migration more than an import change?

**Answer:** Imports are only one part of a migration. Runtime context, state management, streaming events, provider defaults, middleware, and execution behavior may also change.

### Q14. How do you migrate a large production LangChain application safely?

**Answer:** Inventory legacy APIs, establish a baseline, upgrade in an isolated environment, migrate incrementally, test behavior, deploy through a canary, monitor results, and preserve rollback capability.

### Q15. How do you know when to retain a legacy API?

**Answer:** Retain it temporarily when replacing it introduces disproportionate risk or when a dependency requires it. Establish a clear compatibility boundary and a removal plan.

### Q16. What is the biggest migration mistake?

**Answer:** Treating a successful installation or import update as proof of a successful migration. The real requirement is preserving intended behavior, security, reliability, and performance.

---

## 38. Hands-On Migration Exercises

### Beginner

1. Install `langchain-classic` in a test environment.
2. Locate a legacy `LLMChain` implementation.
3. Replace it with a Runnable pipeline.
4. Compare both outputs.
5. Update legacy imports.

### Intermediate

6. Migrate a sequential chain to LCEL.
7. Replace `RetrievalQA` with explicit RAG.
8. Replace a conversational retrieval chain with query rewriting and retrieval.
9. Migrate conversation history to an explicit history abstraction.
10. Create a test suite for migrated components.

### Advanced

11. Migrate `create_react_agent` to `create_agent`.
12. Replace static `prompt` configuration with `system_prompt`.
13. Convert pre-model hooks into middleware.
14. Convert post-model hooks into middleware.
15. Migrate dynamic model selection.
16. Migrate custom state to `TypedDict`.
17. Migrate structured output to `ToolStrategy`.
18. Update streaming event filters.
19. Migrate static runtime metadata to `context`.
20. Implement a compatibility adapter.

### Expert

21. Migrate a multi-agent application without changing business behavior.
22. Design a backward-compatible checkpoint schema migration.
23. Run old and new implementations against the same evaluation dataset.
24. Compare provider token usage and latency.
25. Implement a canary rollout and rollback strategy.
26. Build an automated legacy API discovery script.
27. Remove unused compatibility dependencies.
28. Document the final architecture and migration decisions.

---

## 39. Final Revision Summary

| Topic                    | Essential knowledge                                    |
| ------------------------ | ------------------------------------------------------ |
| LangChain evolution      | Chain-centric architecture to modern composable APIs   |
| Package migration        | Main package streamlined; legacy functionality moved   |
| `langchain-classic`    | Compatibility and maintenance                          |
| `LLMChain`             | Runnable composition                                   |
| `RetrievalQA`          | Explicit RAG                                           |
| Conversational retrieval | Query rewriting + retrieval + generation               |
| Legacy memory            | Message history, checkpointers, stores                 |
| `create_react_agent`   | `create_agent` for standard agents                   |
| Agent hooks              | Middleware                                             |
| Dynamic prompts          | Dynamic prompt middleware                              |
| Custom state             | `TypedDict`                                          |
| Tool errors              | `wrap_tool_call` middleware                          |
| Structured output        | Tool and provider strategies                           |
| Message migration        | Standard content blocks                                |
| Runtime context          | Explicit `context`                                   |
| Streaming                | Review `"agent"` to `"model"` node change          |
| Provider behavior        | Review output formats and defaults                     |
| Migration strategy       | Inventory, baseline, incremental migration, evaluation |
| Production rollout       | Canary, monitoring, rollback                           |

---

## 40. Key Takeaways

1. LangChain v1 simplified the main package to focus on modern application and agent-building abstractions.
2. `langchain-classic` preserves important legacy functionality for existing applications.
3. `LLMChain` can usually be replaced with Runnable composition.
4. Legacy RAG chains should generally be migrated to explicit retrieval and generation pipelines.
5. Legacy memory classes should be replaced with clearly defined message history, persistence, and state-management designs.
6. `create_agent` is the recommended high-level API for standard agent workflows.
7. LangGraph remains the right choice for custom stateful orchestration.
8. Middleware replaces older agent hook patterns.
9. Structured output strategies are preferable to relying on prompt-only JSON formatting.
10. Provider defaults, content serialization, and streaming behavior must be tested.
11. A migration is successful only when application behavior and operational guarantees are preserved.
12. Compatibility packages should support migration, not become an excuse to avoid modernization indefinitely.

**Expert migration principle:** Preserve behavior first, modernize architecture incrementally, and remove legacy dependencies only after the replacement has been tested under realistic application conditions.

---

## 41. Official References

### LangChain migration

- [LangChain v1 Migration Guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)
- [What&#39;s New in LangChain v1](https://docs.langchain.com/oss/python/releases/langchain-v1)
- [LangChain Classic API Reference](https://reference.langchain.com/python/langchain-classic)

### Modern LangChain APIs

- [LangChain Overview](https://docs.langchain.com/oss/python/langchain/overview)
- [Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [Middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- [Models](https://docs.langchain.com/oss/python/langchain/models)
- [Messages](https://docs.langchain.com/oss/python/langchain/messages)
- [Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [Tools](https://docs.langchain.com/oss/python/langchain/tools)

### LangGraph

- [LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph Migration Guides](https://docs.langchain.com/oss/python/migrate/langgraph-v1)

### LangSmith

- [LangSmith Documentation](https://docs.langchain.com/langsmith/home)
- [Tracing and Observability](https://docs.langchain.com/langsmith/observability)
- [Evaluation](https://docs.langchain.com/langsmith/evaluation)

---

**End of Chapter 32 — LangChain Legacy APIs and Migration**
