
# 14. Conversation History and Memory in LangChain

## 1. Introduction

Conversation history and memory enable an AI application to maintain context across multiple interactions.

Without conversation history, an LLM generally processes each request independently. It cannot reliably know what the user said in previous turns unless that information is included in the current model input.

LangChain provides message abstractions, prompt templates, Runnables, and integrations that help applications manage conversational context.

Modern LangChain applications should distinguish between:

1. **Conversation history:** Messages exchanged during a conversation.
2. **Short-term memory:** Information maintained within a conversation or session.
3. **Long-term memory:** Information retained across conversations.
4. **External knowledge:** Information retrieved from documents or databases through RAG.
5. **Application state:** Structured information maintained by the application or workflow.

These concepts are related but are not interchangeable.

### 1.1 Why Conversation History Is Needed

Consider this interaction:

```text
User:
What is LangChain?

Assistant:
LangChain is a framework for building LLM applications.

User:
What are its main components?

Assistant:
Its main components include models, prompts, tools,
retrievers, agents, and Runnables.
```

The second question depends on the previous conversation. Without history, the model may not understand what "its" refers to.

### 1.2 Basic Conversation Flow

```text
User Message
     |
     v
Conversation History
     |
     v
Prompt Construction
     |
     v
Language Model
     |
     v
Assistant Response
     |
     v
Update Conversation History
     |
     v
Next User Message
```

### 1.3 Conversation History vs Memory vs RAG

| Concept              | Purpose                                    | Example                               |
| -------------------- | ------------------------------------------ | ------------------------------------- |
| Conversation history | Preserve messages from a conversation      | Previous questions and answers        |
| Short-term memory    | Maintain relevant context during a session | Current task requirements             |
| Long-term memory     | Retain useful information across sessions  | User's preferred programming language |
| RAG                  | Retrieve external knowledge                | Company documentation                 |
| Application state    | Store structured workflow data             | Current order status                  |

**Important:** Conversation history does not automatically provide persistent memory. An application must decide what to store, how long to retain it, and when to retrieve it.

---

## 2. LangChain Message Architecture

LangChain represents conversational interactions using message objects.

Messages provide a structured representation of the information passed to chat models.

### 2.1 Main Message Types

| Message type      | Purpose                                |
| ----------------- | -------------------------------------- |
| `SystemMessage` | Supplies high-level model instructions |
| `HumanMessage`  | Represents user input                  |
| `AIMessage`     | Represents assistant output            |
| `ToolMessage`   | Represents tool execution results      |
| `ChatMessage`   | Supports a custom role where needed    |

### 2.2 Import Message Classes

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)
```

### 2.3 System Message

A system message provides instructions that guide model behavior.

```python
system_message = SystemMessage(
    content="You are a helpful Python programming assistant."
)
```

System instructions should define the assistant's role, boundaries, and expected behavior.

### 2.4 Human Message

```python
human_message = HumanMessage(
    content="Explain Python decorators."
)
```

### 2.5 AI Message

```python
ai_message = AIMessage(
    content="A decorator modifies or extends a function's behavior."
)
```

### 2.6 Tool Message

A tool message contains the result returned by a tool.

```python
tool_message = ToolMessage(
    content="Temperature: 28°C",
    tool_call_id="call_123"
)
```

In actual tool-calling workflows, the `tool_call_id` must correspond to the relevant tool call.

### 2.7 Create a Message List

```python
messages = [
    SystemMessage(
        content="You are a technical assistant."
    ),
    HumanMessage(
        content="What is LangChain?"
    ),
    AIMessage(
        content="LangChain is a framework for building LLM applications."
    ),
    HumanMessage(
        content="Explain its Runnable interface."
    )
]
```

Invoke a chat model:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

response = llm.invoke(messages)

print(response.content)
```

The example model name is illustrative. Use a model supported by the selected provider.

---

## 3. What Is Conversation History?

Conversation history is an ordered sequence of messages representing previous interactions.

A simple conversation:

```text
Turn 1:
Human: What is RAG?
AI: RAG combines retrieval and generation.

Turn 2:
Human: Why do we need embeddings?
AI: Embeddings represent text as numerical vectors.

Turn 3:
Human: How are they used in it?
AI: Embeddings help retrieve relevant documents in a RAG system.
```

The application can retain these messages and include the relevant ones in later model requests.

### 3.1 Message Ordering

Conversation order matters.

A typical sequence is:

```python
messages = [
    SystemMessage(content="You are an AI assistant."),
    HumanMessage(content="Explain embeddings."),
    AIMessage(content="Embeddings represent semantic information."),
    HumanMessage(content="Where are they used?")
]
```

The model uses the preceding messages to interpret the latest question.

### 3.2 Conversation History Is Not the Entire Database

A production system may have millions of conversations.

Sending every historical message to the model is usually impractical because of:

- Context-window limits.
- Increased token cost.
- Higher latency.
- Irrelevant historical information.
- Privacy and data-retention requirements.

Applications should retrieve or summarize relevant history rather than blindly including everything.

---

## 4. Building a Basic Conversation with LangChain

### 4.1 Initialize a Chat Model

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.7
)
```

### 4.2 Maintain History Manually

```python
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

chat_history = []

def chat(user_input):
    messages = [
        HumanMessage(content=user_input)
    ]

    response = llm.invoke(
        chat_history + messages
    )

    chat_history.append(
        HumanMessage(content=user_input)
    )

    chat_history.append(
        AIMessage(content=response.content)
    )

    return response.content
```

Usage:

```python
print(chat("What is LangChain?"))

print(chat("What is its Runnable interface?"))

print(chat("Give me a practical example."))
```

This implementation demonstrates the basic idea.

However, it has limitations:

- History is stored only in application memory.
- Restarting the process loses the conversation.
- All previous messages are included.
- There is no session isolation.
- There is no persistence layer.
- There is no history trimming.

It is suitable for learning, not a complete production design.

### 4.3 Important Implementation Detail

The example stores the original user input and assistant response. It does not store every intermediate model or tool event.

For tool-calling conversations, preserve the complete valid message sequence, including AI tool-call messages and corresponding tool results.

---

## 5. Prompt Templates with Conversation History

Prompt templates make conversation history an explicit input to model execution.

### 5.1 ChatPromptTemplate

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful technical assistant."
    ),
    (
        "placeholder",
        "{chat_history}"
    ),
    (
        "human",
        "{input}"
    )
])
```

The `placeholder` message entry allows a list of messages to be inserted into the prompt.

### 5.2 Invoke with History

```python
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

history = [
    HumanMessage(content="What is LangChain?"),
    AIMessage(content="LangChain helps build LLM applications.")
]

messages = prompt.invoke({
    "chat_history": history,
    "input": "What is its main purpose?"
})

response = llm.invoke(messages)

print(response.content)
```

### 5.3 Runnable Composition

A conversational chain can be built using LCEL.

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

chain = (
    prompt
    | llm
    | StrOutputParser()
)
```

Invoke:

```python
result = chain.invoke({
    "chat_history": history,
    "input": "Explain its architecture."
})
```

The application is responsible for supplying and updating `chat_history`.

---

## 6. RunnableWithMessageHistory

`RunnableWithMessageHistory` is a LangChain Core abstraction for connecting a Runnable to a configurable message-history implementation.

It helps applications:

- Load conversation history before execution.
- Include history in model input.
- Store new human and AI messages.
- Separate conversations using session identifiers.

It is useful when a Runnable should automatically read and update conversation history.

### 6.1 Import

```python
from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)
```

### 6.2 InMemoryChatMessageHistory

LangChain provides an in-memory message-history implementation.

```python
from langchain_core.chat_history import (
    InMemoryChatMessageHistory
)

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]
```

This dictionary creates a separate history for each session ID.

### 6.3 Create a Conversational Runnable

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. "
        "Use conversation history when relevant."
    ),
    MessagesPlaceholder(
        variable_name="chat_history"
    ),
    (
        "human",
        "{input}"
    )
])

chain = prompt | llm
```

### 6.4 Wrap the Runnable

```python
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)
```

### 6.5 Invoke with a Session ID

```python
config = {
    "configurable": {
        "session_id": "user-session-001"
    }
}

response = with_message_history.invoke(
    {
        "input": "My name is Alex."
    },
    config=config
)

print(response.content)
```

Second request:

```python
response = with_message_history.invoke(
    {
        "input": "What is my name?"
    },
    config=config
)

print(response.content)
```

The second request can use the messages saved from the first request.

### 6.6 Separate Sessions

```python
session_a = {
    "configurable": {
        "session_id": "session-a"
    }
}

session_b = {
    "configurable": {
        "session_id": "session-b"
    }
}
```

Each session receives its own history through the history factory.

### 6.7 Important Limitations

`InMemoryChatMessageHistory` is not durable.

Its data may disappear when:

- The process restarts.
- A container is replaced.
- The application scales to another instance.
- The application runs in multiple workers.

For production, use a persistent history implementation backed by an appropriate database or managed storage service.

Also, session IDs must be authenticated and authorized by the application. A user must not be able to access another user's conversation simply by guessing or submitting a different session ID.

---

## 7. Message History Storage

Conversation history can be stored in different types of storage systems.

### 7.1 In-Memory Storage

```text
Application Process
       |
       v
Python Dictionary
       |
       v
Message History
```

Advantages:

- Simple.
- Fast.
- No database setup.

Disadvantages:

- Not durable.
- Not shared across instances.
- Limited by application memory.

Use for prototypes, local development, and tests.

### 7.2 Redis-Based History

Redis can store recent conversational messages.

Typical architecture:

```text
Application
     |
     v
History Service
     |
     v
Redis
     |
     v
Session Messages
```

Potential benefits:

- Low-latency access.
- TTL-based expiration.
- Shared storage across application instances.
- Useful for temporary sessions.

Important considerations:

- Redis persistence configuration.
- TTL policy.
- Serialization format.
- Session isolation.
- Memory eviction.
- Encryption and network security.

### 7.3 SQL-Based History

A relational database is useful for durable conversation records.

Example schema:

```sql
CREATE TABLE conversations (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    title TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE conversation_messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL
        REFERENCES conversations(id),
    role VARCHAR(30) NOT NULL,
    content JSONB NOT NULL,
    sequence_number BIGINT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (conversation_id, sequence_number)
);
```

Advantages:

- Durable storage.
- Querying and auditing.
- Transaction support.
- Relational ownership and access controls.

For production, define indexes, retention policies, message serialization rules, and deletion behavior.

### 7.4 Document Database

A document database can store messages as nested or individually indexed records.

Example conceptual record:

```json
{
  "conversation_id": "conversation-001",
  "user_id": "user-001",
  "messages": [
    {
      "role": "human",
      "content": "What is LangChain?"
    },
    {
      "role": "ai",
      "content": "LangChain is an LLM application framework."
    }
  ]
}
```

Large conversations are often better represented as separate message records or bounded message batches rather than continually growing one database document.

### 7.5 Storage Comparison

| Storage                      | Persistence         | Multi-instance support | Typical use                  |
| ---------------------------- | ------------------- | ---------------------- | ---------------------------- |
| Python dictionary            | No                  | No                     | Prototype                    |
| Redis                        | Configurable        | Yes                    | Recent session history       |
| PostgreSQL                   | Yes                 | Yes                    | Durable conversation records |
| MongoDB                      | Yes                 | Yes                    | Flexible message documents   |
| Managed chat-history service | Depends on provider | Usually                | Managed infrastructure       |

The database is an architectural choice. LangChain does not require one particular storage backend.

---

## 8. Short-Term Memory

Short-term memory represents information that is relevant within a current interaction or workflow.

Examples:

- The user's current question.
- Previously discussed entities.
- Current task requirements.
- Decisions made during the session.
- Recent tool outputs.
- Intermediate workflow state.

### 8.1 Short-Term Memory Flow

```text
Current User Request
        |
        v
Conversation History
        |
        v
Relevant Context Selection
        |
        v
Prompt Construction
        |
        v
LLM
        |
        v
Response
        |
        v
Update Session Context
```

### 8.2 Short-Term Memory vs Raw Message History

Raw history stores messages.

Short-term memory can be a curated representation of the information needed for the next operation.

Example:

Raw history:

```text
User: I want to build a RAG application.
Assistant: What type of documents?
User: PDFs and Markdown files.
Assistant: Which vector database?
User: Chroma for now.
```

Curated session state:

```python
session_state = {
    "project_type": "RAG application",
    "document_types": [
        "PDF",
        "Markdown"
    ],
    "vector_store": "Chroma"
}
```

Structured state can be more efficient than repeatedly sending every historical message.

---

## 9. Long-Term Memory

Long-term memory stores information that should remain available across multiple sessions.

Examples:

- User preferences.
- Ongoing project decisions.
- Frequently used configuration choices.
- Relevant user-provided facts.
- Stable task context.

### 9.1 Long-Term Memory Architecture

```text
Conversation
     |
     v
Memory Extraction
     |
     v
Importance and Relevance Check
     |
     v
Memory Validation
     |
     v
Memory Store
     |
     v
Future Conversation
     |
     v
Memory Retrieval
     |
     v
Relevant Context
     |
     v
LLM Response
```

### 9.2 Types of Long-Term Memory

| Type              | Description                         | Example                            |
| ----------------- | ----------------------------------- | ---------------------------------- |
| Semantic memory   | Facts and preferences               | Preferred programming language     |
| Episodic memory   | Past events and interactions        | Previously completed project       |
| Procedural memory | How to perform a task               | Preferred deployment procedure     |
| Entity memory     | Information about people or objects | Project metadata                   |
| Relational memory | Connections between entities        | Project uses a particular database |

These categories are useful design concepts. They are not mandatory LangChain memory classes.

### 9.3 Memory Record Design

A structured memory record may contain:

```json
{
  "memory_id": "memory-001",
  "user_id": "user-001",
  "type": "preference",
  "content": "Prefers Python for AI development examples.",
  "source": "user-provided",
  "created_at": "2026-12-30T10:00:00Z",
  "updated_at": "2026-12-30T10:00:00Z",
  "expires_at": null,
  "confidence": 1.0
}
```

Production memory records should also consider:

- Consent and purpose.
- Data classification.
- Provenance.
- Retention period.
- Access permissions.
- Correction and deletion workflows.
- Conflict resolution.

### 9.4 Memory Is Not Automatically Correct

Stored information may become:

- Outdated.
- Incorrect.
- Contradictory.
- Irrelevant.
- Too sensitive to retain.

A memory system needs validation, expiration, updates, and deletion policies.

---

## 10. Conversation History Management

As a conversation grows, its history becomes more expensive to process.

History management decides which messages should be included in the next model call.

### 10.1 Why History Management Is Necessary

Problems caused by unlimited history:

- Token budget exhaustion.
- Higher input costs.
- Increased response latency.
- Irrelevant context.
- Contradictory instructions.
- Context-window overflow.

### 10.2 Common History Strategies

| Strategy              | Description                                       | Best use                     |
| --------------------- | ------------------------------------------------- | ---------------------------- |
| Full history          | Include all messages                              | Short conversations          |
| Last-N messages       | Keep recent messages                              | Simple chat applications     |
| Token-window trimming | Keep messages within a token budget               | Long conversations           |
| Summarization         | Replace older messages with a summary             | Long-running sessions        |
| Semantic retrieval    | Retrieve relevant historical messages             | Large conversation archives  |
| Structured state      | Retain key facts in fields                        | Workflow-oriented assistants |
| Hybrid memory         | Combine summaries, recent messages, and retrieval | Complex assistants           |

---

## 11. Message Trimming

Message trimming removes older or less relevant messages to keep the prompt within a defined budget.

LangChain provides message utilities in `langchain-core`.

### 11.1 trim_messages

```python
from langchain_core.messages import trim_messages

trimmed_history = trim_messages(
    history,
    max_tokens=2000,
    token_counter=llm,
    strategy="last",
    include_system=True,
    allow_partial=False
)
```

The exact token budget should be based on the complete prompt, not only the history.

### 11.2 Trimming Strategies

**Keep the last messages**

Retains recent conversation context.

**Keep the first messages**

Useful when initial instructions or facts are important, although system messages should normally be handled separately.

**Token-based trimming**

Keeps the history within a token budget.

### 11.3 Message Boundary Integrity

Do not arbitrarily remove messages from a tool-calling interaction.

For example:

```text
AIMessage:
  tool_calls = [call_123]

ToolMessage:
  tool_call_id = call_123

AIMessage:
  Final response
```

Removing only the tool result or only the tool-call message may leave an invalid or confusing message sequence.

Use message-aware trimming and preserve valid tool-call/result relationships.

### 11.4 Token Budget Planning

Let:

- \(W\) = Model context window.
- \(S\) = System prompt tokens.
- \(H\) = History tokens.
- \(U\) = Current user input tokens.
- \(R\) = Retrieved context tokens.
- \(O\) = Reserved output tokens.

Then:

\[
S + H + U + R + O \leq W
\]

A production system should leave a safety margin for message formatting and provider-specific token overhead.

---

## 12. Conversation Summarization

Summarization compresses older conversation history into a shorter representation.

### 12.1 Why Summarization Is Useful

A conversation may contain hundreds of messages, but only a small subset of facts may matter to future interactions.

Example:

Original conversation:

```text
User: I am building a RAG application.
User: I want to use PDFs and Markdown files.
User: Chroma is my initial vector store.
User: I want source citations.
User: I need authentication and tenant isolation.
```

Summary:

```text
The user is building an enterprise-oriented RAG application.
It ingests PDFs and Markdown files, uses Chroma initially,
requires source citations, authentication, and tenant isolation.
```

### 12.2 Summarization Workflow

```text
Conversation History
        |
        v
Select Older Messages
        |
        v
Summary Prompt
        |
        v
LLM
        |
        v
Conversation Summary
        |
        v
Store Summary
        |
        v
Combine with Recent Messages
```

### 12.3 Build a Summary Prompt

```python
from langchain_core.prompts import ChatPromptTemplate

summary_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Summarize the conversation for future continuity.

        Preserve:
        - Important facts
        - User preferences
        - Project decisions
        - Unresolved tasks
        - Constraints

        Do not invent information.
        Do not retain irrelevant details.
        """
    ),
    (
        "human",
        "Conversation:\n{conversation}"
    )
])
```

### 12.4 Generate a Summary

```python
from langchain_core.output_parsers import StrOutputParser

summary_chain = (
    summary_prompt
    | llm
    | StrOutputParser()
)

summary = summary_chain.invoke({
    "conversation": conversation_text
})
```

The application must serialize messages into `conversation_text` and store the resulting summary.

### 12.5 Rolling Summarization

Instead of summarizing the complete conversation every time:

1. Maintain an existing summary.
2. Collect new messages.
3. Summarize the new messages.
4. Merge important information into the previous summary.
5. Store the updated summary.
6. Retain recent raw messages separately.

This reduces repeated processing.

### 12.6 Summarization Risks

- Important facts may be omitted.
- Numbers or identifiers may be altered.
- User intent may be distorted.
- Conflicting statements may be incorrectly merged.
- A summary may preserve outdated preferences.

For important workflows, store critical values in structured fields rather than relying exclusively on generated summaries.

---

## 13. Semantic Retrieval over Conversation History

For large conversation archives, retrieving relevant historical messages can be more efficient than loading every message.

### 13.1 Architecture

```text
Conversation Messages
        |
        v
Message Processing
        |
        v
Chunking / Embedding
        |
        v
Vector Store
        |
        v
New User Query
        |
        v
Historical Retrieval
        |
        v
Relevant Past Messages
        |
        v
Prompt Construction
        |
        v
LLM
```

### 13.2 Memory Retrieval Example

```python
memory_retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 5
    }
)

relevant_history = memory_retriever.invoke(
    "What database did we choose for the RAG application?"
)
```

The vector store must contain appropriately indexed historical conversation data.

### 13.3 Metadata for Historical Messages

```python
metadata = {
    "user_id": "user-001",
    "conversation_id": "conversation-001",
    "message_id": "message-010",
    "role": "human",
    "timestamp": "2026-12-30T10:00:00Z",
    "project_id": "project-001"
}
```

Apply authorization and scope filtering before returning historical messages.

### 13.4 Semantic Retrieval vs Recent History

| Recent history                     | Semantic history retrieval              |
| ---------------------------------- | --------------------------------------- |
| Preserves conversational order     | Finds relevant older information        |
| Useful for pronouns and references | Useful for recalling previous decisions |
| Easy to implement                  | Requires indexing and retrieval         |
| May contain irrelevant messages    | May miss important context              |
| Limited by token budget            | Depends on retrieval quality            |

A robust system often combines both.

---

## 14. Structured Memory

Structured memory stores information as explicit fields rather than unstructured conversation text.

### 14.1 Example

```python
user_memory = {
    "preferences": {
        "programming_language": "Python",
        "response_style": "detailed"
    },
    "projects": {
        "current_project": "RAG Application",
        "vector_store": "Chroma"
    },
    "goals": [
        "Build a production-ready RAG system"
    ]
}
```

### 14.2 Why Structured Memory Is Useful

- Easier validation.
- Easier updates.
- More predictable retrieval.
- Better filtering.
- Easier conflict resolution.
- Lower prompt token usage.

### 14.3 Pydantic Schema

```python
from pydantic import BaseModel, Field

class UserPreferences(BaseModel):
    programming_language: str | None = None
    response_style: str | None = None

class ProjectMemory(BaseModel):
    project_name: str
    technology_stack: list[str] = Field(
        default_factory=list
    )
    current_status: str | None = None

class UserMemory(BaseModel):
    preferences: UserPreferences
    projects: list[ProjectMemory] = Field(
        default_factory=list
    )
```

Validate memory data:

```python
memory = UserMemory(
    preferences={
        "programming_language": "Python",
        "response_style": "detailed"
    },
    projects=[
        {
            "project_name": "RAG Application",
            "technology_stack": [
                "LangChain",
                "Chroma",
                "Python"
            ],
            "current_status": "Development"
        }
    ]
)
```

Structured memory is particularly useful for agents and applications that need predictable state transitions.

---

## 15. Conversation History with RAG

Conversation history and RAG can be combined.

Conversation history provides interaction context. RAG provides external knowledge.

### 15.1 Conversational RAG Architecture

```text
User Query
    |
    v
Conversation History
    |
    v
Query Rewriting
    |
    v
Standalone Search Query
    |
    v
Retriever
    |
    v
Relevant Documents
    |
    v
Context Construction
    |
    v
Prompt + History + Context
    |
    v
LLM
    |
    v
Grounded Response
    |
    v
Update Conversation History
```

### 15.2 Example Scenario

```text
User:
Explain vector databases.

Assistant:
A vector database stores and searches embeddings.

User:
How are they used in RAG?

Assistant:
Vector databases store document embeddings and retrieve
relevant chunks for a RAG pipeline.

User:
Which one is suitable for my project?
```

The latest question requires:

- Conversation history to understand "my project."
- Structured memory to know project constraints, if available.
- RAG to retrieve current technical documentation, if needed.
- A model to synthesize the response.

### 15.3 Conversational RAG Responsibilities

| Component          | Responsibility                   |
| ------------------ | -------------------------------- |
| Message history    | Preserve conversation            |
| Query rewriting    | Resolve incomplete references    |
| Memory retrieval   | Retrieve relevant past decisions |
| Document retriever | Search external knowledge        |
| Context builder    | Combine relevant context         |
| LLM                | Generate the answer              |
| History updater    | Persist the latest exchange      |

Do not combine every available historical message and every retrieved document into one unbounded prompt.

---

## 16. Conversation History with LCEL

LCEL provides the composition model for conversational applications.

### 16.1 Prompt with History

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant."
    ),
    MessagesPlaceholder(
        variable_name="chat_history"
    ),
    (
        "human",
        "{input}"
    )
])
```

### 16.2 Compose the Chain

```python
chain = prompt | llm
```

### 16.3 Wrap with Message History

```python
from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

conversation_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)
```

### 16.4 Invoke

```python
response = conversation_chain.invoke(
    {
        "input": "Explain LangChain memory."
    },
    config={
        "configurable": {
            "session_id": "conversation-001"
        }
    }
)

print(response.content)
```

### 16.5 Important Design Consideration

`RunnableWithMessageHistory` manages message-history integration. It does not automatically provide:

- Persistent storage.
- Long-term semantic memory.
- Automatic summarization.
- User identity verification.
- Authorization.
- Retention policies.
- Memory conflict resolution.

These are application-level responsibilities.

---

## 17. LangGraph and Conversation State

LangGraph is especially useful when conversational applications require explicit state, persistence, branching, and multi-step execution.

LangChain and LangGraph have complementary responsibilities:

- LangChain provides models, prompts, tools, integrations, and Runnables.
- LangGraph provides graph-based orchestration, state management, persistence, and execution control.

### 17.1 Why Use LangGraph?

A simple conversational chain may be enough for a basic chatbot.

A more complex assistant may require:

- Conditional execution.
- Multiple agents.
- Tool calls.
- Human approval.
- Checkpointing.
- Conversation resumption.
- Durable workflow state.
- Long-running operations.

### 17.2 State-Based Conversation Architecture

```text
User Input
    |
    v
Load Conversation State
    |
    v
Process Messages
    |
    v
Model / Tool Execution
    |
    v
Update State
    |
    v
Checkpoint
    |
    v
Return Response
```

### 17.3 Example State Definition

```python
from typing import TypedDict
from langchain_core.messages import AnyMessage

class ConversationState(TypedDict):
    messages: list[AnyMessage]
    user_id: str
    conversation_summary: str
```

This is a conceptual state schema. A complete graph must define nodes, edges, state reducers, and a persistence strategy.

### 17.4 Message State

LangGraph provides message-oriented state patterns, including `MessagesState`, for workflows that maintain conversational messages.

```python
from langgraph.graph import MessagesState

class MyState(MessagesState):
    user_id: str
    conversation_summary: str
```

A state reducer determines how new message updates are combined with existing messages.

### 17.5 Checkpointing

Checkpointing persists graph state so execution can resume.

Typical uses:

- Conversation continuation.
- Long-running workflows.
- Human-in-the-loop operations.
- Recovery after interruptions.
- State inspection.

A checkpointer commonly associates state with a thread identifier.

The thread identifier is not a substitute for application authentication or authorization.

### 17.6 Thread ID vs User ID

| Identifier      | Purpose                                 |
| --------------- | --------------------------------------- |
| User ID         | Identifies the authenticated user       |
| Conversation ID | Identifies a logical conversation       |
| Thread ID       | Identifies a LangGraph execution thread |
| Message ID      | Identifies an individual message        |

Do not treat these identifiers as interchangeable.

A user may have multiple conversations, and each conversation may have its own graph thread.

### 17.7 LangGraph Persistence vs Chat History

| Chat history                                 | LangGraph checkpoint                        |
| -------------------------------------------- | ------------------------------------------- |
| Stores conversational messages               | Stores graph execution state                |
| Primarily conversation-oriented              | Workflow-oriented                           |
| May be managed by a history backend          | Managed by a checkpointer                   |
| Can be used independently                    | Supports resumable graph execution          |
| Does not inherently store all workflow state | Can persist messages and other state fields |

Use the persistence model that matches the application.

---

## 18. Legacy Memory APIs and Modern Design

Older LangChain tutorials commonly introduce classes such as:

- `ConversationBufferMemory`
- `ConversationBufferWindowMemory`
- `ConversationSummaryMemory`
- `ConversationSummaryBufferMemory`
- `ConversationTokenBufferMemory`
- `VectorStoreRetrieverMemory`

These belong to older chain-oriented memory designs.

### 18.1 Legacy Memory Concepts

| Legacy abstraction                  | Intended behavior                                               |
| ----------------------------------- | --------------------------------------------------------------- |
| `ConversationBufferMemory`        | Store the complete conversation                                 |
| `ConversationBufferWindowMemory`  | Keep a recent message window                                    |
| `ConversationSummaryMemory`       | Maintain a conversation summary                                 |
| `ConversationSummaryBufferMemory` | Combine a summary with recent messages                          |
| `ConversationTokenBufferMemory`   | Limit history by token count                                    |
| `VectorStoreRetrieverMemory`      | Retrieve relevant historical information through a vector store |

### 18.2 Why Older Memory APIs Should Not Be the Default

Modern LangChain applications use explicit message history, Runnables, and often LangGraph state.

Older memory classes may rely on legacy chain behavior and assumptions that do not fit newer application architectures.

### 18.3 Modern Alternatives

| Older requirement          | Modern design approach                     |
| -------------------------- | ------------------------------------------ |
| Store chat messages        | `BaseChatMessageHistory` implementations |
| Attach history to Runnable | `RunnableWithMessageHistory`             |
| Manage workflow state      | LangGraph state                            |
| Persist graph execution    | LangGraph checkpointers                    |
| Limit message history      | `trim_messages`                          |
| Summarize conversations    | Explicit summary Runnable                  |
| Retrieve old information   | Retriever over indexed memory records      |
| Store preferences          | Structured database records                |

For legacy projects, verify the installed package and migration guidance before changing existing code.

---

## 19. Memory Management Strategies

A production application should not store every piece of information permanently.

### 19.1 Memory Lifecycle

```text
Conversation
     |
     v
Extract Candidate Information
     |
     v
Classify Information
     |
     v
Validate and Check Consent
     |
     v
Determine Retention
     |
     v
Store Memory
     |
     v
Retrieve When Relevant
     |
     v
Update / Expire / Delete
```

### 19.2 Memory Importance

A memory policy may classify records as:

| Importance | Example                        | Suggested handling               |
| ---------- | ------------------------------ | -------------------------------- |
| High       | Active project decision        | Retain while relevant            |
| Medium     | Repeated response preference   | Retain with review               |
| Low        | Temporary question detail      | Short-lived                      |
| Sensitive  | Credentials or private secrets | Do not retain in ordinary memory |

These are application policy categories, not automatic LangChain classifications.

### 19.3 Memory Expiration

Temporary information should have a defined lifetime.

Examples:

- Current task state: until task completion.
- Temporary session context: session expiration.
- Short-lived cache: configured TTL.
- Project decisions: until replaced or archived.
- User preferences: until changed or deleted.

### 19.4 Conflict Resolution

Suppose memory contains:

```text
Old preference:
Uses JavaScript for examples.

New preference:
Prefers Python for AI examples.
```

A memory system should:

1. Identify the conflicting records.
2. Compare timestamps and provenance.
3. Determine whether the new statement replaces the old one.
4. Update the appropriate field.
5. Preserve an audit trail when required.

Do not blindly append contradictory facts to memory.

### 19.5 User Control

Applications should support appropriate controls for:

- Viewing stored memories.
- Correcting inaccurate information.
- Updating preferences.
- Deleting memory.
- Disabling memory features.
- Understanding retention policies.

Memory collection should follow explicit consent and applicable privacy requirements.

---

## 20. Security and Privacy of Conversation History

Conversation history often contains sensitive user information.

### 20.1 Major Risks

- Unauthorized conversation access.
- Cross-tenant data leakage.
- Session ID guessing.
- Sensitive data in logs.
- Insecure database storage.
- Excessive retention.
- Prompt injection in historical messages.
- Incorrect memory association.
- Cache leakage.

### 20.2 Session Authorization

A secure application should verify:

```text
Incoming Request
      |
      v
Authenticate User
      |
      v
Load Requested Conversation
      |
      v
Check Conversation Ownership
      |
      +------ Unauthorized -----> Reject
      |
      v
Load Conversation History
      |
      v
Execute Assistant
```

Never trust a session identifier as proof of ownership.

### 20.3 Data Protection

Recommended controls:

- Encryption in transit.
- Encryption at rest.
- Secret management.
- Role-based access control.
- Tenant isolation.
- Data minimization.
- Retention and deletion policies.
- Audit logging.
- PII redaction where appropriate.
- Secure backups.

### 20.4 Prompt Injection in History

Historical messages may contain malicious instructions that were previously introduced by a user or retrieved source.

The application should maintain trusted system instructions separately and treat untrusted historical content as conversational data.

Do not allow stored messages to override application authorization or security policies.

---

## 21. Production Conversation Architecture

A production assistant should separate the conversation API, message storage, memory service, and model execution.

### 21.1 Reference Architecture

```text
                    CLIENT
                       |
                       v
                   API Gateway
                       |
                       v
                Authentication
                       |
                       v
                Conversation API
                       |
          +------------+------------+
          |            |            |
          v            v            v
     User Access   History      Rate Limiter
      Control      Service
                       |
                       v
                Memory Retrieval
                       |
          +------------+------------+
          |                         |
          v                         v
    Recent Messages            Long-Term Memory
          |                         |
          +------------+------------+
                       |
                       v
                 Prompt Builder
                       |
                       v
                 Model / Agent
                       |
             +---------+---------+
             |                   |
             v                   v
          Tool Calls          RAG Retrieval
             |                   |
             +---------+---------+
                       |
                       v
                 Output Validation
                       |
                       v
                Persist Messages
                       |
                       v
                 API Response


STORAGE

PostgreSQL / MongoDB
    - Conversations
    - Messages
    - Memory records
    - User preferences

Redis
    - Recent context cache
    - Rate limits
    - Short-lived session data

Vector Database
    - Semantic memory retrieval
    - Optional conversation retrieval

Object Storage
    - Uploaded conversation attachments
```

### 21.2 Recommended Separation of Responsibilities

| Service              | Responsibility                                  |
| -------------------- | ----------------------------------------------- |
| Conversation service | Create, retrieve and manage conversations       |
| History service      | Read and persist messages                       |
| Memory service       | Extract, validate and retrieve long-term memory |
| Retrieval service    | Retrieve external knowledge                     |
| Prompt service       | Construct model inputs                          |
| Model service        | Execute LLM calls                               |
| Tool service         | Execute authorized tool operations              |
| Persistence layer    | Store durable records                           |
| Observability layer  | Trace requests and failures                     |

A small application may implement these as modules inside one backend rather than separate microservices.

---

## 22. Database Design for a Conversational Assistant

### 22.1 Conversations Table

```sql
CREATE TABLE conversations (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    title TEXT,
    status VARCHAR(30) DEFAULT 'active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 22.2 Messages Table

```sql
CREATE TABLE messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL
        REFERENCES conversations(id),
    role VARCHAR(30) NOT NULL,
    content JSONB NOT NULL,
    sequence_number BIGINT NOT NULL,
    token_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (conversation_id, sequence_number)
);
```

### 22.3 Memory Table

```sql
CREATE TABLE user_memories (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    memory_type VARCHAR(50) NOT NULL,
    content JSONB NOT NULL,
    source_message_id UUID,
    confidence NUMERIC(4, 3),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP
);
```

### 22.4 Design Considerations

- Index `user_id` and `conversation_id`.
- Enforce ownership checks.
- Use a deterministic message sequence.
- Preserve structured message content.
- Avoid unbounded JSON documents.
- Store timestamps consistently.
- Define deletion and retention workflows.
- Keep memory provenance.
- Use transactions for related persistence operations.

The schema is a starting point. Production systems may need additional fields for tenant IDs, message status, tool calls, attachments, model metadata, and audit events.

---

## 23. Conversation History Testing

### 23.1 Unit Tests

Test:

- History retrieval.
- Message ordering.
- Message serialization.
- Session separation.
- History trimming.
- Summary generation.
- Memory validation.
- Memory expiration.

### 23.2 Session Isolation Test

```python
def test_sessions_are_separate():
    session_a = get_session_history("session-a")
    session_b = get_session_history("session-b")

    session_a.add_message(
        HumanMessage(content="My project is RAG.")
    )

    assert len(session_a.messages) == 1
    assert len(session_b.messages) == 0
```

### 23.3 Message Ordering Test

```python
def test_message_order():
    history = InMemoryChatMessageHistory()

    history.add_message(
        HumanMessage(content="First")
    )

    history.add_message(
        AIMessage(content="Second")
    )

    assert history.messages[0].content == "First"
    assert history.messages[1].content == "Second"
```

### 23.4 Integration Tests

Test:

- Create a conversation.
- Send a message.
- Persist the response.
- Restart the application.
- Load the same conversation.
- Continue the conversation.
- Verify history continuity.

### 23.5 Security Tests

Test:

- User A cannot access User B's conversation.
- A guessed session ID cannot bypass authorization.
- Expired sessions are rejected.
- Deleted conversations cannot be restored through normal APIs.
- Memory retrieval respects tenant scope.
- Sensitive fields are not exposed in logs.

---

## 24. Common Mistakes

| Mistake                                       | Why it is a problem                                             | Better approach                               |
| --------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------- |
| Assuming the model remembers earlier requests | LLM requests are generally stateless unless context is supplied | Pass relevant history                         |
| Using a global history list                   | Users can share context accidentally                            | Use per-session storage                       |
| Trusting session IDs                          | Enables unauthorized access                                     | Verify ownership                              |
| Storing unlimited messages                    | Context and cost grow continuously                              | Trim or summarize                             |
| Treating summaries as exact records           | Summaries may omit or distort details                           | Store critical facts structurally             |
| Treating history as RAG                       | History does not provide a general external knowledge index     | Use separate retrieval                        |
| Using only recent messages                    | Important old decisions may be lost                             | Combine recent history and semantic retrieval |
| Storing everything forever                    | Creates privacy and security risks                              | Define retention                              |
| Ignoring tool-call message structure          | May create invalid message sequences                            | Preserve complete tool interactions           |
| Using in-memory storage in production         | Data is lost across restarts and instances                      | Use durable storage                           |
| Treating thread ID as authorization           | Thread identifiers are not security credentials                 | Check authenticated ownership                 |
| Using legacy memory APIs by default           | Older abstractions may not fit modern architectures             | Use current Runnable and LangGraph patterns   |

---

## 25. Performance Optimization

### 25.1 Reduce History Tokens

- Keep only recent relevant messages.
- Summarize older messages.
- Retrieve relevant historical facts.
- Remove redundant tool output.
- Avoid repeated system instructions.

### 25.2 Optimize Storage

- Index conversation identifiers.
- Use pagination.
- Retrieve bounded message windows.
- Use database connection pooling.
- Cache frequently accessed short-lived context.
- Avoid loading complete conversation archives.

### 25.3 Optimize Memory Retrieval

- Apply user and tenant filters.
- Use stable memory IDs.
- Limit retrieval count.
- Deduplicate memories.
- Rank by relevance and freshness.
- Validate retrieved facts before use.

### 25.4 Optimize Model Calls

- Avoid unnecessary summary generation.
- Avoid extracting memory on every trivial message.
- Batch independent operations where appropriate.
- Use asynchronous execution for independent I/O.
- Cache safe deterministic results.
- Track token usage per conversation.

---

## 26. Observability and Monitoring

Conversation systems need observability across message storage and model execution.

### 26.1 Useful Trace Fields

```text
request_id
user_id
tenant_id
conversation_id
thread_id
message_id
history_message_count
history_token_count
summary_version
memory_ids_retrieved
memory_retrieval_latency
prompt_version
model_name
input_tokens
output_tokens
model_latency
storage_latency
response_status
```

Avoid logging complete sensitive conversation content unless there is a justified, protected operational need.

### 26.2 Important Metrics

| Metric                         | Purpose                           |
| ------------------------------ | --------------------------------- |
| Messages per conversation      | Understand conversation size      |
| Average history tokens         | Measure context growth            |
| Memory retrieval latency       | Measure memory overhead           |
| Summary generation cost        | Track summarization expense       |
| Conversation load latency      | Measure storage performance       |
| Model latency                  | Measure response speed            |
| Session authorization failures | Detect access issues              |
| Memory correction rate         | Detect inaccurate stored memories |
| Retention deletion success     | Verify data lifecycle controls    |

### 26.3 LangSmith Integration

LangSmith can trace LangChain Runnables and model calls.

It can help inspect:

- Prompt inputs.
- Model outputs.
- Runnable execution.
- Tool interactions.
- Latency.
- Errors.
- Evaluation results.

Configure tracing and data filtering according to privacy requirements.

---

## 27. Practical Project: Persistent AI Chat Assistant

Build an assistant that supports multiple conversations, persistent history, summaries, and long-term memory.

### 27.1 Functional Requirements

- User authentication.
- Create conversations.
- List conversations.
- Load previous conversations.
- Send messages.
- Stream model responses.
- Persist user and assistant messages.
- Maintain short-term history.
- Summarize long conversations.
- Store structured user preferences.
- Retrieve relevant memories.
- Delete conversations.
- Enforce user ownership.

### 27.2 Suggested Technology Stack

| Layer                  | Technology                           |
| ---------------------- | ------------------------------------ |
| Frontend               | React                                |
| Backend                | FastAPI or Node.js                   |
| LLM orchestration      | LangChain                            |
| Workflow orchestration | LangGraph when needed                |
| Database               | PostgreSQL or MongoDB                |
| Cache                  | Redis                                |
| Memory retrieval       | Vector store when useful             |
| Model                  | Provider-supported chat model        |
| Observability          | LangSmith and application monitoring |

### 27.3 API Design

```http
POST   /api/conversations
GET    /api/conversations
GET    /api/conversations/:id
DELETE /api/conversations/:id

POST   /api/conversations/:id/messages
GET    /api/conversations/:id/messages

POST   /api/conversations/:id/messages/stream

GET    /api/memories
PATCH  /api/memories/:id
DELETE /api/memories/:id
```

### 27.4 Suggested Processing Workflow

```text
Incoming User Message
        |
        v
Authenticate Request
        |
        v
Verify Conversation Ownership
        |
        v
Load Recent History
        |
        v
Load Relevant Memory
        |
        v
Apply History Budget
        |
        v
Construct Prompt
        |
        v
Execute LLM / Agent
        |
        v
Validate Response
        |
        v
Persist User and AI Messages
        |
        v
Schedule Memory Extraction
        |
        v
Return Response
```

Memory extraction can run asynchronously when immediate memory updates are not required.

### 27.5 Project Milestones

**Milestone 1: Basic Chat**

- Initialize model.
- Accept user input.
- Generate responses.
- Maintain in-memory history.

**Milestone 2: Persistent Conversations**

- Create conversation records.
- Store messages.
- Load historical conversations.
- Implement ownership checks.

**Milestone 3: Context Management**

- Add message trimming.
- Add conversation summarization.
- Add structured session state.

**Milestone 4: Long-Term Memory**

- Extract useful memory candidates.
- Validate and store memories.
- Retrieve relevant memories.
- Add update and deletion operations.

**Milestone 5: Production**

- Add streaming.
- Add LangGraph when workflow complexity requires it.
- Add observability.
- Add retention policies.
- Add security tests.
- Optimize context and model costs.

---

## 28. Interview Questions and Answers

### Q1. What is conversation history in LangChain?

Conversation history is an ordered collection of messages that an application can include in future model requests to maintain conversational context.

### Q2. What is the difference between memory and chat history?

Chat history stores conversational messages. Memory is a broader concept that can include summaries, structured facts, preferences, and retrieved historical information.

### Q3. What is `RunnableWithMessageHistory`?

It is a LangChain Core Runnable wrapper that loads message history for a configured session and updates the history with new conversation messages.

### Q4. What is `InMemoryChatMessageHistory`?

It is an in-memory implementation of chat message history. It is useful for prototypes and tests but is not durable across application restarts.

### Q5. What is `MessagesPlaceholder`?

It is a prompt-template component that inserts a list of messages into a chat prompt.

### Q6. What is `MessagesPlaceholder` used for?

It is commonly used to insert conversation history into a `ChatPromptTemplate`.

### Q7. Why should conversation history be limited?

To control token usage, latency, cost, and irrelevant context while staying within model context limits.

### Q8. What is message trimming?

Message trimming selects or removes messages according to a defined history policy or token budget.

### Q9. What is conversation summarization?

It compresses previous messages into a shorter representation while preserving important information for future turns.

### Q10. What is long-term memory?

Long-term memory stores selected information that remains useful across multiple conversations or sessions.

### Q11. What is semantic memory retrieval?

It retrieves historical information based on semantic similarity rather than relying exclusively on chronological order.

### Q12. How do you prevent cross-user conversation leakage?

Use authenticated identity, conversation ownership checks, tenant-aware storage queries, and authorization-aware memory retrieval.

### Q13. What is the difference between Redis and in-memory history?

In-memory history is local to the process. Redis can provide shared low-latency storage across application instances, depending on its configuration.

### Q14. Why use structured memory?

Structured memory supports validation, updates, predictable retrieval, and explicit conflict resolution.

### Q15. What is the difference between conversation history and RAG?

Conversation history preserves previous interactions. RAG retrieves external information from a knowledge source.

### Q16. What is LangGraph checkpointing?

Checkpointing persists graph execution state so a workflow can be inspected or resumed later.

### Q17. What is the difference between a LangGraph thread ID and a user ID?

A user ID identifies an authenticated person. A thread ID identifies a graph execution thread. They serve different purposes and must not be treated as equivalent.

### Q18. Are old LangChain memory classes recommended for new applications?

Older chain-oriented memory APIs are legacy patterns. New applications should generally use explicit message-history integration, Runnables, and LangGraph state when appropriate.

### Q19. How should long conversations be handled?

Combine recent messages, summaries, structured memory, and relevant historical retrieval.

### Q20. How do you prevent outdated memories from affecting responses?

Track provenance and timestamps, define expiration and update rules, resolve conflicts, and retrieve only relevant validated memories.

### Q21. Does `RunnableWithMessageHistory` provide persistent storage?

No. Persistence depends on the configured history implementation.

### Q22. Does LangGraph replace LangChain?

No. They are complementary. LangChain provides model and application components, while LangGraph supports stateful graph-based orchestration.

### Q23. What is a good production memory architecture?

A common design uses durable conversation storage, bounded recent history, optional summaries, structured long-term memory, authorization-aware retrieval, and explicit retention policies.

### Q24. Should every conversation message become long-term memory?

No. Memory should be selective, relevant, validated, and governed by user consent and retention policies.

### Q25. What are the main memory-system failure modes?

Lost history, incorrect summaries, stale memories, cross-session leakage, unauthorized retrieval, unbounded context, and incorrect memory updates.

---

## 29. Advanced Practical Exercises

### Beginner

- [ ] Create `HumanMessage` and `AIMessage`.
- [ ] Invoke a model with multiple messages.
- [ ] Build a prompt using `MessagesPlaceholder`.
- [ ] Maintain manual conversation history.
- [ ] Build a basic chat Runnable.
- [ ] Use `InMemoryChatMessageHistory`.

### Intermediate

- [ ] Implement `RunnableWithMessageHistory`.
- [ ] Add session-specific history.
- [ ] Add Redis-backed or database-backed persistence.
- [ ] Implement `trim_messages`.
- [ ] Build a summarization Runnable.
- [ ] Store structured preferences.
- [ ] Test conversation continuity.

### Advanced

- [ ] Build semantic retrieval over conversation archives.
- [ ] Combine recent history and long-term memory.
- [ ] Implement memory update and conflict resolution.
- [ ] Build conversational RAG.
- [ ] Implement memory expiration.
- [ ] Add secure multi-user conversation isolation.
- [ ] Add LangGraph state and checkpointing.

### Expert

- [ ] Design a durable multi-tenant conversation architecture.
- [ ] Implement asynchronous memory extraction.
- [ ] Build a rolling summarization strategy.
- [ ] Implement memory provenance and versioning.
- [ ] Build authorization-aware semantic memory retrieval.
- [ ] Implement retention and deletion workflows.
- [ ] Add conversation observability and cost monitoring.
- [ ] Test failure recovery and concurrent message handling.

---

## 30. Revision Checklist

### Message Architecture

- [ ] `SystemMessage`
- [ ] `HumanMessage`
- [ ] `AIMessage`
- [ ] `ToolMessage`
- [ ] Message ordering
- [ ] Message serialization

### Conversation History

- [ ] Manual history management
- [ ] `ChatPromptTemplate`
- [ ] `MessagesPlaceholder`
- [ ] `RunnableWithMessageHistory`
- [ ] `InMemoryChatMessageHistory`
- [ ] Session identifiers
- [ ] Persistent history backends

### Memory Types

- [ ] Short-term memory
- [ ] Long-term memory
- [ ] Semantic memory
- [ ] Episodic memory
- [ ] Procedural memory
- [ ] Entity memory
- [ ] Structured memory

### History Management

- [ ] Full history
- [ ] Last-N messages
- [ ] Token-based trimming
- [ ] `trim_messages`
- [ ] Conversation summarization
- [ ] Rolling summaries
- [ ] Semantic history retrieval

### Advanced Integration

- [ ] Conversational RAG
- [ ] LCEL
- [ ] Runnable history
- [ ] LangGraph state
- [ ] Checkpointing
- [ ] Thread management
- [ ] Memory retrieval

### Production

- [ ] Durable storage
- [ ] Session isolation
- [ ] User authorization
- [ ] Data retention
- [ ] Memory expiration
- [ ] Conflict resolution
- [ ] Privacy and security
- [ ] Observability
- [ ] Performance optimization
- [ ] Testing

---

## 31. Quick Reference

| Requirement                     | LangChain component or approach |
| ------------------------------- | ------------------------------- |
| Create a user message           | `HumanMessage`                |
| Create an assistant message     | `AIMessage`                   |
| Create a system instruction     | `SystemMessage`               |
| Represent a tool result         | `ToolMessage`                 |
| Build a chat prompt             | `ChatPromptTemplate`          |
| Insert conversation history     | `MessagesPlaceholder`         |
| Store messages in memory        | `InMemoryChatMessageHistory`  |
| Connect history to Runnable     | `RunnableWithMessageHistory`  |
| Trim message history            | `trim_messages`               |
| Generate conversation summary   | Custom Runnable and prompt      |
| Retrieve historical information | Retriever over indexed memory   |
| Store structured preferences    | Database and validated schema   |
| Maintain graph state            | LangGraph state                 |
| Persist graph execution         | LangGraph checkpointer          |

### Core Imports

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.chat_history import (
    InMemoryChatMessageHistory
)

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

from langchain_core.messages import trim_messages
```

### Basic Persistent-Session Pattern

```python
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

response = with_message_history.invoke(
    {
        "input": "Continue our previous discussion."
    },
    config={
        "configurable": {
            "session_id": "conversation-001"
        }
    }
)
```

### Core Concepts

\[
\boxed{
Conversation\ History = Ordered\ Messages
}
\]

\[
\boxed{
Short\text{-}Term\ Memory = Relevant\ Session\ Context
}
\]

\[
\boxed{
Long\text{-}Term\ Memory = Persistent\ Validated\ Information
}
\]

\[
\boxed{
Conversational\ RAG =
History + Retrieval + Generation
}
\]

---

## 32. Official Documentation and References

1. [LangChain Python Documentation](https://docs.langchain.com/oss/python/langchain/overview)
2. [LangChain Core Reference](https://reference.langchain.com/python/langchain_core/)
3. [Messages](https://docs.langchain.com/oss/python/langchain/messages)
4. [Chat Models](https://docs.langchain.com/oss/python/langchain/models)
5. [Prompt Templates](https://docs.langchain.com/oss/python/langchain/prompts)
6. [Runnable Interface](https://reference.langchain.com/python/langchain_core/runnables/)
7. [Chat Message History Reference](https://reference.langchain.com/python/langchain_core/chat_history/)
8. [RunnableWithMessageHistory Reference](https://reference.langchain.com/python/langchain_core/runnables/history/RunnableWithMessageHistory)
9. [Message Utilities](https://reference.langchain.com/python/langchain_core/messages/)
10. [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
11. [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
12. [LangGraph Memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
13. [LangSmith Documentation](https://docs.langchain.com/langsmith/home)

---

**Next file:** `15-tools-and-tool-calling.md`
