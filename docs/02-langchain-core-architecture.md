
# 02 — LangChain Core Architecture

> **Repository:** LangChain Python Mastery
> **Version focus:** LangChain v1.x
> **Language:** Python 3.10+
> **Level:** Intermediate → Advanced
> **Prerequisite:** `01-langchain-fundamentals.md`

---

## Table of Contents

1. [Learning Objectives](#1-learning-objectives)
2. [Prerequisites](#2-prerequisites)
3. [Introduction to LangChain Architecture](#3-introduction-to-langchain-architecture)
4. [High-Level Architecture](#4-high-level-architecture)
5. [LangChain Package Architecture](#5-langchain-package-architecture)
6. [The Role of langchain-core](#6-the-role-of-langchain-core)
7. [Core Architectural Abstractions](#7-core-architectural-abstractions)
8. [Model Architecture](#8-model-architecture)
9. [Message Architecture](#9-message-architecture)
10. [Prompt Architecture](#10-prompt-architecture)
11. [Runnable Architecture](#11-runnable-architecture)
12. [Output Parser Architecture](#12-output-parser-architecture)
13. [Document Architecture](#13-document-architecture)
14. [Tool Architecture](#14-tool-architecture)
15. [Agent Architecture in LangChain v1](#15-agent-architecture-in-langchain-v1)
16. [Middleware Architecture](#16-middleware-architecture)
17. [Runtime, State, and Context Architecture](#17-runtime-state-and-context-architecture)
18. [Streaming Architecture](#18-streaming-architecture)
19. [Persistence and Checkpointing Architecture](#19-persistence-and-checkpointing-architecture)
20. [Provider Integration Architecture](#20-provider-integration-architecture)
21. [Execution Lifecycle](#21-execution-lifecycle)
22. [Synchronous and Asynchronous Architecture](#22-synchronous-and-asynchronous-architecture)
23. [Composition and Dependency Boundaries](#23-composition-and-dependency-boundaries)
24. [Extensibility and Custom Components](#24-extensibility-and-custom-components)
25. [Architecture of a Production Application](#25-architecture-of-a-production-application)
26. [Common Architectural Mistakes](#26-common-architectural-mistakes)
27. [Best Practices](#27-best-practices)
28. [Interview Questions and Answers](#28-interview-questions-and-answers)
29. [Practical Exercises](#29-practical-exercises)
30. [Knowledge Check](#30-knowledge-check)
31. [Summary and Revision Notes](#31-summary-and-revision-notes)
32. [Next Learning Steps](#32-next-learning-steps)
33. [Official References](#33-official-references)

---

# 1. Learning Objectives

After completing this chapter, you should be able to:

- Explain the high-level architecture of LangChain v1.x.
- Understand the separation between `langchain`, `langchain-core`, and provider integration packages.
- Explain why LangChain uses standardized abstractions.
- Understand the responsibilities of models, messages, prompts, Runnables, documents, and tools.
- Understand the architecture of modern LangChain agents.
- Explain the relationship between LangChain agents and LangGraph.
- Understand middleware, runtime, state, and context.
- Explain streaming and persistence at an architectural level.
- Understand how provider integrations connect to common interfaces.
- Design reusable and testable LangChain components.
- Identify the responsibilities of the framework versus the application.
- Design a high-level architecture for a production LangChain application.

---

# 2. Prerequisites

You should already understand:

- Python functions and classes.
- Python modules and packages.
- Type hints.
- Exceptions.
- Basic API communication.
- LLM and chat model concepts.
- Prompts and messages.
- Basic Runnable composition.
- Tools and agents.

Previous chapter:

`01-langchain-fundamentals.md`

---

# 3. Introduction to LangChain Architecture

## 3.1 What is LangChain architecture?

LangChain architecture describes how the framework organizes its abstractions, integrations, execution interfaces, and application-level components.

It defines how components communicate without requiring every application to depend directly on a specific model provider.

A typical application may combine:

- A model.
- Prompt templates.
- Messages.
- Tools.
- Structured output.
- Retrieval components.
- Agent execution.
- State management.
- Middleware.
- Persistence.
- Observability.

The architecture separates reusable framework functionality from provider-specific implementation details.

## 3.2 Why architecture matters

Consider an application that uses a model, a vector database, and three external APIs.

Without clear boundaries, application code may become tightly coupled to:

- One provider's request format.
- One database client.
- One tool implementation.
- One message representation.
- One execution strategy.

This makes changing providers, testing components, and maintaining the system more difficult.

LangChain introduces common abstractions to reduce this coupling.

## 3.3 Architectural objectives

| Objective        | Explanation                                |
| ---------------- | ------------------------------------------ |
| Abstraction      | Hide unnecessary provider-specific details |
| Modularity       | Separate responsibilities into components  |
| Reusability      | Reuse components across applications       |
| Composability    | Combine components into pipelines          |
| Extensibility    | Allow custom implementations               |
| Interoperability | Connect different integrations             |
| Observability    | Make execution easier to inspect           |
| Maintainability  | Keep application logic manageable          |

## 3.4 Important architectural principle

**LangChain standardizes interfaces, not every provider's behavior.**

For example, two chat models may both expose `invoke()`, but they may differ in:

- Supported input formats.
- Tool-calling behavior.
- Multimodal capabilities.
- Structured output support.
- Usage metadata.
- Rate limits.
- Provider-specific parameters.

A shared interface does not imply identical model capabilities.

---

# 4. High-Level Architecture

## 4.1 Main architectural layers

A useful conceptual model divides a LangChain application into five layers.

```text
+--------------------------------------------------+
|                APPLICATION LAYER                 |
|                                                  |
| APIs | Business Logic | Authentication | UI      |
+--------------------------------------------------+
                       |
                       v
+--------------------------------------------------+
|               ORCHESTRATION LAYER                |
|                                                  |
| Agents | Workflows | Middleware | Runtime         |
+--------------------------------------------------+
                       |
                       v
+--------------------------------------------------+
|                 CORE ABSTRACTIONS                |
|                                                  |
| Models | Messages | Prompts | Runnables | Tools   |
| Documents | Output Interfaces                     |
+--------------------------------------------------+
                       |
                       v
+--------------------------------------------------+
|               INTEGRATION LAYER                   |
|                                                  |
| OpenAI | Anthropic | Google | Vector Stores       |
| Databases | APIs | External Services              |
+--------------------------------------------------+
                       |
                       v
+--------------------------------------------------+
|             INFRASTRUCTURE LAYER                  |
|                                                  |
| Databases | Redis | Queues | Cloud | Storage      |
| Monitoring | Deployment                          |
+--------------------------------------------------+
```

This is a conceptual architecture for understanding application responsibilities. It is not a literal internal class hierarchy.

## 4.2 Application layer

The application layer owns business requirements.

Examples:

- Customer support.
- Document processing.
- Resume analysis.
- AI-powered search.
- Automated reporting.
- Code assistance.

Responsibilities:

- Receive user requests.
- Authenticate users.
- Validate input.
- Enforce business rules.
- Call LangChain components.
- Return responses.
- Manage application-level authorization.

LangChain should not replace your backend's business logic.

## 4.3 Orchestration layer

The orchestration layer coordinates execution.

It may include:

- LangChain agents.
- Middleware.
- Runtime configuration.
- State transitions.
- Tool execution.
- Workflow orchestration.

For simple applications, orchestration may be only a model invocation. Complex applications may use an agent or a LangGraph workflow.

## 4.4 Core abstraction layer

This layer contains standardized interfaces and data structures.

Important examples:

- `BaseChatModel`
- `BaseMessage`
- `BasePromptTemplate`
- `Runnable`
- `Document`
- `BaseTool`
- Output parser abstractions.

These abstractions allow different implementations to participate in a common application architecture.

## 4.5 Integration layer

The integration layer connects common interfaces to external systems.

Examples:

- OpenAI.
- Anthropic.
- Google.
- Vector databases.
- Document loaders.
- Search APIs.
- Databases.
- External tools.

Provider-specific packages implement the required integration behavior.

## 4.6 Infrastructure layer

Infrastructure supports the running application.

Examples:

- PostgreSQL.
- MongoDB.
- Redis.
- Kafka.
- Object storage.
- Cloud services.
- Containers.
- Observability platforms.

These are not automatically supplied by LangChain.

---

# 5. LangChain Package Architecture

Understanding package boundaries is essential for working with LangChain v1.x.

## 5.1 Main packages

| Package                      | Main responsibility                              |
| ---------------------------- | ------------------------------------------------ |
| `langchain`                | High-level application and agent APIs            |
| `langchain-core`           | Foundational interfaces and data structures      |
| `langchain-classic`        | Legacy components and implementations            |
| `langchain-text-splitters` | Text splitting and document transformation       |
| `langgraph`                | Stateful graph-based orchestration               |
| `langsmith`                | Tracing, evaluation, and observability           |
| Provider packages            | Model-provider integrations                      |
| Integration packages         | External service and infrastructure integrations |

## 5.2 Package dependency concept

A simplified conceptual relationship:

```text
                 APPLICATION
                      |
                      v
                  langchain
                      |
                      v
                langchain-core
                      |
          +-----------+------------+
          |           |            |
          v           v            v
     Provider     Tool/Data    Integration
    Packages      Components    Packages
          |           |            |
          v           v            v
      Model APIs   Data Stores   External APIs
```

This diagram explains the architectural role of shared abstractions. It is not a guarantee that every package has a direct dependency on every other package.

## 5.3 `langchain`

The `langchain` package provides high-level APIs for application development.

Important areas include:

- Agent construction.
- Agent execution.
- Middleware.
- Runtime integration.
- High-level abstractions and utilities.

Example:

```python
from langchain.agents import create_agent
```

Modern high-level agent applications should begin with the current `create_agent` API.

## 5.4 `langchain-core`

`langchain-core` contains foundational abstractions used throughout the ecosystem.

Important areas include:

- Messages.
- Prompts.
- Runnables.
- Documents.
- Tools.
- Output parsers.
- Callbacks and configuration abstractions.

Example:

```python
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
```

## 5.5 `langchain-classic`

This package contains legacy components and implementations retained for compatibility.

It is useful when maintaining older applications or migrating existing code.

Do not treat it as the default foundation for new v1.x applications.

## 5.6 Provider packages

Provider integrations are commonly distributed separately.

Examples:

```bash
pip install -U langchain-openai
pip install -U langchain-anthropic
pip install -U langchain-google-genai
```

Imports:

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
```

Install only the providers your application requires.

## 5.7 Why package separation matters

Package separation provides:

1. Independent integration development.
2. Reduced unnecessary dependencies.
3. Clearer ownership of provider-specific behavior.
4. Easier version management.
5. More modular application dependencies.

---

# 6. The Role of langchain-core

## 6.1 What is `langchain-core`?

`langchain-core` is the foundational package that defines many of the reusable interfaces and data structures used across LangChain.

It helps prevent application components from depending directly on one specific provider implementation.

For example, application code can work with a common chat model interface rather than directly implementing a different request flow for every provider.

## 6.2 Core responsibilities

```text
                 langchain-core
                       |
        +--------------+--------------+
        |              |              |
        v              v              v
     Messages        Prompts        Runnables
        |              |              |
        v              v              v
     Documents     Output Parsers    Callbacks
        |              |              |
        +--------------+--------------+
                       |
                       v
                     Tools
```

This is a simplified conceptual grouping of core functionality.

## 6.3 Core abstraction versus implementation

Consider a chat model.

The common abstraction defines how the application interacts with the model.

A provider integration implements the actual communication with a particular provider.

```text
Application
    |
    v
BaseChatModel Interface
    |
    +--------------------+
    |                    |
    v                    v
ChatOpenAI          ChatAnthropic
    |                    |
    v                    v
OpenAI API          Anthropic API
```

The application can use a shared interface while provider-specific implementations handle the external API details.

## 6.4 Why not implement everything in `langchain-core`?

If every provider implementation lived inside the core package:

- The dependency tree would become large.
- Provider updates could affect core releases.
- Optional integrations would become harder to manage.
- The package would become more difficult to maintain.

The separation supports a modular ecosystem.

---

# 7. Core Architectural Abstractions

This section explains the most important abstractions.

## 7.1 Abstraction map

| Abstraction            | Purpose                                         |
| ---------------------- | ----------------------------------------------- |
| `BaseChatModel`      | Common interface for chat models                |
| `BaseMessage`        | Base representation of a message                |
| `HumanMessage`       | User message                                    |
| `AIMessage`          | Assistant message                               |
| `ToolMessage`        | Tool result message                             |
| `BasePromptTemplate` | Prompt template abstraction                     |
| `Runnable`           | Common execution interface                      |
| `Document`           | Text and metadata representation                |
| `BaseTool`           | Tool abstraction                                |
| Output parsers         | Convert model messages into application outputs |
| Callbacks              | Observe and respond to execution events         |

## 7.2 Why common interfaces are important

Imagine building a document-question-answering system.

It may use:

- An embedding model.
- A vector store.
- A retriever.
- A prompt template.
- A chat model.
- An output parser.

If these components have compatible interfaces, they can be composed into a larger pipeline.

```text
Question
   |
   v
Retriever
   |
   v
Documents
   |
   v
Prompt
   |
   v
Chat Model
   |
   v
Output Parser
   |
   v
Answer
```

## 7.3 Interface versus concrete class

An interface describes expected behavior.

A concrete class implements that behavior.

Example:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)
```

`ChatOpenAI` is a concrete provider integration.

It implements a chat model interface that allows it to participate in common LangChain operations.

## 7.4 Composition over tight coupling

Prefer application code that depends on a component's public interface rather than its internal implementation.

This improves:

- Testability.
- Provider replacement.
- Reusability.
- Maintainability.
- Dependency management.

---

# 8. Model Architecture

## 8.1 Model abstraction

A chat model is responsible for converting structured input into model-generated output.

The general flow:

```text
Input Messages
      |
      v
Chat Model Interface
      |
      v
Provider Integration
      |
      v
Provider API
      |
      v
Model Inference
      |
      v
Provider Response
      |
      v
AIMessage
```

## 8.2 BaseChatModel

`BaseChatModel` is an important abstraction for chat model integrations.

It provides a common interface for chat-model behavior.

Application developers generally instantiate a provider integration rather than creating a custom subclass.

Example:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

response = model.invoke(
    "Explain database indexing."
)

print(response.content)
```

## 8.3 Model input

Chat models generally accept messages or supported message-like input formats.

Example:

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

messages = [
    SystemMessage(
        content="You are a backend engineering expert."
    ),
    HumanMessage(
        content="Explain database transactions."
    ),
]

response = model.invoke(messages)
```

## 8.4 Model output

The output is typically an `AIMessage`.

```python
print(response.content)
print(response.response_metadata)
print(response.usage_metadata)
```

The available metadata depends on the provider integration and model.

## 8.5 Model capabilities

A model integration may support:

- Text generation.
- Streaming.
- Tool calling.
- Structured output.
- Multimodal input.
- Token usage reporting.
- Provider-specific configuration.

Not every model supports every capability.

## 8.6 Model abstraction design

A model abstraction separates application logic from provider communication.

This allows an application to use a compatible model implementation without rewriting its entire execution pipeline.

---

# 9. Message Architecture

## 9.1 What is a message?

A message is a structured object representing one part of a conversation.

Messages are central to chat model interaction.

## 9.2 Message hierarchy

The core message abstractions include:

```text
BaseMessage
    |
    +---- HumanMessage
    |
    +---- AIMessage
    |
    +---- SystemMessage
    |
    +---- ToolMessage
    |
    +---- ChatMessage
```

The exact class hierarchy and specialized message types should be checked against the installed `langchain-core` version.

## 9.3 Message responsibilities

| Message           | Responsibility             |
| ----------------- | -------------------------- |
| `SystemMessage` | High-level instructions    |
| `HumanMessage`  | User input                 |
| `AIMessage`     | Assistant output           |
| `ToolMessage`   | Tool execution result      |
| `ChatMessage`   | Message with a custom role |

## 9.4 Example

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)

messages = [
    SystemMessage(
        content="You are a Python tutor."
    ),
    HumanMessage(
        content="Explain Python decorators."
    ),
    AIMessage(
        content="Decorators modify or wrap callable behavior."
    ),
]
```

## 9.5 Tool-call messages

An assistant message can contain tool calls.

Conceptually:

```text
AIMessage
    |
    +---- content
    |
    +---- tool_calls
             |
             +---- tool name
             |
             +---- tool arguments
             |
             +---- tool call ID
```

A tool result is represented separately using a `ToolMessage`.

```text
AIMessage with Tool Call
          |
          v
      Tool Execution
          |
          v
       ToolMessage
          |
          v
       Chat Model
```

## 9.6 Message content

Message content is not always a simple string.

Depending on the integration and model, it can contain structured or multimodal content blocks.

Examples:

- Text.
- Image references or image data.
- Audio-related content.
- Other supported multimodal blocks.

Do not assume that `message.content` is always a plain string in every multimodal application.

Detailed coverage:

`06-messages-and-conversation-structure.md`

---

# 10. Prompt Architecture

## 10.1 Prompt template

A prompt template is a reusable structure for constructing model input.

Example:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert in {domain}."
    ),
    (
        "human",
        "Explain {topic}."
    ),
])
```

## 10.2 Prompt invocation

```python
messages = prompt.invoke({
    "domain": "backend engineering",
    "topic": "Redis caching",
})

print(messages)
```

The output is a structured prompt value containing messages.

## 10.3 Prompt architecture

```text
Application Variables
        |
        v
ChatPromptTemplate
        |
        v
Variable Substitution
        |
        v
Message Construction
        |
        v
Prompt Value
        |
        v
Chat Model
```

## 10.4 Prompt validation

A prompt template can define expected input variables.

If required variables are missing, prompt construction can fail.

Example:

```python
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} for a {level} learner."
)

messages = prompt.invoke({
    "topic": "Python generators",
    "level": "beginner",
})
```

The application should validate user-provided values before prompt construction.

## 10.5 Why prompt templates are useful

- Reusability.
- Separation of instructions from application code.
- Consistent prompt structure.
- Easier testing.
- Easier prompt versioning.
- Dynamic input substitution.

---

# 11. Runnable Architecture

## 11.1 What is a Runnable?

A Runnable is one of the most important abstractions in `langchain-core`.

It provides a common interface for executing components and composing them into larger workflows.

Common Runnable methods include:

| Method        | Purpose                                |
| ------------- | -------------------------------------- |
| `invoke()`  | Execute one input                      |
| `batch()`   | Execute multiple inputs                |
| `stream()`  | Stream output chunks                   |
| `ainvoke()` | Asynchronously execute one input       |
| `abatch()`  | Asynchronously execute multiple inputs |
| `astream()` | Asynchronously stream output           |

Some specialized streaming and event methods are also available, depending on the component.

## 11.2 Runnable architecture

```text
                 Runnable
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
     invoke()    batch()     stream()
        |
        +-------------------------+
                    |
                    v
              Component
                    |
                    v
                Result
```

## 11.3 Runnable components

Examples of components that can implement the Runnable interface include:

- Chat models.
- Prompt templates.
- Output parsers.
- Runnable lambdas.
- Runnable sequences.
- Runnable branches.

## 11.4 Runnable composition

Example:

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in three technical points."
)

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({
    "topic": "Database indexing"
})

print(result)
```

## 11.5 Internal execution flow

```text
Input Dictionary
       |
       v
ChatPromptTemplate
       |
       v
ChatPromptValue
       |
       v
Chat Model
       |
       v
AIMessage
       |
       v
StrOutputParser
       |
       v
String
```

## 11.6 RunnableSequence

A sequence executes compatible components in order.

Conceptually:

```text
Runnable A
     |
     v
Runnable B
     |
     v
Runnable C
     |
     v
Final Output
```

The pipe operator is a convenient composition syntax for compatible Runnables.

## 11.7 RunnableParallel

Parallel composition executes multiple Runnable branches using the same input and collects their results.

Example:

```python
from langchain_core.runnables import RunnableParallel

parallel = RunnableParallel(
    first=lambda data: data["text"].upper(),
    second=lambda data: len(data["text"]),
)

result = parallel.invoke({
    "text": "langchain"
})

print(result)
```

Expected result:

```python
{
    "first": "LANGCHAIN",
    "second": 9
}
```

## 11.8 RunnableLambda

`RunnableLambda` adapts a Python callable into a Runnable.

```python
from langchain_core.runnables import RunnableLambda

def normalize_text(data: dict) -> dict:
    return {
        "text": data["text"].strip().lower()
    }

normalize = RunnableLambda(normalize_text)

result = normalize.invoke({
    "text": "  LANGCHAIN  "
})

print(result)
```

## 11.9 RunnablePassthrough

`RunnablePassthrough` passes input through a Runnable pipeline and can be useful when preserving original data.

```python
from langchain_core.runnables import RunnablePassthrough

passthrough = RunnablePassthrough()

result = passthrough.invoke({
    "question": "What is LangChain?"
})

print(result)
```

## 11.10 Why Runnable architecture matters

Runnable provides a common execution model for components.

It enables:

- Composition.
- Streaming.
- Batch execution.
- Asynchronous execution.
- Configuration propagation.
- Callback integration.
- Reusable pipeline construction.

Detailed coverage:

`09-runnable-interface-and-lcel.md`

---

# 12. Output Parser Architecture

## 12.1 Why output parsers exist

Model outputs are often generated as messages.

Applications may need:

- Plain strings.
- JSON.
- Typed objects.
- Lists.
- Validated schemas.

Output parsers help convert model output into application-friendly representations.

## 12.2 Architecture

```text
Chat Model
    |
    v
AIMessage
    |
    v
Output Parser
    |
    v
Application Data
```

## 12.3 StringOutputParser

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

result = parser.invoke(response)

print(result)
```

This extracts text from a compatible model message.

## 12.4 Structured output

For structured results, modern chat models often support `with_structured_output()`.

```python
from pydantic import BaseModel, Field


class Product(BaseModel):
    name: str = Field(description="Product name")
    price: float = Field(description="Product price")
    category: str = Field(description="Product category")


structured_model = model.with_structured_output(Product)

result = structured_model.invoke(
    "Extract product details: Wireless mouse, price 799, electronics."
)

print(result)
```

This approach can use provider-native structured output capabilities where supported.

## 12.5 Important distinction

Output parsers and model-native structured output are related but not identical approaches.

Choose the method based on:

- Model support.
- Required schema guarantees.
- Provider integration.
- Error handling needs.
- Application validation requirements.

Detailed coverage:

`08-structured-output-and-output-parsers.md`

---

# 13. Document Architecture

## 13.1 What is a Document?

A LangChain `Document` is a data structure that represents text content along with metadata.

It is commonly used in document processing and retrieval systems.

## 13.2 Document structure

```text
Document
   |
   +---- page_content
   |
   +---- metadata
   |
   +---- id (optional)
```

## 13.3 Example

```python
from langchain_core.documents import Document

document = Document(
    page_content=(
        "LangChain provides abstractions for "
        "building applications powered by LLMs."
    ),
    metadata={
        "source": "langchain-notes.md",
        "section": "fundamentals",
        "version": "v1"
    }
)

print(document.page_content)
print(document.metadata)
```

## 13.4 Why metadata matters

Metadata supports:

- Source attribution.
- Filtering.
- Access control.
- Document categorization.
- Retrieval organization.
- Traceability.

## 13.5 Document lifecycle

```text
Source Files
    |
    v
Document Loader
    |
    v
Document Objects
    |
    v
Text Processing
    |
    v
Text Splitting
    |
    v
Embedding
    |
    v
Vector Store
```

## 13.6 Document versus message

| Document                               | Message                                      |
| -------------------------------------- | -------------------------------------------- |
| Represents a content item              | Represents a conversation unit               |
| Contains text and metadata             | Contains role, content, and related metadata |
| Common in retrieval pipelines          | Common in model conversations                |
| Used to store and retrieve information | Used to communicate with chat models         |

Detailed coverage:

- `21-document-loaders-and-ingestion.md`
- `22-document-transformers-and-text-splitters.md`

---

# 14. Tool Architecture

## 14.1 What is a tool?

A tool is a callable capability exposed to an agent or application.

A tool may perform an operation such as:

- Search.
- Calculation.
- Database lookup.
- External API request.
- Document retrieval.
- Business operation.

## 14.2 Tool architecture

```text
             TOOL DEFINITION
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
       Name    Description   Input Schema
        |           |           |
        +-----------+-----------+
                    |
                    v
              Tool Execution
                    |
                    v
              Tool Result
```

## 14.3 Tool creation

```python
from langchain.tools import tool


@tool
def calculate_total(price: float, quantity: int) -> float:
    """Calculate total cost from price and quantity."""
    return price * quantity
```

## 14.4 Tool properties

A tool generally has:

- Name.
- Description.
- Input schema.
- Callable implementation.
- Execution result.

The schema and description help a model understand the tool's intended use.

## 14.5 Tool execution boundary

A critical architectural distinction:

```text
Model Decision
     |
     v
Tool Call Request
     |
     v
Application / Agent Runtime
     |
     v
Tool Validation
     |
     v
Authorization
     |
     v
Tool Execution
     |
     v
Tool Result
```

A tool call request from a model is not equivalent to a successful or authorized operation.

The application must enforce security and business rules.

Detailed coverage:

`11-tools-and-tool-calling.md`

---

# 15. Agent Architecture in LangChain v1

## 15.1 Modern agent architecture

LangChain v1 provides `create_agent` as its primary high-level agent construction API.

An agent combines:

- A model.
- Tools.
- Instructions.
- Execution behavior.
- Optional middleware.
- State and runtime integration.

LangChain agents are built on LangGraph.

## 15.2 High-level architecture

```text
                  USER REQUEST
                       |
                       v
                  AGENT INPUT
                       |
                       v
                  AGENT RUNTIME
                       |
                       v
                  CHAT MODEL
                       |
              +--------+--------+
              |                 |
              v                 v
         Final Response     Tool Call
                                |
                                v
                         Tool Execution
                                |
                                v
                           Tool Result
                                |
                                v
                           Chat Model
                                |
                                v
                         Final Response
```

The agent runtime manages the execution process.

## 15.3 Creating an agent

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    # Demonstration only.
    return f"Weather information for {city} is unavailable in this demo."


agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[get_weather],
    system_prompt=(
        "You are a helpful weather assistant. "
        "Use the weather tool when relevant."
    ),
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Check the weather in Bhopal."
        }
    ]
})

print(result)
```

The example returns a demonstration tool response, not live weather data.

## 15.4 Agent state

Agent state may contain:

- Conversation messages.
- Intermediate results.
- Custom application data.
- Workflow-specific information.

State is used during agent execution and may be persisted through a configured checkpointer.

## 15.5 Agent runtime

The runtime provides execution-related facilities and context.

It can expose information such as:

- Runtime context.
- State access.
- Store access.
- Execution configuration.
- Stream-writing facilities.

Exact runtime APIs depend on the relevant LangChain version.

## 15.6 Middleware

Middleware provides extension points around agent execution.

It can be used for:

- Logging.
- Validation.
- Retry handling.
- Tool restrictions.
- Human approval.
- Model-call customization.
- Summarization.
- Guardrails.

## 15.7 Why LangGraph is involved

LangGraph provides the lower-level execution engine and stateful orchestration foundation used by LangChain agents.

This supports:

- Repeated model/tool interactions.
- State management.
- Checkpointing.
- Interrupts.
- Durable execution patterns.

Detailed coverage:

- `12-langchain-agents-fundamentals.md`
- `13-agent-state-context-and-runtime.md`
- `14-agent-middleware-and-customization.md`

---

# 16. Middleware Architecture

## 16.1 What is middleware?

Middleware is a mechanism for customizing or extending agent execution without rewriting the entire agent implementation.

It can inspect or modify execution at supported lifecycle points.

## 16.2 Conceptual lifecycle

```text
                 AGENT EXECUTION
                        |
                        v
                 BEFORE MODEL
                        |
                        v
                    MODEL CALL
                        |
                        v
                 AFTER MODEL
                        |
                        v
                 BEFORE TOOL
                        |
                        v
                   TOOL CALL
                        |
                        v
                 AFTER TOOL
                        |
                        v
                 AGENT CONTINUES
```

Not every request passes through every stage.

## 16.3 Middleware use cases

| Use case          | Middleware responsibility           |
| ----------------- | ----------------------------------- |
| Logging           | Record execution events             |
| Guardrails        | Validate or restrict behavior       |
| Retry             | Handle selected failures            |
| Human approval    | Pause sensitive actions             |
| Summarization     | Manage growing conversation context |
| Tool restrictions | Limit available actions             |
| Model routing     | Select models based on policy       |

## 16.4 Architectural benefit

Middleware separates cross-cutting execution concerns from core application logic.

For example, logging should not need to be duplicated inside every individual tool.

Detailed coverage:

`14-agent-middleware-and-customization.md`

---

# 17. Runtime, State, and Context Architecture

## 17.1 Why these concepts are different

State, context, and runtime are related but should not be treated as interchangeable.

| Concept | Meaning                                                          |
| ------- | ---------------------------------------------------------------- |
| State   | Mutable data associated with execution                           |
| Context | Information supplied to guide execution                          |
| Runtime | Execution facilities and dependencies available during execution |

## 17.2 State

State contains information that can change during an agent execution.

Examples:

- Messages.
- Tool results.
- Workflow status.
- Intermediate calculations.

## 17.3 Context

Context can contain application information that guides execution.

Examples:

- Authenticated user ID.
- Tenant ID.
- Permission information.
- Model selection.
- Request-specific configuration.

Sensitive context must be validated and trusted by the application.

## 17.4 Runtime

Runtime provides access to execution facilities.

Depending on the application, it can expose:

- Current state.
- Context.
- Store.
- Execution configuration.
- Stream writer.

## 17.5 Conceptual architecture

```text
                 AGENT EXECUTION
                        |
             +----------+----------+
             |          |          |
             v          v          v
           STATE     CONTEXT     RUNTIME
             |          |          |
             v          v          v
         Mutable     Request    Execution
          Data       Metadata   Facilities
```

## 17.6 Why separation matters

Separating these concepts improves:

- Security.
- Testability.
- Multi-tenant isolation.
- Execution clarity.
- State management.
- Reusability.

For example, the authenticated user's identity should come from a trusted authentication layer rather than from an unverified user message.

Detailed coverage:

`13-agent-state-context-and-runtime.md`

---

# 18. Streaming Architecture

## 18.1 What is streaming?

Streaming allows an application to receive output incrementally.

Without streaming:

```text
Request
   |
   v
Model Processing
   |
   v
Complete Response
   |
   v
Application
```

With streaming:

```text
Request
   |
   v
Model Processing
   |
   +---- Chunk 1
   |
   +---- Chunk 2
   |
   +---- Chunk 3
   |
   v
Application
```

## 18.2 Runnable streaming

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

for chunk in model.stream(
    "Explain event-driven architecture."
):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

## 18.3 Agent streaming

Agents can stream more than final text.

Depending on the selected stream mode, an application may observe:

- State updates.
- Model message chunks.
- Tool activity.
- Execution events.

## 18.4 Streaming architecture

```text
              APPLICATION
                   |
                   v
              AGENT / MODEL
                   |
                   v
             STREAM PRODUCER
                   |
                   v
             EVENT / CHUNK
                   |
                   v
             STREAM CONSUMER
                   |
                   v
              CLIENT OUTPUT
```

## 18.5 Streaming considerations

- Handle partial output.
- Handle stream interruption.
- Handle provider failures.
- Avoid assuming every chunk contains text.
- Preserve event ordering where required.
- Apply authorization to streamed data.
- Define cancellation behavior.

Detailed coverage:

`16-streaming-and-real-time-execution.md`

---

# 19. Persistence and Checkpointing Architecture

## 19.1 What is persistence?

Persistence means storing information beyond the immediate in-memory execution.

In agent applications, persistence is important for:

- Conversation continuity.
- Workflow recovery.
- Long-running tasks.
- Human approval.
- Auditability.

## 19.2 Checkpointing

A checkpoint represents saved execution state.

Conceptually:

```text
Agent Execution
      |
      v
   State Update
      |
      v
  Checkpoint
      |
      v
 Persistence Backend
      |
      v
 Resume Later
```

## 19.3 Thread-based persistence

A thread identifier can associate multiple interactions with the same conversation or workflow.

Conceptual configuration:

```python
config = {
    "configurable": {
        "thread_id": "conversation-123"
    }
}
```

For an agent configured with a checkpointer, the thread identifier helps associate execution with persisted state.

A thread ID is not an authentication mechanism. The application must ensure that users cannot access another user's thread by guessing or supplying its identifier.

## 19.4 Checkpointers

LangGraph provides checkpointing abstractions and implementations.

A development application may use an in-memory checkpointer.

A production application should select a persistence implementation appropriate to its durability, concurrency, and operational requirements.

## 19.5 Persistence versus long-term memory

| Checkpointing                      | Long-term memory                                   |
| ---------------------------------- | -------------------------------------------------- |
| Persists execution state           | Stores reusable information                        |
| Often associated with a thread     | Can be shared across threads within defined scopes |
| Supports continuation and recovery | Supports retrieval of persistent knowledge         |
| Preserves workflow progress        | Preserves selected facts or records                |

Detailed coverage:

- `18-short-term-memory-and-conversation-history.md`
- `19-long-term-memory-and-persistence.md`

---

# 20. Provider Integration Architecture

## 20.1 Why provider integrations exist

Each model provider exposes its own API.

A provider integration adapts that API to LangChain's common interfaces.

## 20.2 Integration flow

```text
Application
    |
    v
LangChain Model Interface
    |
    v
Provider Integration
    |
    v
Provider SDK / HTTP Client
    |
    v
External Model API
    |
    v
Provider Response
    |
    v
LangChain Message
```

## 20.3 Example: OpenAI integration

Install:

```bash
pip install -U langchain-openai
```

Use:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)
```

## 20.4 Example: Anthropic integration

Install:

```bash
pip install -U langchain-anthropic
```

Use:

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(
    model="claude-sonnet-5-6"  # Verify provider model availability before deployment,
    temperature=0
)
```

Model availability and accepted configuration depend on provider account access and current provider documentation.

## 20.5 Example: Provider-independent initialization

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)
```

This is a convenient initialization API for supported providers.

## 20.6 Provider portability limitations

Switching providers may require changes to:

- Model identifiers.
- Authentication.
- Model parameters.
- Tool schemas or behavior.
- Structured output configuration.
- Multimodal input handling.
- Error handling.
- Streaming behavior.

Common abstractions reduce coupling but do not eliminate provider-specific engineering.

---

# 21. Execution Lifecycle

This section combines the previous architectural concepts into one execution flow.

## 21.1 Simple model execution

```text
1. Application Receives Input
             |
             v
2. Input Validation
             |
             v
3. Prompt Construction
             |
             v
4. Model Interface
             |
             v
5. Provider Integration
             |
             v
6. External Model API
             |
             v
7. Model Response
             |
             v
8. Message / Output Processing
             |
             v
9. Application Response
```

## 21.2 Runnable pipeline execution

```text
Input
  |
  v
Runnable A
  |
  v
Runnable B
  |
  v
Runnable C
  |
  v
Output
```

The output of one component becomes the input to the next compatible component.

## 21.3 Agent execution

```text
User Request
     |
     v
Agent Runtime
     |
     v
Middleware Hooks
     |
     v
Model Invocation
     |
     v
Model Decision
     |
 +---+---+
 |       |
 v       v
Final   Tool Call
 |       |
 |       v
 |   Tool Validation
 |       |
 |       v
 |   Authorization
 |       |
 |       v
 |   Tool Execution
 |       |
 |       v
 |   Tool Result
 |       |
 |       v
 |   Model Invocation
 |       |
 +-------+
     |
     v
Final Response
```

## 21.4 Observability during execution

An application can instrument important stages:

- Input received.
- Prompt constructed.
- Model called.
- Tool selected.
- Tool executed.
- Output generated.
- Error raised.
- Final response returned.

Tracing helps identify where latency, failures, and unexpected behavior occur.

---

# 22. Synchronous and Asynchronous Architecture

## 22.1 Synchronous execution

Synchronous execution waits for an operation to complete before continuing.

```python
response = model.invoke(
    "Explain Python decorators."
)
```

The calling code waits for the result.

## 22.2 Asynchronous execution

Asynchronous execution allows the application to await an operation without blocking the event loop in the same way as a synchronous call.

```python
import asyncio
from langchain.chat_models import init_chat_model


async def main():
    model = init_chat_model(
        "openai:gpt-4.1-mini",
        temperature=0
    )

    response = await model.ainvoke(
        "Explain asynchronous programming."
    )

    print(response.content)


asyncio.run(main())
```

## 22.3 Comparison

| Synchronous                                    | Asynchronous                        |
| ---------------------------------------------- | ----------------------------------- |
| Uses `invoke()`                              | Uses `ainvoke()`                  |
| Blocks the calling thread during the operation | Allows cooperative concurrency      |
| Simpler for basic scripts                      | Useful for async applications       |
| Straightforward control flow                   | Requires async-compatible design    |
| Suitable for many small applications           | Useful for concurrent I/O workloads |

## 22.4 Important async principle

Using `async def` does not automatically make all operations non-blocking.

If an async application calls blocking functions, those functions can still block the event loop.

Use compatible async integrations or an appropriate strategy for blocking operations.

---

# 23. Composition and Dependency Boundaries

## 23.1 What is composition?

Composition means combining smaller components into a larger application.

Example:

```text
Prompt
  |
  v
Model
  |
  v
Output Parser
```

Each component has a specific responsibility.

## 23.2 Dependency boundaries

A well-designed application separates:

- Business logic.
- Framework abstractions.
- Provider integrations.
- Infrastructure clients.

Example:

```text
backend/
│
├── api/
│   └── assistant.routes.py
│
├── application/
│   └── assistant.service.py
│
├── ai/
│   ├── model_factory.py
│   ├── prompts.py
│   └── chains.py
│
├── tools/
│   ├── search_tool.py
│   └── database_tool.py
│
├── infrastructure/
│   ├── database.py
│   └── cache.py
│
└── config/
    └── settings.py
```

This is an example application structure, not a required LangChain directory layout.

## 23.3 Dependency injection

Dependency injection allows components to receive their dependencies rather than constructing every dependency internally.

Example:

```python
class AssistantService:
    def __init__(self, model):
        self.model = model

    def answer(self, question: str) -> str:
        response = self.model.invoke(question)
        return response.content
```

Usage:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

assistant = AssistantService(model)

print(
    assistant.answer(
        "Explain dependency injection."
    )
)
```

## 23.4 Benefits

- Easier unit testing.
- Provider replacement.
- Cleaner separation of responsibilities.
- Less hidden configuration.
- Better maintainability.

## 23.5 Testing with a fake dependency

```python
class FakeModel:
    def invoke(self, question: str):
        class FakeResponse:
            content = "This is a test response."

        return FakeResponse()


assistant = AssistantService(FakeModel())

assert assistant.answer("Test") == "This is a test response."
```

The fake model avoids making a real provider request.

---

# 24. Extensibility and Custom Components

## 24.1 Why extensibility matters

Real applications often require functionality that is not available as a ready-made component.

LangChain supports custom components through its abstractions.

Examples:

- Custom tools.
- Custom Runnables.
- Custom retrievers.
- Custom model integrations.
- Custom middleware.

Prefer existing integrations when they meet the requirement. Build custom components when there is a clear need.

## 24.2 Custom Runnable

A simple custom Runnable can be built using `RunnableLambda`.

```python
from langchain_core.runnables import RunnableLambda


def clean_input(data: dict) -> dict:
    text = data["text"].strip()

    return {
        "text": text,
        "length": len(text)
    }


cleaner = RunnableLambda(clean_input)

result = cleaner.invoke({
    "text": "  LangChain Architecture  "
})

print(result)
```

## 24.3 Custom tool

```python
from langchain.tools import tool


@tool
def calculate_discount(
    price: float,
    discount_percent: float
) -> float:
    """Calculate the final price after a percentage discount."""

    if price < 0:
        raise ValueError("Price cannot be negative.")

    if not 0 <= discount_percent <= 100:
        raise ValueError(
            "Discount must be between 0 and 100."
        )

    return price * (1 - discount_percent / 100)
```

## 24.4 Custom retriever

A custom retriever is appropriate when an application's data source or search strategy requires specialized behavior.

For example:

- Internal knowledge service.
- Custom SQL-based search.
- Permission-aware document retrieval.
- Hybrid search system.

Follow the current `BaseRetriever` interface and type requirements when implementing a custom retriever.

## 24.5 Extension design principles

- Follow the public abstraction contract.
- Validate inputs.
- Return predictable outputs.
- Handle errors clearly.
- Document side effects.
- Avoid unnecessary inheritance.
- Test independently.
- Keep external dependencies isolated.

---

# 25. Architecture of a Production Application

This section combines LangChain components with a realistic backend architecture.

## 25.1 Example: Production AI assistant

Requirements:

- User authentication.
- Conversation history.
- Model integration.
- Tool calling.
- Document retrieval.
- Redis caching.
- Persistent database.
- Streaming responses.
- Observability.
- Rate limiting.

## 25.2 High-level architecture

```text
                         CLIENT
                           |
                           v
                      API GATEWAY
                           |
                           v
                 AUTHENTICATION / RBAC
                           |
                           v
                    ASSISTANT API
                           |
                           v
                  APPLICATION SERVICE
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          LANGCHAIN      RETRIEVAL      CACHE
          AGENT          SERVICE        REDIS
             |             |             |
             v             v             |
         MODEL LAYER    VECTOR STORE     |
             |             |             |
             v             +-------------+
       MODEL PROVIDER
             |
             v
         TOOL LAYER
             |
      +------+------+
      |      |      |
      v      v      v
    SQL    SEARCH  EXTERNAL
    DB     SERVICE APIs
      |
      v
  PERSISTENCE

Observability:
  API + Agent + Model + Tools
             |
             v
          LangSmith
```

This is one possible architecture. The appropriate components depend on the application's actual requirements.

## 25.3 Responsibility separation

| Component           | Responsibility                             |
| ------------------- | ------------------------------------------ |
| API gateway         | Routing, rate limiting, request boundaries |
| Authentication      | User identity                              |
| Authorization       | Permissions and access control             |
| Application service | Business logic                             |
| LangChain agent     | Model-driven task execution                |
| Model provider      | Model inference                            |
| Tool layer          | Controlled external operations             |
| Retrieval service   | Search and document retrieval              |
| Redis               | Caching or application-specific fast state |
| Database            | Persistent application data                |
| LangSmith           | Tracing and evaluation                     |

## 25.4 Multi-tenant architecture

For a multi-tenant application, isolate data using trusted tenant context.

Example:

```text
Authenticated Request
        |
        v
Verified User Identity
        |
        v
Verified Tenant Identity
        |
        v
Application Authorization
        |
        v
Permission-Aware Retrieval
        |
        v
Model Context
```

Do not allow the model to choose an arbitrary tenant ID and use it to access private information.

## 25.5 Production concerns

A production implementation should define:

- Authentication.
- Authorization.
- Tenant isolation.
- Input validation.
- Prompt injection defenses.
- Tool permission boundaries.
- Request timeouts.
- Retry limits.
- Rate limiting.
- Cost controls.
- State persistence.
- Data retention.
- Logging and tracing.
- Evaluation and regression testing.
- Deployment and rollback procedures.

Detailed coverage:

- `34-langchain-production-architecture.md`
- `35-enterprise-langchain-architecture.md`
- `36-langchain-performance-and-cost-optimization.md`
- `37-langchain-deployment-and-operations.md`
- `38-scalability-and-resilience-engineering.md`

---

# 26. Common Architectural Mistakes

| Mistake                                             | Problem                                  | Better architecture                     |
| --------------------------------------------------- | ---------------------------------------- | --------------------------------------- |
| Putting all code in one file                        | Tight coupling and poor maintainability  | Separate application responsibilities   |
| Mixing provider logic with business logic           | Provider replacement becomes difficult   | Use an integration boundary             |
| Treating `langchain-core` as the entire framework | Misses high-level APIs and orchestration | Understand package responsibilities     |
| Assuming every provider behaves identically         | Capabilities differ                      | Verify provider-specific support        |
| Using agents for fixed workflows                    | Adds unnecessary nondeterminism          | Use deterministic composition           |
| Storing all data in agent state                     | State becomes unnecessarily large        | Keep state focused and bounded          |
| Treating state as authorization                     | Can expose private data                  | Enforce access control independently    |
| Using a thread ID as a security token               | IDs can be guessed or supplied           | Verify ownership on every request       |
| Putting business rules in prompts only              | Model may ignore or misinterpret them    | Enforce rules in code                   |
| Making tools overly powerful                        | Increases security risk                  | Use least privilege                     |
| Ignoring provider-specific errors                   | Poor recovery behavior                   | Handle errors at integration boundaries |
| Using synchronous calls in async paths              | Can block event loops                    | Use compatible async operations         |
| Ignoring streaming event types                      | Can break client handling                | Handle structured stream events         |
| Failing to test custom components                   | Integration errors remain hidden         | Add unit and integration tests          |
| Overusing framework abstractions                    | Unnecessary complexity                   | Use direct APIs where simpler           |

---

# 27. Best Practices

## 27.1 Package management

- Install only required provider integrations.
- Keep dependencies version-controlled.
- Use a lockfile or pinned requirements for reproducible deployments.
- Verify compatibility before upgrading.
- Avoid mixing legacy examples into new v1.x code without migration checks.

## 27.2 Architecture

- Separate business logic from framework code.
- Keep provider integrations behind clear boundaries.
- Use shared abstractions where they provide value.
- Prefer deterministic execution for fixed processes.
- Use agents for dynamic model-driven decisions.
- Use LangGraph for complex stateful orchestration.

## 27.3 State management

- Keep state small and relevant.
- Use thread identifiers correctly.
- Configure persistence explicitly.
- Enforce thread ownership.
- Separate short-term execution state from long-term memory.

## 27.4 Tool engineering

- Use precise tool descriptions.
- Define narrow input schemas.
- Validate tool arguments.
- Enforce authorization.
- Apply timeouts.
- Make state-changing operations idempotent where appropriate.
- Log sensitive operations safely.

## 27.5 Model engineering

- Verify provider capabilities.
- Control context size.
- Configure timeouts.
- Monitor token usage.
- Validate structured output.
- Use evaluation datasets.
- Track model and prompt changes.

## 27.6 Observability

Record useful execution information:

- Request ID.
- User and tenant identifiers in appropriately protected form.
- Model identifier.
- Prompt version.
- Tool calls.
- Latency.
- Token usage.
- Error categories.
- Evaluation results.

Do not log API keys, secrets, or unnecessary sensitive conversation content.

---

# 28. Interview Questions and Answers

## Q1. Explain LangChain architecture.

LangChain architecture uses reusable abstractions and integrations to connect models, prompts, messages, tools, retrieval, and application workflows. It separates common interfaces from provider-specific implementations.

## Q2. What is `langchain-core`?

`langchain-core` is the foundational package containing core abstractions and data structures, including messages, prompts, Runnables, documents, and tool-related interfaces.

## Q3. What is the difference between `langchain` and `langchain-core`?

`langchain` provides higher-level application APIs, including modern agent functionality. `langchain-core` provides foundational interfaces and structures used by the wider ecosystem.

## Q4. Why are provider integrations separate packages?

Separate packages reduce unnecessary dependencies and allow provider integrations to evolve independently while implementing common interfaces.

## Q5. What is `BaseChatModel`?

It is a foundational abstraction for chat model integrations. Concrete provider classes implement the chat model behavior.

## Q6. What is `BaseMessage`?

It is a base abstraction for structured conversation messages. Specialized messages represent human input, assistant output, system instructions, and tool results.

## Q7. What is a Runnable?

A Runnable is a common execution interface supporting operations such as invocation, batching, streaming, and asynchronous execution.

## Q8. What is Runnable composition?

Runnable composition combines compatible components into a processing pipeline. For example, a prompt, chat model, and output parser can be composed into one Runnable sequence.

## Q9. What is RunnableParallel?

It is a Runnable composition pattern that executes multiple branches using the same input and collects their results.

## Q10. What is RunnableLambda?

It adapts a Python callable into a Runnable so it can participate in Runnable composition.

## Q11. What is the difference between a prompt and a message?

A prompt template is a reusable structure for constructing model input. A message is an individual structured unit of conversation.

## Q12. What is the purpose of a Document?

A Document represents text content with associated metadata. It is commonly used in ingestion and retrieval pipelines.

## Q13. What is the role of a tool abstraction?

It provides a standardized way to expose callable application functionality to models and agents.

## Q14. How do LangChain agents work internally?

A modern LangChain agent uses a model, tools, and an execution runtime. The model can request tool calls, the runtime executes them, and the results are fed back into the model until the agent finishes.

## Q15. Why are LangChain agents built on LangGraph?

LangGraph provides the stateful execution and orchestration foundation needed for agent loops, persistence, and more complex workflows.

## Q16. What is middleware?

Middleware provides extension points around agent execution, allowing developers to implement concerns such as logging, validation, retries, guardrails, and human approval.

## Q17. What is the difference between state and context?

State contains execution data that may change. Context contains information supplied to guide execution, such as trusted user or tenant information.

## Q18. What is runtime?

Runtime provides execution facilities and access to information needed while an agent is running.

## Q19. What is checkpointing?

Checkpointing persists workflow or agent state so execution can be resumed or conversation state can be maintained across interactions.

## Q20. What is the difference between streaming and invocation?

Invocation returns a completed result. Streaming exposes output incrementally as execution progresses.

## Q21. Why does LangChain support asynchronous execution?

Asynchronous execution allows applications to handle concurrent I/O operations more efficiently, especially in web services and applications with multiple external requests.

## Q22. Does LangChain guarantee provider portability?

No. Common abstractions improve portability, but provider capabilities, parameters, errors, and response formats can differ.

## Q23. Why is dependency injection useful in LangChain applications?

It separates component construction from application logic, making model replacement, testing, and configuration easier.

## Q24. How should tools be secured?

Validate inputs, enforce application-side authorization, apply least privilege, protect secrets, and use approval and idempotency controls for sensitive operations.

## Q25. What is the difference between checkpointing and long-term memory?

Checkpointing preserves execution state. Long-term memory stores reusable information that may be accessed across different conversations or threads.

---

# 29. Practical Exercises

## Level 1 — Package Architecture

### Exercise 1: Package analysis

Create a document explaining the purpose of:

- `langchain`
- `langchain-core`
- `langchain-classic`
- `langchain-text-splitters`
- `langgraph`
- `langsmith`
- `langchain-openai`

Include one import example for each relevant package.

### Exercise 2: Inspect installed packages

Install LangChain and inspect its installed package versions.

```bash
pip install -U langchain langchain-core langchain-openai
pip show langchain
pip show langchain-core
pip show langchain-openai
pip freeze
```

Record the exact versions used in your environment.

## Level 2 — Core Abstractions

### Exercise 3: Message construction

Create a message sequence containing:

- System message.
- Human message.
- AI message.

Invoke a chat model with the messages.

### Exercise 4: Prompt architecture

Build a reusable `ChatPromptTemplate` with:

- Role.
- Topic.
- Difficulty.
- Output requirements.

Inspect the generated messages.

### Exercise 5: Runnable composition

Create a pipeline:

```text
Input
  |
  v
Input Normalization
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
Final Output
```

### Exercise 6: Runnable parallelism

Use `RunnableParallel` to:

- Convert text to uppercase.
- Calculate text length.
- Count words.

Return all results together.

## Level 3 — Tools and Agents

### Exercise 7: Custom tools

Create:

- Calculator tool.
- Product search tool.
- Read-only database lookup tool.

Validate all arguments.

### Exercise 8: Agent construction

Create an agent using `create_agent`.

Test:

- Tool selection.
- Tool arguments.
- Tool results.
- Final response.

### Exercise 9: Middleware

Add middleware or an appropriate execution hook for logging agent activity.

Record:

- Execution start.
- Model call.
- Tool call.
- Final result.
- Errors.

## Level 4 — Architecture Engineering

### Exercise 10: Dependency injection

Create an assistant service that receives its model through its constructor.

Write one test using a fake model.

### Exercise 11: Persistence

Configure a development agent with a checkpointer.

Verify that messages persist across interactions using the same thread.

Verify that a different thread does not accidentally reuse the first thread's conversation.

### Exercise 12: Production architecture

Design a backend architecture for a multi-user document assistant.

Include:

- Authentication.
- Authorization.
- LangChain.
- Model provider.
- Document ingestion.
- Embeddings.
- Vector store.
- Database.
- Redis.
- Streaming.
- LangSmith.
- Evaluation.
- Deployment.

Document trust boundaries and tenant isolation.

---

# 30. Knowledge Check

|  # | Question                                              | Expected understanding                            |
| -: | ----------------------------------------------------- | ------------------------------------------------- |
|  1 | What is LangChain architecture?                       | Organization of abstractions and integrations     |
|  2 | What does `langchain-core` provide?                 | Foundational interfaces and structures            |
|  3 | What does `langchain` provide?                      | Higher-level application APIs                     |
|  4 | Why are provider packages separate?                   | Modular integration architecture                  |
|  5 | What is `BaseChatModel`?                            | Chat model abstraction                            |
|  6 | What is `BaseMessage`?                              | Message abstraction                               |
|  7 | What is a Runnable?                                   | Common execution interface                        |
|  8 | What is RunnableSequence?                             | Sequential composition                            |
|  9 | What is RunnableParallel?                             | Parallel composition                              |
| 10 | What is RunnableLambda?                               | Callable-to-Runnable adapter                      |
| 11 | What is a Document?                                   | Text and metadata structure                       |
| 12 | What is a tool?                                       | Callable application capability                   |
| 13 | What is `create_agent`?                             | High-level agent construction API                 |
| 14 | What is middleware?                                   | Agent execution customization                     |
| 15 | What is state?                                        | Mutable execution data                            |
| 16 | What is context?                                      | Information supplied to guide execution           |
| 17 | What is runtime?                                      | Execution facilities                              |
| 18 | What is streaming?                                    | Incremental output delivery                       |
| 19 | What is checkpointing?                                | Persistent execution state                        |
| 20 | Why use dependency injection?                         | Replaceable and testable components               |
| 21 | What is provider portability?                         | Ability to switch compatible integrations         |
| 22 | Does a common interface guarantee identical behavior? | No                                                |
| 23 | What is LangGraph's role?                             | Stateful orchestration foundation                 |
| 24 | What is LangSmith's role?                             | Observability and evaluation                      |
| 25 | Why is tool authorization external to the model?      | Model output is not a trusted permission decision |

---

# 31. Summary and Revision Notes

## 31.1 Architecture overview

```text
                    APPLICATION
                         |
                         v
                    LANGCHAIN
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          AGENTS      PROMPTS      MODELS
             |           |           |
             v           v           v
         LANGGRAPH   LANGCHAIN-CORE  PROVIDERS
             |           |
             v           v
          STATE      MESSAGES
       CHECKPOINTS   RUNNABLES
                     DOCUMENTS
                     TOOLS
                         |
                         v
                  INTEGRATIONS
                         |
                         v
                  EXTERNAL SYSTEMS
```

## 31.2 Important distinctions

| Concepts                            | Difference                                                     |
| ----------------------------------- | -------------------------------------------------------------- |
| `langchain` vs `langchain-core` | High-level APIs vs foundational abstractions                   |
| Interface vs implementation         | Contract vs concrete behavior                                  |
| Prompt vs message                   | Reusable input structure vs conversation unit                  |
| Runnable vs chain                   | Execution interface vs composed pipeline                       |
| Tool vs agent                       | Operation vs model-driven coordinator                          |
| State vs context                    | Mutable execution data vs supplied execution information       |
| Streaming vs invocation             | Incremental output vs completed result                         |
| Checkpointing vs memory             | Persisted execution state vs reusable information              |
| LangChain vs LangGraph              | Application abstractions vs stateful orchestration             |
| LangChain vs LangSmith              | Application framework vs observability and evaluation platform |

## 31.3 Most important architectural concepts

1. LangChain uses shared abstractions to reduce provider coupling.
2. `langchain-core` contains foundational interfaces and data structures.
3. Provider integrations implement model-specific communication.
4. Messages represent structured conversation data.
5. Prompts construct model input.
6. Runnables provide composable execution interfaces.
7. Documents represent text and metadata.
8. Tools expose controlled application capabilities.
9. Modern agents use `create_agent`.
10. LangChain agents are built on LangGraph.
11. Middleware provides agent execution extension points.
12. State, context, and runtime have different responsibilities.
13. Checkpointing supports persisted workflow state.
14. Streaming enables incremental output.
15. Production security must be enforced outside model instructions.

## 31.4 Readiness checklist

- [ ] Explain the high-level architecture.
- [ ] Understand the package boundaries.
- [ ] Explain the purpose of `langchain-core`.
- [ ] Understand the model abstraction.
- [ ] Understand message types.
- [ ] Build prompt templates.
- [ ] Compose Runnable components.
- [ ] Understand output parsers.
- [ ] Understand document architecture.
- [ ] Build custom tools.
- [ ] Explain the modern agent execution lifecycle.
- [ ] Explain middleware.
- [ ] Distinguish state, context, and runtime.
- [ ] Understand streaming.
- [ ] Understand checkpointing.
- [ ] Explain provider integration boundaries.
- [ ] Design a modular application.
- [ ] Explain production trust boundaries.

---

# 32. Next Learning Steps

**Next file:** `03-langchain-packages-and-ecosystem.md`

This chapter will focus specifically on package-level understanding and the LangChain ecosystem.

Topics:

1. LangChain package structure.
2. `langchain` package.
3. `langchain-core` package.
4. `langchain-classic`.
5. Provider integration packages.
6. Text splitter package.
7. LangGraph package.
8. LangSmith package.
9. MCP adapters.
10. Package installation strategies.
11. Dependency compatibility.
12. Version pinning and lockfiles.
13. Import paths.
14. Package troubleshooting.
15. Choosing the correct package for a project.

Recommended sequence:

```text
01. LangChain Fundamentals
          |
          v
02. LangChain Core Architecture
          |
          v
03. LangChain Packages and Ecosystem
          |
          v
04. Models and LLM Integration
          |
          v
05. Messages and Conversation Structure
```

---

# 33. Official References

Use these official resources to verify architecture, APIs, and version-specific behavior.

## 33.1 LangChain documentation

- [LangChain Python Overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [LangChain Runtime](https://docs.langchain.com/oss/python/langchain/runtime)
- [LangChain Short-Term Memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)

## 33.2 LangChain API reference

- [LangChain Python API Reference](https://reference.langchain.com/python/langchain)
- [LangChain Core API Reference](https://reference.langchain.com/python/langchain-core)
- [Create Agent API](https://reference.langchain.com/python/langchain/agents/factory/create_agent)
- [Middleware API](https://reference.langchain.com/python/langchain/middleware)

## 33.3 LangGraph

- [LangGraph Python Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

## 33.4 LangSmith

- [LangSmith Documentation](https://docs.smith.langchain.com/)

## 33.5 Package references

- [langchain](https://pypi.org/project/langchain/)
- [langchain-core](https://pypi.org/project/langchain-core/)
- [langchain-classic](https://pypi.org/project/langchain-classic/)
- [langgraph](https://pypi.org/project/langgraph/)
- [langsmith](https://pypi.org/project/langsmith/)

---

**Chapter status:** Core architecture documented.

**Version policy:** This chapter targets LangChain v1.x. Public interfaces and package boundaries can evolve. Verify exact class names, method signatures, and integration behavior against the documentation for the versions installed in your project.

**Repository path:** `docs/02-langchain-core-architecture.md`


## Model lifecycle reference

> **Model lifecycle (January 2027):** The example uses Anthropic's Claude Sonnet 5.6 API alias (`claude-sonnet-5-6`). Model aliases and retirement schedules change; check [Anthropic's current model overview](https://platform.claude.com/docs/en/models/overview) and [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) before deploying.
