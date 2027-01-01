
# 01 — LangChain Fundamentals

> **Repository:** LangChain Python Mastery
> **Version focus:** LangChain v1.x
> **Language:** Python 3.10+
> **Purpose:** Build a strong understanding of LangChain's fundamentals before moving into its architecture, models, prompts, tools, agents, RAG, and production engineering.

---

## Table of Contents

1. [Learning Objectives](#1-learning-objectives)
2. [Prerequisites](#2-prerequisites)
3. [Introduction to LangChain](#3-introduction-to-langchain)
4. [Why LangChain Exists](#4-why-langchain-exists)
5. [What LangChain Is and Is Not](#5-what-langchain-is-and-is-not)
6. [Core Concepts](#6-core-concepts)
7. [LangChain Ecosystem](#7-langchain-ecosystem)
8. [How a LangChain Application Works](#8-how-a-langchain-application-works)
9. [Understanding the Basic Application Lifecycle](#9-understanding-the-basic-application-lifecycle)
10. [Your First LangChain Application](#10-your-first-langchain-application)
11. [Understanding Models and Providers](#11-understanding-models-and-providers)
12. [Understanding Prompts and Messages](#12-understanding-prompts-and-messages)
13. [Understanding Outputs](#13-understanding-outputs)
14. [Understanding Tools and Agents](#14-understanding-tools-and-agents)
15. [Understanding Chains and Workflows](#15-understanding-chains-and-workflows)
16. [Understanding Memory and State](#16-understanding-memory-and-state)
17. [LangChain vs Direct Model API Calls](#17-langchain-vs-direct-model-api-calls)
18. [LangChain vs LangGraph](#18-langchain-vs-langgraph)
19. [Basic Application Patterns](#19-basic-application-patterns)
20. [Configuration and Environment Management](#20-configuration-and-environment-management)
21. [Error Handling Fundamentals](#21-error-handling-fundamentals)
22. [Testing Fundamentals](#22-testing-fundamentals)
23. [Security Fundamentals](#23-security-fundamentals)
24. [Performance Fundamentals](#24-performance-fundamentals)
25. [Common Beginner Mistakes](#25-common-beginner-mistakes)
26. [Deprecated and Legacy Concepts](#26-deprecated-and-legacy-concepts)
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

- Define LangChain and explain its purpose.
- Understand the problems LangChain solves.
- Distinguish between an LLM, a chat model, an application, and an agent.
- Understand the major components of a LangChain application.
- Explain the relationship between LangChain, LangGraph, and LangSmith.
- Understand model providers and integration packages.
- Understand prompts, messages, outputs, tools, and agents.
- Explain the difference between a deterministic workflow and an agent.
- Understand the fundamentals of application state and conversation history.
- Build a basic LangChain application using Python.
- Understand how to configure credentials and environment variables.
- Identify basic reliability, security, testing, and performance requirements.
- Recognize legacy APIs and avoid using outdated patterns as the default approach.

---

# 2. Prerequisites

## 2.1 Python fundamentals

You should understand:

| Python concept        | Why it matters                               |
| --------------------- | -------------------------------------------- |
| Variables             | Store application data                       |
| Functions             | Define reusable application logic            |
| Classes and objects   | Understand framework abstractions            |
| Modules and packages  | Organize application code                    |
| Imports               | Use LangChain components                     |
| Dictionaries          | Work with structured inputs and outputs      |
| Lists and tuples      | Handle collections of messages and documents |
| Exceptions            | Handle API and application failures          |
| Type hints            | Understand LangChain interfaces              |
| Context managers      | Manage resources                             |
| Environment variables | Configure API credentials                    |
| Async/await           | Build asynchronous applications              |

Example:

```python
def generate_response(question: str) -> str:
    return f"Question received: {question}"


result = generate_response("What is LangChain?")

print(result)
```

## 2.2 API fundamentals

Understand the following concepts:

- HTTP requests and responses.
- REST APIs.
- JSON serialization and deserialization.
- API authentication.
- API keys.
- Request headers.
- Request timeouts.
- HTTP status codes.
- Rate limits.

An LLM provider usually exposes an API that your application calls to generate responses.

## 2.3 Basic LLM knowledge

You should understand:

- Large Language Models (LLMs).
- Tokens.
- Context windows.
- Inference.
- Temperature.
- System instructions.
- User messages.
- Model-generated responses.
- Embeddings at a conceptual level.

You do not need to understand transformer architecture in depth before starting LangChain.

---

# 3. Introduction to LangChain

## 3.1 What is LangChain?

**LangChain is an open-source framework for building applications powered by large language models (LLMs).**

It provides reusable abstractions and integrations that help developers connect models with:

- Prompts.
- Messages.
- Tools.
- External APIs.
- Databases.
- Documents.
- Retrievers.
- Structured outputs.
- Agents.
- Application workflows.

Instead of manually implementing every integration and interaction pattern, developers can use LangChain's standardized interfaces.

LangChain supports building applications ranging from simple model calls to tool-using agents and retrieval-augmented generation systems.

## 3.2 Simple definition

A useful way to understand LangChain:

```text
LangChain = Model Integrations
          + Application Abstractions
          + Tool Integration
          + Workflow Composition
          + Agent Capabilities
```

This is a conceptual description, not a literal package implementation.

## 3.3 Example: Without LangChain

Suppose you want to build a customer-support assistant.

You may need to implement:

1. Provider-specific API integration.
2. Authentication.
3. Request formatting.
4. Conversation message formatting.
5. Tool definitions.
6. Tool invocation.
7. Tool result handling.
8. Conversation state.
9. Output validation.
10. Error handling.

A direct provider API can perform the model interaction, but the surrounding application logic remains your responsibility.

## 3.4 Example: With LangChain

LangChain provides standardized abstractions for several of these responsibilities.

```text
User
  |
  v
Application
  |
  v
Prompt / Messages
  |
  v
Chat Model
  |
  +----------------------+
  |                      |
  v                      v
Final Response       Tool Call
                         |
                         v
                    Tool Execution
                         |
                         v
                    Tool Result
                         |
                         v
                    Model
                         |
                         v
                    Final Response
```

The application still owns business logic, authorization, infrastructure, and deployment.

## 3.5 What makes LangChain useful?

| Capability            | Description                                      |
| --------------------- | ------------------------------------------------ |
| Model abstraction     | Work with standardized model interfaces          |
| Provider integrations | Connect to different model providers             |
| Prompt management     | Construct reusable prompts                       |
| Message handling      | Represent conversations consistently             |
| Structured output     | Produce validated structured data                |
| Tool integration      | Connect models to application functions          |
| Agents                | Build model-driven tool-using applications       |
| Retrieval             | Connect models to external knowledge             |
| Streaming             | Deliver incremental model and application output |
| Middleware            | Customize agent execution                        |
| Ecosystem integration | Connect to external services and systems         |

---

# 4. Why LangChain Exists

## 4.1 The problem with standalone LLM APIs

An LLM API is primarily an interface for communicating with a model.

A real application usually requires much more.

For example, an AI-powered document assistant may require:

- File upload.
- Document parsing.
- Text extraction.
- Text splitting.
- Embedding generation.
- Vector storage.
- Similarity search.
- Context construction.
- Model invocation.
- Source attribution.
- Response validation.
- Authentication.
- Monitoring.

A model API does not automatically provide this complete application architecture.

## 4.2 Application complexity

Consider an AI assistant that uses three model providers.

Without a common abstraction, your code may contain separate provider-specific implementations.

```text
Application
    |
    +---- OpenAI Integration
    |
    +---- Anthropic Integration
    |
    +---- Google Integration
```

Each provider may have different:

- Request parameters.
- Authentication mechanisms.
- Response structures.
- Tool-calling conventions.
- Streaming formats.
- Error types.

LangChain provides common interfaces that reduce some of this integration complexity.

## 4.3 Standardization

A standardized interface allows application code to work with different compatible implementations.

Conceptually:

```text
Application Logic
       |
       v
Standardized Model Interface
       |
       +-------- OpenAI
       |
       +-------- Anthropic
       |
       +-------- Google
       |
       +-------- Other Providers
```

Provider-specific capabilities still differ. Standardization does not guarantee that every model supports every feature.

## 4.4 Reusability

Without reusable abstractions, developers repeatedly write:

- Prompt construction.
- Message conversion.
- Tool schemas.
- Retrieval logic.
- Output processing.
- Integration code.

LangChain makes these patterns easier to reuse.

## 4.5 Composition

A major benefit is the ability to compose components.

For example:

```text
User Question
     |
     v
Prompt Construction
     |
     v
Model
     |
     v
Output Validation
     |
     v
Application Response
```

More advanced systems can compose retrieval, tools, models, and other application components.

## 4.6 Important limitation

LangChain does not automatically make an application:

- Accurate.
- Secure.
- Scalable.
- Cost-efficient.
- Reliable.
- Production-ready.

Those qualities depend on architecture, implementation, testing, infrastructure, and operational controls.

---

# 5. What LangChain Is and Is Not

## 5.1 What LangChain is

LangChain is:

1. An LLM application development framework.
2. A collection of reusable abstractions.
3. An integration ecosystem.
4. A framework for building model-powered applications.
5. A framework with high-level agent APIs.
6. A foundation for composing model, tool, and retrieval interactions.

## 5.2 What LangChain is not

| Misconception                               | Correct understanding                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------- |
| LangChain is an LLM                         | LangChain connects applications to models; it is not itself an LLM        |
| LangChain trains GPT models                 | It primarily supports application development and model integration       |
| LangChain is a vector database              | It integrates with vector databases                                       |
| LangChain automatically creates RAG systems | Developers must design and configure retrieval pipelines                  |
| LangChain guarantees correct responses      | Model output can still be incorrect                                       |
| LangChain replaces backend engineering      | APIs, databases, security, and infrastructure remain necessary            |
| LangChain is only for chatbots              | It can support extraction, classification, search, automation, and agents |
| LangChain and LangGraph are identical       | They serve related but distinct purposes                                  |
| LangChain eliminates prompt engineering     | Prompt design and context engineering remain important                    |

## 5.3 Framework versus infrastructure

LangChain provides application-level abstractions.

It does not replace infrastructure such as:

- PostgreSQL.
- MongoDB.
- Redis.
- Kafka.
- Kubernetes.
- Cloud infrastructure.
- Authentication systems.
- API gateways.
- Object storage.

These systems can be integrated into a LangChain application when needed.

---

# 6. Core Concepts

This section introduces the major concepts used throughout the LangChain ecosystem.

## 6.1 Model

A model processes input and generates output.

Examples include:

- GPT-family models.
- Claude models.
- Gemini models.
- Open-weight models served through compatible APIs.

In LangChain, chat models generally expose a standardized interface.

Conceptually:

```text
Input Messages
      |
      v
   Chat Model
      |
      v
Output Message
```

## 6.2 Chat model

A chat model works with messages instead of treating every interaction as an isolated plain-text prompt.

Example:

```python
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="You are a Python programming assistant."),
    HumanMessage(content="Explain decorators.")
]
```

The model processes the message sequence and produces an assistant response.

## 6.3 Prompt

A prompt is the input context and instructions provided to a model.

It may contain:

- System instructions.
- User questions.
- Conversation history.
- Retrieved documents.
- Tool results.
- Formatting requirements.

Example:

```text
You are a technical interviewer.

Explain the following topic:
{topic}

Include:
1. Definition
2. Internal working
3. Example
4. Complexity
```

## 6.4 Message

A message is a structured unit of conversation.

Common message types include:

| Message type | Purpose                                |
| ------------ | -------------------------------------- |
| System       | Provides high-level model instructions |
| Human        | Represents user input                  |
| AI           | Represents assistant output            |
| Tool         | Represents tool execution output       |

Example:

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is Python?"),
    AIMessage(content="Python is a programming language."),
]
```

`ToolMessage` is used when representing tool results in a model conversation. Its relationship to tool calls is covered in the messages chapter.

## 6.5 Runnable

A Runnable is a common execution interface used by LangChain components.

It supports operations such as:

- `invoke()`
- `batch()`
- `stream()`
- `ainvoke()`
- `abatch()`
- `astream()`

Example:

```python
result = runnable.invoke(input_data)
```

Not every Python object is a Runnable. Components implementing the Runnable interface can participate in Runnable composition.

The full interface and LCEL composition patterns are covered in:

`09-runnable-interface-and-lcel.md`

## 6.6 Chain

A chain is a composition of operations that work together to produce a result.

Conceptually:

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
Output Processing
  |
  v
Result
```

In modern LangChain, Runnable composition is an important way to construct deterministic pipelines.

Do not assume that every application should be implemented as a traditional chain.

## 6.7 Tool

A tool is a callable capability that a model or agent can use.

Examples:

- Search the web.
- Query a database.
- Calculate a value.
- Retrieve a document.
- Call an external API.
- Execute an approved business operation.

Example:

```python
from langchain.tools import tool


@tool
def get_order_status(order_id: str) -> str:
    """Return the status of an order."""
    # Replace with a real, authorized database lookup.
    return f"Order {order_id} is being processed."
```

A tool definition alone does not guarantee that the model will execute it. A model or agent must be configured to use it.

## 6.8 Agent

An agent is an application component in which a model participates in deciding what action to take.

An agent may:

1. Receive a user request.
2. Inspect available tools.
3. Decide whether a tool is required.
4. Request a tool call.
5. Receive the tool result.
6. Continue reasoning or take another action.
7. Return a final response.

Modern LangChain provides `create_agent` as its primary high-level agent construction API.

Example:

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[multiply],
    system_prompt="You are a helpful mathematical assistant.",
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is 12 multiplied by 8?"
        }
    ]
})

print(result)
```

The model identifier is an illustrative provider/model reference. Verify that the selected model is available to your account and that the corresponding provider integration is installed.

## 6.9 Retriever

A retriever searches a knowledge source and returns relevant documents.

Example:

```text
User Question
      |
      v
   Retriever
      |
      v
Relevant Documents
      |
      v
Context for Model
```

Retrievers are foundational to many RAG applications.

## 6.10 Document

A LangChain `Document` represents text content with associated metadata.

Example:

```python
from langchain_core.documents import Document

document = Document(
    page_content="LangChain helps developers build LLM-powered applications.",
    metadata={
        "source": "langchain-notes.md",
        "category": "framework"
    }
)
```

The `page_content` field stores the document text, while `metadata` stores associated information.

## 6.11 Embedding

An embedding is a numerical representation of content.

It is commonly used for semantic search.

Conceptually:

```text
Text
  |
  v
Embedding Model
  |
  v
Vector Representation
  |
  v
Vector Database
```

Embeddings are covered in detail in:

`23-embeddings-and-vector-store-integrations.md`

## 6.12 Vector store

A vector store stores and retrieves vector representations.

Examples of vector database and vector-store technologies include:

- FAISS.
- Chroma.
- Pinecone.
- Qdrant.
- Weaviate.
- Milvus.

LangChain provides integrations for working with supported vector stores.

## 6.13 Memory and state

An LLM model does not automatically maintain application conversation state between independent requests.

An application must provide the relevant conversation context or use a persistence mechanism.

In modern agent applications:

- Short-term memory is commonly managed through thread-scoped agent state and checkpointers.
- Long-term memory uses a store for information that should persist across conversations or threads.

These concepts are covered in:

- `18-short-term-memory-and-conversation-history.md`
- `19-long-term-memory-and-persistence.md`

---

# 7. LangChain Ecosystem

LangChain is part of a broader ecosystem.

## 7.1 Main ecosystem components

```text
                    LANGCHAIN ECOSYSTEM
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
         LangChain       LangGraph      LangSmith
             |              |              |
             v              v              v
       Application       Workflow       Observability
       Components        Orchestration  Evaluation
       Agents            State          Tracing
       Integrations      Persistence    Monitoring
```

The products are complementary, not interchangeable.

## 7.2 LangChain

LangChain provides higher-level abstractions for building LLM-powered applications.

Important areas:

- Chat models.
- Prompts.
- Tools.
- Agents.
- Middleware.
- Structured outputs.
- Retrieval integrations.

## 7.3 LangGraph

LangGraph provides lower-level orchestration for stateful, long-running workflows.

It is useful when an application needs:

- Explicit workflow graphs.
- Conditional transitions.
- Stateful execution.
- Durable execution.
- Checkpointing.
- Human approval.
- Complex multi-agent coordination.

LangChain agents are built on LangGraph.

You do not need to use LangGraph directly for every simple model interaction.

## 7.4 LangSmith

LangSmith supports the development and operation of LLM applications.

Important capabilities include:

- Tracing.
- Debugging.
- Dataset management.
- Evaluation.
- Experimentation.
- Monitoring.

A production application should have a strategy for understanding what happened during model and tool execution.

## 7.5 Core ecosystem packages

| Package                      | Responsibility                                                           |
| ---------------------------- | ------------------------------------------------------------------------ |
| `langchain`                | High-level LangChain application and agent APIs                          |
| `langchain-core`           | Core abstractions, messages, prompts, documents, and Runnable interfaces |
| `langchain-classic`        | Legacy components and implementations retained for compatibility         |
| `langchain-text-splitters` | Text splitting and document transformation utilities                     |
| `langchain-openai`         | OpenAI integration                                                       |
| `langchain-anthropic`      | Anthropic integration                                                    |
| `langchain-google-genai`   | Google Gemini integration                                                |
| `langchain-mcp-adapters`   | MCP integration adapters                                                 |
| `langgraph`                | Stateful workflow and agent orchestration                                |
| `langsmith`                | Tracing, evaluation, and observability tooling                           |

Package availability and exact APIs can evolve. Always check the current package documentation before adding a dependency.

## 7.6 Important package distinction

A common architectural mistake is assuming that installing `langchain` automatically installs every provider integration.

Provider integrations are commonly distributed as separate packages.

For example:

```bash
pip install -U langchain
pip install -U langchain-openai
```

Then:

```python
from langchain_openai import ChatOpenAI
```

This separation makes provider integrations independently installable and maintainable.

---

# 8. How a LangChain Application Works

A LangChain application generally follows a lifecycle.

## 8.1 Basic lifecycle

```text
       USER INPUT
            |
            v
    INPUT VALIDATION
            |
            v
    PROMPT / MESSAGE BUILDING
            |
            v
       MODEL EXECUTION
            |
            v
    OUTPUT / TOOL DECISION
            |
      +-----+------+
      |            |
      v            v
  Final Output   Tool Call
                    |
                    v
               Tool Execution
                    |
                    v
                Tool Result
                    |
                    v
              Model Continues
                    |
                    v
                Final Output
```

This is a conceptual lifecycle. A simple model call may not involve tools or an agent loop.

## 8.2 Stage 1: Input

The application receives data.

Example:

```python
user_input = {
    "question": "Explain database indexing."
}
```

Inputs can originate from:

- REST APIs.
- Web applications.
- Mobile applications.
- Background jobs.
- Message queues.
- Internal services.

## 8.3 Stage 2: Validation

Validate input before passing it to a model.

Example:

```python
def validate_question(question: str) -> str:
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if len(question) > 5000:
        raise ValueError("Question is too long.")

    return question
```

Input validation should be performed by the application, not left entirely to the model.

## 8.4 Stage 3: Prompt construction

Prepare the instructions and context.

```text
System:
You are a database engineering assistant.

User:
Explain database indexing.
```

## 8.5 Stage 4: Model execution

Send the messages to the configured chat model.

The model may return:

- A normal assistant response.
- Structured output.
- A tool call.
- A refusal.
- An error from the provider or integration.

## 8.6 Stage 5: Output processing

The application may:

- Extract text.
- Validate structured output.
- Convert results into API responses.
- Store conversation history.
- Attach citations.
- Trigger downstream operations.

## 8.7 Stage 6: Response

Return the result to the caller.

For a production API, this may be a JSON response, a streamed response, or an event delivered through a WebSocket.

---

# 9. Understanding the Basic Application Lifecycle

## 9.1 Model invocation

A simple model call:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

response = model.invoke("Explain REST APIs.")

print(response.content)
```

`init_chat_model` provides a convenient way to initialize supported chat models.

The provider package and credentials must be configured correctly.

## 9.2 What happens internally?

Conceptually:

```text
Python Application
       |
       v
LangChain Model Interface
       |
       v
Provider Integration
       |
       v
HTTP Request
       |
       v
Model Provider
       |
       v
Model Inference
       |
       v
HTTP Response
       |
       v
LangChain Message Object
       |
       v
Application
```

The exact internal implementation depends on the provider integration.

## 9.3 Understanding the response

A chat model generally returns an `AIMessage` object rather than only a plain string.

Example:

```python
response = model.invoke("What is an API?")

print(response.content)
print(response)
print(response.usage_metadata)
```

Depending on the provider and model, the message may contain:

- Content.
- Metadata.
- Usage information.
- Tool calls.
- Additional provider-specific information.

Do not assume every metadata field is available for every provider.

---

# 10. Your First LangChain Application

This section builds a small working application.

## 10.1 Project structure

```text
langchain-first-app/
│
├── .env
├── .gitignore
├── requirements.txt
│
└── app.py
```

## 10.2 Create a virtual environment

Windows PowerShell:

```powershell
mkdir langchain-first-app
cd langchain-first-app

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

## 10.3 Install dependencies

```bash
pip install -U langchain langchain-openai python-dotenv
```

Create `requirements.txt`:

```text
langchain
langchain-openai
python-dotenv
```

For a reproducible project, pin and lock the exact versions you have tested rather than relying on unbounded version upgrades.

## 10.4 Configure environment variables

Create `.env`:

```env
OPENAI_API_KEY=your_api_key_here
```

Create `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.pyc
.pytest_cache/
```

Never commit real API keys to GitHub.

## 10.5 Create the application

Create `app.py`:

```python
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


load_dotenv()


def create_model():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured."
        )

    return init_chat_model(
        "openai:gpt-4.1-mini",
        temperature=0
    )


def ask_question(model, question: str) -> str:
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    response = model.invoke(question)

    return response.content


def main():
    try:
        model = create_model()

        print("LangChain Fundamentals Assistant")
        print("Type 'exit' to quit.")

        while True:
            question = input("\nYou: ").strip()

            if question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            if not question:
                print("Please enter a question.")
                continue

            answer = ask_question(model, question)

            print(f"\nAssistant: {answer}")

    except Exception as error:
        print(f"Application error: {error}")


if __name__ == "__main__":
    main()
```

Run:

```bash
python app.py
```

Example interaction:

```text
LangChain Fundamentals Assistant
Type 'exit' to quit.

You: What is LangChain?

Assistant: LangChain is a framework for building
applications powered by large language models...
```

The exact answer depends on the model.

## 10.6 Important limitation of this application

This is a basic question-answering loop, not a complete conversational-memory implementation.

Each `model.invoke(question)` call is independent unless you explicitly include previous messages or use a stateful application design.

Conversation state is covered later in this repository.

---

# 11. Understanding Models and Providers

## 11.1 What is a model provider?

A model provider hosts or exposes a model through an API.

Examples:

| Provider               | Example model family     |
| ---------------------- | ------------------------ |
| OpenAI                 | GPT                      |
| Anthropic              | Claude                   |
| Google                 | Gemini                   |
| Mistral AI             | Mistral                  |
| Meta                   | Llama                    |
| Other hosted providers | Provider-specific models |

## 11.2 Why provider integrations matter

Different providers may expose different:

- Authentication mechanisms.
- Model names.
- Request parameters.
- Tool-calling features.
- Streaming support.
- Multimodal capabilities.
- Usage metadata.
- Error responses.

LangChain integration packages help expose provider capabilities through common interfaces.

## 11.3 Provider-specific initialization

Using `init_chat_model`:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)
```

Using the provider-specific integration:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)
```

Both approaches are useful.

### When to use which?

| Approach                | Suitable situation                                 |
| ----------------------- | -------------------------------------------------- |
| `init_chat_model`     | Convenient initialization and provider flexibility |
| Provider-specific class | Provider-specific configuration and capabilities   |

The model abstraction does not erase provider-specific differences.

Detailed coverage:

`05-models-and-llm-integration.md`

---

# 12. Understanding Prompts and Messages

## 12.1 Why prompts matter

A model's response depends on the instructions and context it receives.

A prompt can specify:

- Role.
- Task.
- Context.
- Constraints.
- Output format.
- Examples.
- Safety instructions.

## 12.2 Plain-text prompt

```python
prompt = """
You are a Python expert.

Explain the following topic:
Python decorators.

Include:
1. Definition
2. Working
3. Example
4. Common mistakes
"""
```

## 12.3 Reusable prompt template

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert in {domain}."
    ),
    (
        "human",
        "Explain {topic} with a practical example."
    )
])

messages = prompt.invoke({
    "domain": "backend engineering",
    "topic": "Redis caching"
})

print(messages)
```

The prompt template generates structured messages from input variables.

## 12.4 Message roles

Example:

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

messages = [
    SystemMessage(
        content="You are an expert Python tutor."
    ),
    HumanMessage(
        content="Explain list comprehensions."
    )
]
```

The model can then process these messages:

```python
response = model.invoke(messages)

print(response.content)
```

## 12.5 Prompt engineering versus context engineering

| Prompt engineering                           | Context engineering                                         |
| -------------------------------------------- | ----------------------------------------------------------- |
| Focuses on instructions and prompt structure | Focuses on all information supplied to the model            |
| Defines how the task should be performed     | Determines what information the model can use               |
| Includes role, constraints, examples         | Includes prompts, history, retrieved data, tools, and state |
| Important for response quality               | Important for response relevance and reliability            |

Detailed coverage:

- `06-messages-and-conversation-structure.md`
- `07-prompt-templates-and-engineering.md`
- `20-context-engineering-and-context-management.md`

---

# 13. Understanding Outputs

## 13.1 Model output

A chat model usually returns a message object.

```python
response = model.invoke("Explain Python generators.")

print(response.content)
```

## 13.2 Text output

The content may be plain text.

Example:

```text
A Python generator is a function that yields
values lazily using the yield keyword.
```

## 13.3 Structured output

Applications often need predictable data rather than free-form text.

For example:

```json
{
  "topic": "Python",
  "difficulty": "Intermediate",
  "concepts": [
    "Generators",
    "Iterators",
    "Yield"
  ]
}
```

LangChain supports structured output techniques.

A simple example:

```python
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model


class TopicAnalysis(BaseModel):
    topic: str = Field(description="Topic name")
    difficulty: str = Field(
        description="Beginner, Intermediate, or Advanced"
    )
    summary: str


model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

structured_model = model.with_structured_output(
    TopicAnalysis
)

result = structured_model.invoke(
    "Analyze Python decorators for an intermediate learner."
)

print(result)
print(result.topic)
print(result.difficulty)
```

Structured output behavior depends on model and provider capabilities.

The complete topic is covered in:

`08-structured-output-and-output-parsers.md`

---

# 14. Understanding Tools and Agents

## 14.1 Why tools are necessary

A model can generate text, but it does not automatically have access to your application's database, filesystem, or external services.

Tools allow an application to expose controlled capabilities.

Examples:

```text
Model
  |
  +---- Calculator
  |
  +---- Database Search
  |
  +---- Weather API
  |
  +---- Document Retrieval
  |
  +---- Order Management API
```

## 14.2 Creating a tool

```python
from langchain.tools import tool


@tool
def calculate_area(length: float, width: float) -> float:
    """Calculate the area of a rectangle."""
    return length * width
```

The `@tool` decorator creates a tool definition from a Python callable and its description.

Tool schemas and descriptions are important because the model uses them to determine when and how to call a tool.

## 14.3 Creating an agent

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def get_product_price(product_name: str) -> str:
    """Get the price of a product by its name."""
    # Demonstration only. Replace with an authorized
    # product database or service lookup.
    prices = {
        "keyboard": "₹1,500",
        "mouse": "₹700",
    }

    return prices.get(
        product_name.lower(),
        "Product not found."
    )


agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[get_product_price],
    system_prompt=(
        "You are a shopping assistant. "
        "Use the product lookup tool when appropriate."
    ),
)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is the price of a keyboard?"
        }
    ]
})

print(result)
```

## 14.4 Tool versus agent

| Tool                                      | Agent                               |
| ----------------------------------------- | ----------------------------------- |
| Performs a defined operation              | Coordinates model-driven actions    |
| Has an input schema                       | Uses model and execution logic      |
| Usually implements a specific capability  | Can choose among available tools    |
| Does not independently decide when to run | Can decide whether a tool is needed |
| Can be called by application code         | Can orchestrate tool calls          |

## 14.5 Agent execution loop

```text
User Request
     |
     v
   Agent
     |
     v
   Model
     |
     v
Tool Required?
     |
 +---+---+
 |       |
No      Yes
 |       |
 v       v
Final   Tool Call
        |
        v
    Tool Result
        |
        v
      Model
        |
        v
      Final
```

The actual execution is controlled by the agent runtime and model tool-call responses.

Important: Tool execution must be secured by application-side authorization and validation. A model deciding to call a tool is not sufficient authorization to perform a sensitive action.

Detailed coverage:

- `11-tools-and-tool-calling.md`
- `12-langchain-agents-fundamentals.md`
- `14-agent-middleware-and-customization.md`

---

# 15. Understanding Chains and Workflows

## 15.1 What is a chain?

A chain combines multiple operations into a reusable execution pipeline.

Example:

```text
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
Final Result
```

## 15.2 Runnable composition

LangChain uses the Runnable interface to compose compatible components.

Example:

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple technical language."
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

The `|` operator composes compatible Runnable components.

## 15.3 What happens internally?

```text
Input Dictionary
      |
      v
ChatPromptTemplate
      |
      v
Message List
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

## 15.4 Deterministic workflow versus agent

This distinction is essential.

| Deterministic workflow                         | Agent                                        |
| ---------------------------------------------- | -------------------------------------------- |
| Execution path is defined by application logic | Model helps decide actions                   |
| Steps are predictable                          | Actions may vary by request                  |
| Easier to constrain                            | Requires stronger execution controls         |
| Useful for fixed processes                     | Useful for flexible task execution           |
| Often simpler to test                          | Requires testing tool selection and behavior |

Example deterministic workflow:

```text
Receive Document
      |
      v
Extract Text
      |
      v
Classify Document
      |
      v
Save Result
```

Example agent:

```text
Receive User Goal
      |
      v
Model Selects Action
      |
      +---- Search
      |
      +---- Query Database
      |
      +---- Call API
      |
      v
Final Response
```

Use a deterministic workflow when the task has a known sequence. Use an agent when model-driven action selection provides meaningful value.

Detailed coverage:

`09-runnable-interface-and-lcel.md`

`10-chains-and-workflow-composition.md`

---

# 16. Understanding Memory and State

## 16.1 The problem

Consider the following conversation:

```text
User: My name is Alex.

Assistant: Nice to meet you, Alex.

User: What is my name?

Assistant: Your name is Alex.
```

For the model to answer the final question correctly, the relevant earlier information must be available to it.

A model invocation does not automatically imply persistent conversation memory.

## 16.2 Conversation history

One approach is to pass previous messages.

```python
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)


messages = [
    HumanMessage(content="My name is Alex."),
    AIMessage(content="Nice to meet you, Alex."),
    HumanMessage(content="What is my name?")
]

response = model.invoke(messages)

print(response.content)
```

## 16.3 State

State is information maintained during an application or workflow execution.

Examples:

- Conversation messages.
- Current user request.
- Tool results.
- Workflow status.
- Approval status.
- Intermediate results.

## 16.4 Short-term memory

In modern LangChain agent applications, short-term memory is associated with thread-scoped agent state.

A checkpointer can persist state between interactions belonging to the same thread.

Conceptually:

```text
Thread ID: conversation-123
       |
       v
   Agent State
       |
       +---- Message History
       |
       +---- Intermediate Results
       |
       +---- Execution Context
       |
       v
   Checkpointer
       |
       v
   Persistent State
```

## 16.5 Long-term memory

Long-term memory stores information that can be reused across different conversations or threads.

Examples:

- User preferences.
- Application-specific knowledge.
- Saved facts.
- Reusable organizational information.

A store can provide access to long-term information.

## 16.6 Important distinction

| Short-term memory                  | Long-term memory                                    |
| ---------------------------------- | --------------------------------------------------- |
| Scoped to a conversation thread    | Can persist across threads                          |
| Tracks ongoing interaction state   | Stores reusable information                         |
| Commonly uses checkpoints          | Commonly uses a store                               |
| Useful for conversation continuity | Useful for persistent personalization and knowledge |

Detailed coverage:

- `13-agent-state-context-and-runtime.md`
- `18-short-term-memory-and-conversation-history.md`
- `19-long-term-memory-and-persistence.md`

---

# 17. LangChain vs Direct Model API Calls

## 17.1 Direct API approach

Example using a provider SDK:

```python
from openai import OpenAI

client = OpenAI()

response = client.responses.create(
    model="gpt-4.1-mini",
    input="Explain Python decorators."
)

print(response.output_text)
```

This approach directly uses the provider's SDK.

## 17.2 LangChain approach

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)

response = model.invoke(
    "Explain Python decorators."
)

print(response.content)
```

## 17.3 Comparison

| Dimension            | Direct provider SDK                   | LangChain                            |
| -------------------- | ------------------------------------- | ------------------------------------ |
| Model invocation     | Provider-specific                     | Standardized abstraction             |
| Provider features    | Direct access to provider API         | Depends on integration support       |
| Prompts              | Application-defined                   | Reusable prompt abstractions         |
| Messages             | Provider-specific structures          | Common message abstractions          |
| Tools                | Provider-specific implementation      | Tool abstractions and agent support  |
| Workflow composition | Build yourself or use other libraries | Runnable composition                 |
| Integrations         | Implement or select separately        | Broad integration ecosystem          |
| Framework overhead   | Usually lower                         | Additional abstraction layer         |
| Flexibility          | Direct provider control               | Higher-level application composition |

## 17.4 When should you use direct APIs?

Use a direct provider SDK when:

- You need a provider-specific feature not exposed by the integration.
- You want minimal abstraction.
- Your application only needs a simple model request.
- You need precise control over provider-specific request parameters.
- You want to minimize framework dependencies.

## 17.5 When should you use LangChain?

Use LangChain when:

- You need reusable model abstractions.
- You integrate multiple components.
- You need prompt and message composition.
- You need tool-using agents.
- You need retrieval integrations.
- You need standardized application interfaces.

**Engineering principle:** Use the simplest abstraction that satisfies your requirements. A framework is not automatically better than a direct API call.

---

# 18. LangChain vs LangGraph

These two technologies are closely related, but they solve different levels of application orchestration.

## 18.1 LangChain

LangChain provides higher-level application components.

Examples:

- Chat models.
- Prompts.
- Tools.
- Agents.
- Middleware.
- Retrieval integrations.

## 18.2 LangGraph

LangGraph provides explicit graph-based orchestration and state management.

It is useful for applications requiring:

- Conditional execution.
- Cyclic workflows.
- Stateful processes.
- Checkpointing.
- Human-in-the-loop interactions.
- Durable execution.
- Multi-agent orchestration.

## 18.3 Comparison

| Dimension            | LangChain                                                    | LangGraph                         |
| -------------------- | ------------------------------------------------------------ | --------------------------------- |
| Primary focus        | LLM application abstractions                                 | Stateful workflow orchestration   |
| Main building blocks | Models, prompts, tools, agents                               | Nodes, edges, state               |
| Workflow control     | High-level abstractions                                      | Explicit graph control            |
| Cyclic execution     | Available through agent runtime and underlying orchestration | First-class graph concept         |
| Persistence          | Available through integrations and agent state               | First-class checkpointing support |
| Human approval       | Supported through agent capabilities                         | Explicit workflow control         |
| Best use             | General LLM application development                          | Complex, stateful workflows       |

## 18.4 Relationship

```text
                 LANGCHAIN
                     |
                     v
               create_agent
                     |
                     v
                 LANGGRAPH
                     |
          +----------+----------+
          |          |          |
          v          v          v
         State    Execution  Persistence
                   Control
```

The diagram represents the relationship of LangChain's agent architecture to LangGraph. It does not mean every LangChain component requires a graph.

## 18.5 Which should you learn first?

Recommended order:

1. LangChain fundamentals.
2. Models and messages.
3. Prompt engineering.
4. Runnable composition.
5. Tools.
6. Agents.
7. Agent state and middleware.
8. LangGraph orchestration.

This sequence builds understanding before introducing lower-level workflow control.

---

# 19. Basic Application Patterns

The following patterns are common starting points for LangChain projects.

## 19.1 Question-answering application

```text
Question
   |
   v
Chat Model
   |
   v
Answer
```

Use case:

- Simple technical assistant.
- FAQ bot.
- Learning assistant.

## 19.2 Structured extraction

```text
Input Text
    |
    v
Chat Model
    |
    v
Structured Output
    |
    v
Validation
    |
    v
Application
```

Use case:

- Resume extraction.
- Invoice extraction.
- Customer data extraction.

## 19.3 Retrieval-augmented generation

```text
Documents
    |
    v
Document Processing
    |
    v
Embeddings
    |
    v
Vector Store


User Question
    |
    v
Retriever
    |
    v
Relevant Context
    |
    v
Chat Model
    |
    v
Grounded Answer
```

Use case:

- Document assistant.
- Enterprise knowledge search.
- Internal technical documentation assistant.

## 19.4 Tool-using assistant

```text
User Request
     |
     v
    Agent
     |
     v
    Model
     |
     v
Tool Selection
     |
     v
Tool Execution
     |
     v
Final Response
```

Use case:

- Database assistant.
- Customer-support automation.
- Research assistant.

## 19.5 Human-in-the-loop application

```text
User Request
     |
     v
Agent
     |
     v
Sensitive Operation
     |
     v
Human Approval
     |
  +--+--+
  |     |
Approve Reject
  |     |
  v     v
Execute Stop
```

Use case:

- Financial operations.
- Sending external communications.
- Modifying important records.
- Administrative actions.

Approval must be enforced by the application runtime, not merely requested in a prompt.

---

# 20. Configuration and Environment Management

## 20.1 Why configuration matters

A real LangChain application needs configuration for:

- API keys.
- Model names.
- Temperature.
- Timeouts.
- Retry policies.
- Database connections.
- Tracing.
- Deployment environments.

## 20.2 Environment variables

Example `.env`:

```env
OPENAI_API_KEY=your_api_key
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=langchain-fundamentals
```

Only configure LangSmith variables if you intend to use tracing and have configured the corresponding account and credentials.

## 20.3 Load configuration

```python
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise RuntimeError("Missing OPENAI_API_KEY")
```

## 20.4 Configuration separation

A production application should separate configuration from source code.

```text
Application
    |
    v
Configuration Layer
    |
    +---- Development
    |
    +---- Testing
    |
    +---- Staging
    |
    +---- Production
```

Do not hardcode API keys, database credentials, or deployment secrets.

---

# 21. Error Handling Fundamentals

LLM applications depend on external providers and services. Failures are expected.

## 21.1 Common failure categories

| Failure           | Example                     | Typical handling                    |
| ----------------- | --------------------------- | ----------------------------------- |
| Authentication    | Invalid API key             | Check secret configuration          |
| Rate limit        | Too many requests           | Backoff and retry when appropriate  |
| Timeout           | Provider takes too long     | Apply timeouts and bounded retries  |
| Network           | Connection failure          | Retry transient failures            |
| Invalid input     | Missing prompt variable     | Validate inputs                     |
| Output validation | Invalid structured response | Validate and handle parsing failure |
| Tool failure      | Database unavailable        | Return controlled tool errors       |
| Provider failure  | Service unavailable         | Apply retry and fallback policy     |

## 21.2 Basic exception handling

```python
from langchain.chat_models import init_chat_model


model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)


def ask_model(question: str):
    try:
        response = model.invoke(question)
        return response.content

    except ValueError as error:
        print(f"Input error: {error}")

    except Exception as error:
        print(f"Model request failed: {error}")

    return None
```

This is a learning example. Production applications should handle known provider and integration exceptions more precisely.

## 21.3 Retry strategy

A retry strategy should consider:

- Whether the error is transient.
- Whether the operation is safe to repeat.
- Maximum attempts.
- Exponential backoff.
- Randomized jitter.
- Total execution deadline.

Do not retry every failure. Invalid credentials and malformed requests generally require correction rather than repeated retries.

## 21.4 Idempotency

A read-only operation is often safe to retry.

A payment or order-creation operation may not be.

For state-changing tools, use appropriate idempotency controls to prevent duplicate operations.

Detailed coverage:

`15-agent-reliability-and-error-handling.md`

---

# 22. Testing Fundamentals

## 22.1 Why testing matters

An LLM application may fail even when its Python code executes successfully.

Possible problems:

- Incorrect model response.
- Wrong tool selection.
- Invalid tool arguments.
- Missing retrieved context.
- Poor structured output.
- Unexpected behavior after prompt changes.

Testing should cover both software correctness and model behavior.

## 22.2 Testing categories

| Test type           | Purpose                                        |
| ------------------- | ---------------------------------------------- |
| Unit testing        | Test isolated functions and components         |
| Integration testing | Test provider, database, and tool integrations |
| End-to-end testing  | Test complete application behavior             |
| Evaluation          | Measure response quality                       |
| Regression testing  | Detect changes in previously tested behavior   |
| Load testing        | Measure performance under traffic              |

## 22.3 Unit test example

```python
def validate_question(question: str) -> str:
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    return question


def test_validate_question():
    assert validate_question("  Hello  ") == "Hello"


def test_empty_question():
    try:
        validate_question("   ")
    except ValueError:
        return

    raise AssertionError("Expected ValueError")
```

Run with:

```bash
pytest
```

## 22.4 Mock model calls

Tests should not always call a real provider.

For many tests, mock the model interface or inject a fake implementation.

Benefits:

- Lower testing cost.
- Faster execution.
- Deterministic behavior.
- No provider dependency.
- Easier failure simulation.

Use integration tests separately to verify the real provider connection.

Detailed coverage:

`31-langchain-evaluation-and-benchmarking.md`

`32-langchain-testing-and-quality-engineering.md`

---

# 23. Security Fundamentals

LLM applications introduce security concerns beyond ordinary application development.

## 23.1 API key protection

Never expose provider API keys in:

- Frontend JavaScript.
- Public GitHub repositories.
- Browser storage.
- Client-side environment variables.
- Public logs.

Keep secrets on the server side.

## 23.2 Prompt injection

Prompt injection occurs when untrusted input attempts to override intended model instructions or manipulate application behavior.

Potential sources:

- User messages.
- Uploaded documents.
- Retrieved web pages.
- External tool results.
- Emails and support tickets.

Treat external content as untrusted data.

## 23.3 Tool security

A tool can access sensitive resources.

For example:

```python
@tool
def delete_user(user_id: str) -> str:
    """Delete a user account."""
    ...
```

A production implementation must not rely on the model to decide whether a user is authorized.

Enforce:

- Authentication.
- Authorization.
- Input validation.
- Permission checks.
- Audit logging.
- Approval for sensitive operations.
- Idempotency where necessary.

## 23.4 Data privacy

Avoid sending unnecessary sensitive data to external model providers.

Consider:

- Data minimization.
- Retention policies.
- PII redaction.
- Access controls.
- Provider data-processing terms.
- Logging restrictions.

## 23.5 Output validation

Do not treat generated text as trusted application data.

Validate:

- Structured output.
- Identifiers.
- Database query parameters.
- URLs.
- File paths.
- Business operations.

Detailed coverage:

`33-langchain-security-and-guardrails.md`

---

# 24. Performance Fundamentals

## 24.1 What affects performance?

The latency of a LangChain application may depend on:

- Model inference time.
- Prompt size.
- Output token count.
- Network latency.
- Number of model calls.
- Number of tool calls.
- Retrieval latency.
- Database latency.
- Serialization overhead.

## 24.2 Reduce unnecessary model calls

Poor design:

```text
User Input
    |
    v
Model Call 1
    |
    v
Model Call 2
    |
    v
Model Call 3
    |
    v
Final Response
```

If one model call can reliably perform the task, unnecessary calls increase latency and cost.

However, splitting a task into multiple calls may improve reliability or enable validation. Optimize based on measured results.

## 24.3 Streaming

Streaming allows output to be delivered incrementally rather than waiting for the complete response.

Conceptually:

```text
Model Generates:
  Token 1 -> Send
  Token 2 -> Send
  Token 3 -> Send
  Token 4 -> Send
```

This can improve perceived responsiveness.

## 24.4 Batching

Batching can process multiple independent inputs through a compatible Runnable.

```python
results = runnable.batch([
    input_1,
    input_2,
    input_3
])
```

Actual throughput and concurrency depend on the component and provider implementation.

## 24.5 Caching

Caching can reduce repeated work.

Possible cache targets:

- Model responses.
- Embeddings.
- Retrieval results.
- Expensive application computations.

Cache keys must account for relevant inputs, permissions, model configuration, and data freshness. Avoid sharing cached private responses across users.

Detailed coverage:

`16-streaming-and-real-time-execution.md`

`36-langchain-performance-and-cost-optimization.md`

---

# 25. Common Beginner Mistakes

| Mistake                                           | Why it is problematic                       | Better approach                                 |
| ------------------------------------------------- | ------------------------------------------- | ----------------------------------------------- |
| Assuming LangChain is an LLM                      | Confuses framework and model                | Understand the separation                       |
| Installing only `langchain`                     | Provider integration may be missing         | Install required integration packages           |
| Hardcoding API keys                               | Creates credential exposure                 | Use environment variables and secret managers   |
| Using outdated tutorials blindly                  | APIs may have changed                       | Follow current v1.x documentation               |
| Treating every application as an agent            | Adds unnecessary complexity                 | Prefer deterministic workflows when appropriate |
| Assuming model calls preserve history             | Model calls may be stateless                | Explicitly manage messages and state            |
| Trusting model output                             | Generated data can be invalid               | Validate outputs                                |
| Trusting tool arguments                           | Tool inputs can be incorrect or malicious   | Validate and authorize in application code      |
| Ignoring timeouts                                 | Requests can hang or fail slowly            | Configure bounded timeouts                      |
| Retrying all failures                             | Can repeat invalid or dangerous operations  | Retry only appropriate failures                 |
| Ignoring token usage                              | Causes unexpected costs                     | Monitor usage and optimize context              |
| Sending entire documents to a model               | Can exceed context limits and increase cost | Process and retrieve relevant content           |
| Assuming all providers support identical features | Provider capabilities differ                | Verify integration support                      |
| Skipping tests                                    | Regressions go unnoticed                    | Add unit, integration, and evaluation tests     |
| Assuming a successful API call means correctness  | The answer may still be wrong               | Evaluate application behavior                   |

---

# 26. Deprecated and Legacy Concepts

LangChain has evolved significantly. Older tutorials may use APIs that are no longer the recommended starting point for v1.x applications.

## 26.1 Legacy chain-oriented tutorials

Older examples may heavily rely on classes such as:

> **v1 compatibility note:** `LLMChain` is a legacy API. In LangChain v1, it is not imported from `langchain.chains`; install `langchain-classic` and import it from `langchain_classic.chains` when maintaining an older application. For new code, prefer Runnable composition.

```python
from langchain_classic.chains import LLMChain
```

These patterns are associated with older LangChain APIs and are retained in the legacy ecosystem.

For new v1.x learning, understand Runnable composition and modern application APIs instead of treating older chain classes as the default architecture.

## 26.2 Legacy agent APIs

Older examples may use:

> **v1 compatibility note:** `initialize_agent` is part of the legacy agent API and is not imported from `langchain.agents` in v1. Use the corresponding compatibility API from `langchain_classic` only when maintaining legacy code; use `create_agent` for new high-level agents.

```python
from langchain_classic.agents import initialize_agent
```

or older agent constructors and executor patterns.

For new high-level agent development, learn:

```python
from langchain.agents import create_agent
```

## 26.3 Legacy memory abstractions

Older tutorials may use classes such as:

- `ConversationBufferMemory`
- `ConversationBufferWindowMemory`
- `ConversationSummaryMemory`

Do not assume these are the recommended foundation for modern LangChain v1 agent state.

Learn thread-scoped state, checkpointers, and long-term stores instead.

## 26.4 Legacy package

The `langchain-classic` package provides legacy components and implementations retained for compatibility.

It should not be confused with the primary modern APIs in `langchain` and `langchain-core`.

## 26.5 Migration principle

When you encounter an older example:

1. Identify the LangChain version used.
2. Identify the package providing the imported class.
3. Check whether the API is deprecated or moved.
4. Find the current v1.x equivalent.
5. Test the updated code.
6. Record the migration in your project documentation.

Detailed coverage:

`42-legacy-apis-and-migration.md`

---

# 27. Best Practices

## 27.1 Architecture

- Keep application business logic separate from model invocation.
- Use the simplest suitable architecture.
- Prefer deterministic workflows for predictable processes.
- Use agents when dynamic action selection is necessary.
- Use LangGraph when explicit stateful orchestration is required.
- Keep provider-specific logic isolated where practical.

## 27.2 Code quality

- Use type hints.
- Keep functions focused.
- Separate configuration from implementation.
- Use meaningful tool names and descriptions.
- Validate external inputs.
- Validate structured outputs.
- Write unit and integration tests.

## 27.3 Reliability

- Set appropriate timeouts.
- Use bounded retries.
- Handle provider errors.
- Design safe fallbacks.
- Use idempotency for state-changing operations.
- Monitor latency and failure rates.

## 27.4 Security

- Store secrets securely.
- Enforce tool authorization in application code.
- Treat retrieved content as untrusted.
- Minimize sensitive data sent to providers.
- Validate model-generated output.
- Log sensitive information carefully.

## 27.5 Cost and performance

- Track token usage.
- Reduce unnecessary context.
- Avoid redundant model calls.
- Use streaming where appropriate.
- Cache safe, reusable computations.
- Measure before optimizing.

## 27.6 Documentation

For every LangChain feature used in a project, record:

- Package name.
- Installed version.
- API used.
- Configuration.
- Expected input.
- Expected output.
- Error behavior.
- Security considerations.
- Official reference.

---

# 28. Interview Questions and Answers

## Q1. What is LangChain?

LangChain is an open-source framework for building applications powered by large language models. It provides abstractions and integrations for models, prompts, messages, tools, agents, retrieval, and other application components.

## Q2. Why do developers use LangChain?

Developers use LangChain to reduce repetitive integration work, standardize model interactions, compose application components, connect tools and data sources, and build agentic applications.

## Q3. Is LangChain an LLM?

No. LangChain is an application development framework. It connects applications to LLMs hosted by external providers or compatible model services.

## Q4. What is the difference between an LLM and a chat model?

An LLM is a broad category of language model. A chat model exposes a conversational interface that generally works with structured messages and can support capabilities such as tool calling and structured output.

## Q5. What is a prompt?

A prompt is the instructions and contextual input provided to a model to guide its response.

## Q6. What is a message in LangChain?

A message is a structured conversation unit, such as a system, human, AI, or tool message.

## Q7. What is a Runnable?

A Runnable is a common LangChain execution interface. It supports methods such as `invoke`, `batch`, `stream`, and their asynchronous equivalents.

## Q8. What is LCEL?

LCEL stands for LangChain Expression Language. It provides a composition syntax for connecting Runnable components into execution pipelines.

## Q9. What is a chain?

A chain is a composition of operations that process input and produce output. Modern LangChain supports composing Runnable components to build these pipelines.

## Q10. What is a tool?

A tool is a callable function or operation that an application exposes for a model or agent to use.

## Q11. What is an agent?

An agent is a model-driven application component that can select actions, request tool calls, process results, and continue until it produces a response or reaches a stopping condition.

## Q12. What is the difference between a tool and an agent?

A tool implements a particular operation. An agent coordinates model-driven decisions about which operations to perform.

## Q13. What is a retriever?

A retriever searches a knowledge source and returns documents relevant to a query.

## Q14. What is a vector store?

A vector store stores vector representations and supports similarity-based retrieval.

## Q15. What is LangGraph?

LangGraph is a framework for building stateful, graph-based workflows and agents. It provides explicit orchestration, state management, and persistence capabilities.

## Q16. What is LangSmith?

LangSmith is a platform for tracing, debugging, evaluating, and monitoring LLM applications.

## Q17. What is the difference between LangChain and LangGraph?

LangChain provides higher-level application abstractions, while LangGraph provides lower-level stateful workflow orchestration. LangChain agents are built on LangGraph.

## Q18. Does LangChain automatically provide memory?

No. Application state and persistence must be designed and configured. Modern agent applications can use thread-scoped state and checkpointers for short-term memory, and stores for long-term memory.

## Q19. What is the difference between short-term and long-term memory?

Short-term memory is associated with an ongoing thread or workflow. Long-term memory stores information that can be reused across different threads or interactions.

## Q20. Can LangChain work with different model providers?

Yes. LangChain provides integrations for multiple providers. Exact capabilities and supported parameters depend on the provider integration and model.

## Q21. What is structured output?

Structured output is model-generated data that follows a defined schema, such as a Pydantic model or JSON structure.

## Q22. Why is tool authorization important?

A model can request a tool call, but it should not be trusted to determine whether the user is authorized to perform the operation. Authorization must be enforced by application code.

## Q23. What is RAG?

Retrieval-Augmented Generation is an architecture in which an application retrieves relevant external information and supplies it as context to a model to generate a grounded response.

## Q24. When should you use an agent instead of a deterministic workflow?

Use an agent when model-driven action selection provides meaningful value. Use a deterministic workflow when the execution sequence is known and predictable.

## Q25. Is LangChain necessary for every LLM application?

No. A direct provider SDK may be sufficient for simple applications. LangChain is useful when its abstractions, integrations, and orchestration capabilities solve a real engineering problem.

---

# 29. Practical Exercises

Complete these exercises before moving to the next chapter.

## Level 1 — Fundamentals

### Exercise 1: Explain LangChain

Write a short technical explanation covering:

- Definition.
- Purpose.
- Main capabilities.
- Limitations.

### Exercise 2: Identify ecosystem components

Explain the responsibility of:

- LangChain.
- LangGraph.
- LangSmith.
- `langchain-core`.
- Provider integration packages.

### Exercise 3: Build a model call

Create a Python application that:

1. Loads an API key from `.env`.
2. Initializes a chat model.
3. Accepts user input.
4. Invokes the model.
5. Prints the response.

## Level 2 — Application Components

### Exercise 4: Build a prompt template

Create a prompt template that accepts:

```python
{
    "topic": "Operating Systems",
    "difficulty": "Advanced",
    "format": "Interview preparation"
}
```

Generate a model response using the provided values.

### Exercise 5: Build a Runnable pipeline

Create a pipeline:

```text
Input
  |
  v
Prompt
  |
  v
Chat Model
  |
  v
String Output Parser
```

Use the Runnable composition operator.

### Exercise 6: Build a structured extractor

Create a Pydantic schema that extracts:

- Person name.
- Email.
- Skills.
- Years of experience.

Use structured output and validate the returned data.

## Level 3 — Tools and Agents

### Exercise 7: Create application tools

Build three tools:

1. Calculator.
2. Product lookup.
3. User information lookup.

Use safe test data. Do not connect destructive operations or expose private records.

### Exercise 8: Create an agent

Create an agent with the three tools.

Test whether it can:

- Select an appropriate tool.
- Supply valid arguments.
- Interpret tool results.
- Produce a final response.

### Exercise 9: Implement authorization

Add an application-side permission check to a tool.

Verify that unauthorized operations are rejected even if the model requests them.

## Level 4 — Engineering

### Exercise 10: Add error handling

Simulate:

- Invalid credentials.
- Timeout.
- Rate limit.
- Tool failure.
- Invalid input.

Document the expected behavior.

### Exercise 11: Add tests

Write:

- Unit tests for input validation.
- Tests for tool functions.
- Integration tests for the model.
- Regression tests for expected application behavior.

### Exercise 12: Build a mini project

Build a technical learning assistant that supports:

- Topic explanations.
- Difficulty-based responses.
- Structured topic analysis.
- Calculator tool.
- Conversation history.
- Input validation.
- Error handling.

Document its architecture and setup instructions.

---

# 30. Knowledge Check

Use these questions to evaluate your understanding.

|  # | Question                   | Expected understanding                |
| -: | -------------------------- | ------------------------------------- |
|  1 | What is LangChain?         | LLM application framework             |
|  2 | What is a model provider?  | Service exposing models               |
|  3 | What is a chat model?      | Message-based model interface         |
|  4 | What is a prompt?          | Instructions and context              |
|  5 | What is a message?         | Structured conversation unit          |
|  6 | What is a Runnable?        | Common execution interface            |
|  7 | What is LCEL?              | Runnable composition syntax           |
|  8 | What is a tool?            | Callable application capability       |
|  9 | What is an agent?          | Model-driven action coordinator       |
| 10 | What is a retriever?       | Relevant document retrieval           |
| 11 | What is a vector store?    | Vector storage and retrieval          |
| 12 | What is RAG?               | Retrieval-augmented generation        |
| 13 | What is LangGraph?         | Stateful graph orchestration          |
| 14 | What is LangSmith?         | Observability and evaluation          |
| 15 | What is short-term memory? | Thread-scoped application state       |
| 16 | What is long-term memory?  | Cross-thread persistent information   |
| 17 | Why validate model output? | Generated output may be invalid       |
| 18 | Why authorize tools?       | Model decisions are not permissions   |
| 19 | When use direct SDKs?      | Simple or provider-specific cases     |
| 20 | When use agents?           | Dynamic model-driven action selection |

---

# 31. Summary and Revision Notes

## 31.1 Important definitions

| Term         | Definition                                             |
| ------------ | ------------------------------------------------------ |
| LangChain    | Framework for LLM-powered applications                 |
| LLM          | Large Language Model                                   |
| Chat model   | Model interface that processes conversational messages |
| Provider     | Service exposing model capabilities                    |
| Prompt       | Instructions and context supplied to a model           |
| Message      | Structured unit of conversation                        |
| Runnable     | Common execution interface                             |
| LCEL         | Runnable composition syntax                            |
| Chain        | Composed application processing pipeline               |
| Tool         | Callable application capability                        |
| Agent        | Model-driven action coordinator                        |
| Document     | Text content with metadata                             |
| Embedding    | Numerical representation of content                    |
| Vector store | Storage and retrieval system for vectors               |
| Retriever    | Component that retrieves relevant documents            |
| RAG          | Retrieval-Augmented Generation                         |
| State        | Data maintained during execution                       |
| Checkpointer | Mechanism for persisting workflow state                |
| LangGraph    | Stateful workflow orchestration framework              |
| LangSmith    | LLM tracing, evaluation, and monitoring platform       |

## 31.2 Core architecture

```text
                    USER
                     |
                     v
                APPLICATION
                     |
                     v
             LANGCHAIN COMPONENTS
                     |
          +----------+----------+
          |          |          |
          v          v          v
        PROMPT      MODEL      TOOLS
          |          |          |
          |          v          |
          |       PROVIDER      |
          |                     |
          +----------+----------+
                     |
                     v
             APPLICATION OUTPUT
```

## 31.3 Essential concepts to remember

1. LangChain is a framework, not a model.
2. Provider integrations connect LangChain to model services.
3. Chat models work with structured messages.
4. Prompts define instructions and context.
5. Runnables provide a common execution interface.
6. LCEL composes compatible Runnable components.
7. Tools expose application capabilities.
8. Agents use models to decide actions.
9. Retrievers provide relevant documents.
10. Vector stores support vector-based retrieval.
11. LangGraph provides stateful workflow orchestration.
12. LangSmith supports observability and evaluation.
13. Conversation history must be explicitly managed.
14. Model-generated output must be validated.
15. Tool authorization must be enforced by application code.

## 31.4 Readiness checklist

Before moving to the next chapter, verify that you can:

- [ ] Explain LangChain without confusing it with an LLM.
- [ ] Describe the LangChain ecosystem.
- [ ] Initialize a chat model.
- [ ] Invoke a model.
- [ ] Understand message objects.
- [ ] Create a prompt template.
- [ ] Explain Runnable and LCEL.
- [ ] Explain tools and agents.
- [ ] Distinguish workflows from agents.
- [ ] Explain state and memory.
- [ ] Explain LangChain versus LangGraph.
- [ ] Configure API credentials securely.
- [ ] Implement basic error handling.
- [ ] Explain the security implications of tool execution.

---

# 32. Next Learning Steps

The next chapter is:

**`02-langchain-core-architecture.md`**

You will study the internal architecture and foundational abstractions behind LangChain.

Topics include:

1. LangChain architecture overview.
2. Package responsibilities.
3. `langchain-core` architecture.
4. Model abstraction interfaces.
5. Message architecture.
6. Prompt architecture.
7. Runnable architecture.
8. Document architecture.
9. Tool architecture.
10. Integration architecture.
11. Execution flow.
12. Component interaction.
13. Extension points.
14. Architectural design patterns.

Recommended learning order:

```text
01. LangChain Fundamentals
          |
          v
02. LangChain Core Architecture
          |
          v
03. LangChain Core Architecture Details
          |
          v
04. Packages and Ecosystem
          |
          v
05. Models and LLM Integration
```

---

# 33. Official References

Use official documentation as the source of truth for API behavior and version-specific changes.

## 33.1 LangChain documentation

- [LangChain Python Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Introduction](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [LangChain Short-Term Memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain Runtime](https://docs.langchain.com/oss/python/langchain/runtime)

## 33.2 LangChain API reference

- [Python API Reference](https://reference.langchain.com/python/langchain)
- [Create Agent API](https://reference.langchain.com/python/langchain/agents/factory/create_agent)
- [Middleware API](https://reference.langchain.com/python/langchain/middleware)

## 33.3 LangGraph documentation

- [LangGraph Python Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

## 33.4 LangSmith documentation

- [LangSmith Documentation](https://docs.smith.langchain.com/)

## 33.5 Package references

- [LangChain on PyPI](https://pypi.org/project/langchain/)
- [LangChain Core on PyPI](https://pypi.org/project/langchain-core/)
- [LangGraph on PyPI](https://pypi.org/project/langgraph/)
- [LangSmith on PyPI](https://pypi.org/project/langsmith/)

---

**Chapter status:** Fundamentals documented.

**Version policy:** This chapter targets LangChain v1.x. Verify API signatures, package compatibility, and provider capabilities against the official documentation and the exact versions locked in your project before using examples in production.

**Repository path:** `docs/01-langchain-fundamentals.md`
