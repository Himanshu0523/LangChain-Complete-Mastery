

# 22. LangChain Integrations and Extensibility

> **Integration lifecycle warning (2027):** The official `langchain-community` repository was sunset on May 22, 2026 and archived read-only on June 19, 2026. Treat its integrations as legacy compatibility components, not as the default for new production systems. Prefer dedicated provider/partner packages listed in the [official integration catalog](https://docs.langchain.com/oss/python/integrations/providers/overview). Where no maintained replacement exists, isolate the dependency behind an application-owned adapter, pin its version, assess security and maintenance risk, and test it explicitly. Do not assume every community integration has a direct replacement.



## 1. Introduction

LangChain is designed as an extensible ecosystem rather than a framework tied to one model provider, vector database, cloud platform, or infrastructure vendor.

Its integration architecture allows developers to connect external services through standardized interfaces. A component implemented against a LangChain Core interface can participate in common workflows without requiring every application to understand the underlying provider's API.

For example, a RAG application can use:

- OpenAI, Anthropic, Google, or locally hosted chat models.
- OpenAI or Hugging Face embedding models.
- Pinecone, Qdrant, Chroma, PostgreSQL, or Elasticsearch vector stores.
- Local files, S3, databases, APIs, or document-management systems.
- Built-in or custom retrievers.
- Built-in or custom tools.
- Custom middleware, callbacks, caches, and storage backends.

The central engineering principle is:

> Integrate external systems through stable abstractions, isolate provider-specific behavior, and preserve the capabilities required by the application.

This chapter covers the integration ecosystem, provider selection, custom component development, testing, packaging, security, and production engineering.

---

## 2. LangChain Integration Architecture

### 2.1 High-level architecture

```text
                    Application
                         |
                         v
                LangChain Workflows
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       Models         Retrievers       Tools
          |              |              |
          v              v              v
    Chat Providers   Vector Stores   External APIs
    Embeddings       Search Engines  Databases
          |              |              |
          +--------------+--------------+
                         |
                         v
                  langchain-core
                         |
                         v
               Standard Interfaces
```

`langchain-core` defines the abstractions that allow integrations to work together.

An integration package implements one or more of these abstractions.

For example:

```text
langchain-core
    |
    +-- BaseChatModel
    |       |
    |       +-- langchain-openai
    |       +-- langchain-anthropic
    |       +-- langchain-google-genai
    |
    +-- Embeddings
    |       |
    |       +-- Provider embedding implementations
    |
    +-- VectorStore
    |       |
    |       +-- Pinecone
    |       +-- Qdrant
    |       +-- Chroma
    |
    +-- BaseRetriever
    |       |
    |       +-- Custom retrievers
    |
    +-- Runnable
            |
            +-- Chains
            +-- Tools
            +-- Custom workflows
```

### 2.2 Why standardized interfaces matter

Without a shared interface, an application becomes tightly coupled to each provider.

For example:

```python
# Provider-specific application code

response = openai_client.chat.completions.create(
    model="some-model",
    messages=[
        {"role": "user", "content": "Explain RAG"}
    ],
)
```

Changing providers may require rewriting application logic.

With a LangChain chat model:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

response = model.invoke(
    "Explain Retrieval-Augmented Generation."
)

print(response.content)
```

The application interacts with a standardized model interface.

However, abstraction does not guarantee identical behavior. Providers can differ in:

- Tool-calling support.
- Structured-output behavior.
- Token limits.
- Streaming semantics.
- Multimodal capabilities.
- Usage metadata.
- Rate limits.
- Safety behavior.
- Model-specific parameters.

Provider portability must therefore be tested rather than assumed.

---

## 3. LangChain Package Ecosystem

Modern LangChain uses a modular package architecture.

### 3.1 Core packages

| Package                 | Responsibility                                                              |
| ----------------------- | --------------------------------------------------------------------------- |
| `langchain`           | High-level application framework and commonly used APIs                     |
| `langchain-core`      | Base abstractions, messages, prompts, tools, documents, and Runnables       |
| `langchain-community` | Community-maintained integrations and components                            |
| `langchain-classic`   | Legacy chain and related APIs maintained for compatibility                  |
| `langgraph`           | Stateful, graph-based agent and workflow orchestration                      |
| Provider packages       | Provider-specific models, embeddings, vector stores, and other integrations |
| `langsmith`           | Tracing, evaluation, and observability                                      |

The precise dependency structure can change between releases. Check the current installation instructions for the component you intend to use.

### 3.2 Core abstraction package

Install:

```bash
pip install langchain-core
```

Common imports include:

```python
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_core.retrievers import BaseRetriever
```

Core contains interfaces and shared abstractions, not every third-party provider implementation.

### 3.3 High-level LangChain package

Install:

```bash
pip install langchain
```

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
)
```

The provider package must also be installed.

### 3.4 Provider-specific packages

Examples:

| Provider or service   | Typical package            |
| --------------------- | -------------------------- |
| OpenAI                | `langchain-openai`       |
| Anthropic             | `langchain-anthropic`    |
| Google Gen AI         | `langchain-google-genai` |
| AWS                   | `langchain-aws`          |
| Groq                  | `langchain-groq`         |
| Ollama                | `langchain-ollama`       |
| Hugging Face          | `langchain-huggingface`  |
| Mistral AI            | `langchain-mistralai`    |
| Pinecone              | `langchain-pinecone`     |
| Qdrant                | `langchain-qdrant`       |
| Chroma                | `langchain-chroma`       |
| MongoDB               | `langchain-mongodb`      |
| PostgreSQL / PGVector | `langchain-postgres`     |

Package availability, import paths, and supported features are version-dependent. Consult the official integration page before selecting a dependency.

### 3.5 Community integrations

`langchain-community` provides community-maintained integrations for a variety of services and utilities.

Install:

```bash
pip install langchain-community
```

Use the dedicated provider package when one is recommended by the current documentation.

Do not assume that every integration historically available in `langchain-community` remains there.

### 3.6 Legacy compatibility

Older LangChain applications may use APIs such as:

> **v1 compatibility note:** `RetrievalQA` and `LLMChain` are legacy APIs. They are not imported from `langchain.chains` in LangChain v1. For maintenance, install `langchain-classic` and use `langchain_classic.chains`; for new applications, prefer explicit Runnable composition and current RAG patterns.

```python
from langchain_classic.chains import RetrievalQA
from langchain_classic.chains import LLMChain
```

These patterns belong to the legacy API ecosystem. In modern applications, prefer explicit Runnable composition and current documented interfaces.

Where legacy functionality is needed, examine `langchain-classic` and the relevant migration documentation.

**Important:** Do not mix legacy examples with modern v1 examples without understanding their package and version requirements.

---

## 4. Integration Categories

LangChain integrations can be grouped according to the responsibilities they implement.

| Category         | Purpose                           | Examples                             |
| ---------------- | --------------------------------- | ------------------------------------ |
| Chat models      | Generate conversational responses | OpenAI, Anthropic, Ollama            |
| Embeddings       | Convert text into vectors         | OpenAI embeddings, Hugging Face      |
| Vector stores    | Store and search vectors          | Qdrant, Pinecone, Chroma             |
| Document loaders | Load source documents             | PDF, HTML, S3, databases             |
| Text splitters   | Divide documents into chunks      | Recursive character splitting        |
| Retrievers       | Retrieve relevant documents       | Vector, hybrid, API retrievers       |
| Tools            | Execute external operations       | Search, database, APIs               |
| Checkpointing    | Persist workflow state            | LangGraph checkpointers              |
| Stores           | Persist application data          | Key-value stores                     |
| Callbacks        | Observe execution events          | Logging and tracing                  |
| Caches           | Reuse previously computed results | Model and embedding caches           |
| Rerankers        | Improve result ordering           | Cross-encoder and provider rerankers |
| Multimodal       | Process multiple content types    | Images, audio, video                 |

### 4.1 Choosing the right abstraction

Use a chat model when the external service generates conversational messages.

Use an embedding integration when the service transforms input into vectors.

Use a vector store when the service provides vector insertion, deletion, and similarity search.

Use a retriever when the application needs a query-to-documents interface.

Use a tool when an agent or workflow must execute an operation.

Use a Runnable when a component needs to participate in LangChain's execution protocol.

Use a LangGraph persistence mechanism when state must survive workflow execution or interruption.

Do not implement a custom component when an existing supported integration already satisfies the requirements.

---

## 5. Provider Integration and Model Portability

### 5.1 Unified chat model initialization

The `init_chat_model` factory provides a unified way to initialize supported chat models.

Install the required packages:

```bash
pip install langchain langchain-openai
```

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-model",
    temperature=0,
    timeout=30,
    max_retries=2,
)

response = model.invoke(
    "Explain vector databases."
)

print(response.content)
```

The model identifier and available parameters depend on the provider.

### 5.2 Switching providers

```python
from langchain.chat_models import init_chat_model

openai_model = init_chat_model(
    "openai:your-model",
    temperature=0,
)

anthropic_model = init_chat_model(
    "anthropic:your-model",
    temperature=0,
)

prompt = "Explain the difference between SQL and NoSQL."

openai_response = openai_model.invoke(prompt)
anthropic_response = anthropic_model.invoke(prompt)
```

This demonstrates interface portability.

It does not guarantee equivalent output, pricing, latency, or model capabilities.

### 5.3 Configurable model selection

Applications sometimes need to select a model at runtime.

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:your-default-model",
    configurable_fields="any",
    config_prefix="runtime",
    temperature=0,
)

response = model.invoke(
    "Explain RAG.",
    config={
        "configurable": {
            "runtime_model": "anthropic:your-model",
            "runtime_temperature": 0.2,
        }
    },
)
```

Use runtime model selection only when the application has a controlled provider and model allowlist.

Never let an untrusted client freely select arbitrary model identifiers or endpoints.

### 5.4 Provider-specific configuration

Different providers expose different capabilities and parameters.

Examples include:

- API base URL.
- API version.
- Deployment name.
- Region.
- Project identifier.
- Model-specific token limits.
- Safety settings.
- Tool-choice configuration.
- Reasoning settings.
- Transport options.

Keep provider-specific configuration in an adapter or configuration module.

Avoid scattering provider-specific settings throughout business logic.

### 5.5 Capability matrix

A provider compatibility matrix should be maintained for important application features.

| Capability        | Provider A | Provider B | Provider C |
| ----------------- | ---------- | ---------- | ---------- |
| Basic generation  | Verify     | Verify     | Verify     |
| Streaming         | Verify     | Verify     | Verify     |
| Tool calling      | Verify     | Verify     | Verify     |
| Structured output | Verify     | Verify     | Verify     |
| Image input       | Verify     | Verify     | Verify     |
| Audio input       | Verify     | Verify     | Verify     |
| Usage metadata    | Verify     | Verify     | Verify     |
| Async execution   | Verify     | Verify     | Verify     |

Do not mark a capability as supported merely because the base LangChain abstraction exposes a corresponding method. Confirm support for the actual model and deployment.

---

## 6. Integration Configuration and Dependency Management

### 6.1 Install only required dependencies

Example:

```bash
pip install \
    langchain \
    langchain-core \
    langchain-openai \
    langchain-qdrant \
    langchain-community
```

This is an example dependency set, not a universal installation command.

Install only the integrations that the application uses.

### 6.2 Environment configuration

Example `.env`:

```env
OPENAI_API_KEY=your-api-key
ANTHROPIC_API_KEY=your-api-key

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your-qdrant-key

LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=integration-lab
```

Load configuration:

```python
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise RuntimeError("OPENAI_API_KEY is missing")
```

Do not commit `.env` files or expose secrets through logs.

### 6.3 Pin dependency versions

For reproducible environments:

```text
langchain==<tested-version>
langchain-core==<compatible-version>
langchain-openai==<tested-version>
langchain-qdrant==<tested-version>
```

Replace placeholders with versions verified by the project.

Use a dependency lockfile generated by your package manager.

For example:

```bash
uv add langchain langchain-openai
uv lock
```

Or:

```bash
pip install langchain langchain-openai
pip freeze > requirements.txt
```

A lockfile should be tested in a clean environment before deployment.

### 6.4 Optional dependencies

Some integrations require optional packages or system libraries.

Common causes of installation failure include:

- Missing provider SDKs.
- Incompatible Python versions.
- Conflicting Pydantic versions.
- Native library dependencies.
- Incorrect package names.
- Old transitive dependencies.
- Incompatible versions of `langchain-core`.

Use the installation instructions for the exact integration rather than installing arbitrary dependencies to resolve import errors.

---

## 7. Runnable-Based Custom Integrations

A custom integration does not always need to subclass a specialized LangChain class.

When a component is simply a transformation or processing step, the Runnable protocol may be sufficient.

### 7.1 RunnableLambda

```python
from langchain_core.runnables import RunnableLambda

def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())

normalizer = RunnableLambda(normalize_text)

result = normalizer.invoke(
    "  LangChain   Integration   "
)

print(result)
```

Expected result:

```text
LangChain Integration
```

### 7.2 Compose custom components

```python
from langchain_core.runnables import RunnableLambda

def clean_text(text: str) -> str:
    return text.strip()

def add_prefix(text: str) -> str:
    return f"Processed: {text}"

pipeline = (
    RunnableLambda(clean_text)
    | RunnableLambda(add_prefix)
)

result = pipeline.invoke("  Hello LangChain  ")

print(result)
```

### 7.3 RunnableLambda versus a specialized integration

| Requirement                        | Recommended abstraction   |
| ---------------------------------- | ------------------------- |
| Simple input transformation        | `RunnableLambda`        |
| Streaming generator transformation | `RunnableGenerator`     |
| Chat model implementation          | `BaseChatModel`         |
| Embedding provider implementation  | Embeddings interface      |
| Custom retrieval system            | `BaseRetriever`         |
| Custom vector database integration | `VectorStore` interface |
| External operation for an agent    | Tool interface            |

A Runnable wrapper can be sufficient for an application-specific adapter.

A reusable provider integration should implement the appropriate domain interface when interoperability requires it.

---

## 8. Building a Custom Tool Integration

Tools expose operations to agents and workflows.

A tool generally has:

- A name.
- A description.
- An input schema.
- An execution implementation.
- An output.
- Error-handling behavior.

### 8.1 Create a custom tool

```python
from langchain_core.tools import tool

@tool
def calculate_total(
    price: float,
    quantity: int,
) -> float:
    """Calculate the total price for a quantity of items."""
    if price < 0:
        raise ValueError("Price cannot be negative")

    if quantity < 0:
        raise ValueError("Quantity cannot be negative")

    return price * quantity
```

Inspect its schema:

```python
print(calculate_total.name)
print(calculate_total.description)
print(calculate_total.args_schema.model_json_schema())
```

Invoke it directly:

```python
result = calculate_total.invoke(
    {
        "price": 250,
        "quantity": 4,
    }
)

print(result)
```

### 8.2 Typed input schemas

For more complex tools, define a Pydantic schema.

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class ProductSearchInput(BaseModel):
    query: str = Field(
        description="Product search query"
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of results"
    )

@tool(args_schema=ProductSearchInput)
def search_products(
    query: str,
    limit: int = 5,
) -> list[dict]:
    """Search the product catalog."""
    # Replace with an actual database or service call.
    return []
```

Input validation should happen before expensive or sensitive operations.

### 8.3 Tool error handling

Distinguish between:

- Invalid user input.
- Authorization failures.
- External service failures.
- Rate-limit responses.
- Timeouts.
- Unexpected internal errors.

Do not expose stack traces, database credentials, or internal service details in tool output.

Return an appropriate error representation or allow the workflow's documented error-handling mechanism to handle the failure.

### 8.4 Runtime context and dependency injection

Tools may need authenticated user information, database connections, or application-specific dependencies.

Do not trust an agent-generated user ID or permission level.

Use trusted runtime context and server-side authorization.

The application must enforce:

```text
Request
  |
  v
Authentication
  |
  v
Authorization
  |
  v
Tool Input Validation
  |
  v
Tool Execution
  |
  v
Result Sanitization
```

Tool descriptions and schemas help the model select and call tools. They do not provide security boundaries.

---

## 9. Building a Custom Retriever

A retriever is an interface that accepts a query and returns relevant `Document` objects.

A retriever does not have to use a vector database.

It can retrieve information from:

- SQL databases.
- REST APIs.
- Search engines.
- Graph databases.
- Internal knowledge services.
- In-memory collections.
- Hybrid retrieval pipelines.

### 9.1 Implement BaseRetriever

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

class KeywordRetriever(BaseRetriever):
    documents: list[Document]
    k: int = 3

    def _get_relevant_documents(self, query: str) -> list[Document]:
        query_terms = set(query.lower().split())

        scored_documents = []

        for document in self.documents:
            content_terms = set(
                document.page_content.lower().split()
            )

            score = len(query_terms & content_terms)

            if score > 0:
                scored_documents.append(
                    (score, document)
                )

        scored_documents.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            document
            for _, document in scored_documents[:self.k]
        ]
```

Create documents:

```python
documents = [
    Document(
        page_content="LangChain supports custom retrievers.",
        metadata={"source": "guide-1"},
    ),
    Document(
        page_content="Vector databases store embeddings.",
        metadata={"source": "guide-2"},
    ),
    Document(
        page_content="LangGraph supports stateful workflows.",
        metadata={"source": "guide-3"},
    ),
]
```

Instantiate and invoke:

```python
retriever = KeywordRetriever(
    documents=documents,
    k=2,
)

results = retriever.invoke("LangChain retrievers")

for document in results:
    print(document.page_content)
```

This is a teaching implementation, not a production search algorithm.

It uses simple token overlap and does not provide stemming, semantic similarity, ranking calibration, or sophisticated filtering.

### 9.2 Async retrieval

If the underlying service provides native asynchronous I/O, implement `_aget_relevant_documents`.

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

class ApiRetriever(BaseRetriever):
    api_client: object
    k: int = 5

    async def _aget_relevant_documents(
        self,
        query: str,
    ) -> list[Document]:
        records = await self.api_client.search(
            query=query,
            limit=self.k,
        )

        return [
            Document(
                page_content=record["text"],
                metadata={
                    "id": record["id"],
                    "source": record.get("source"),
                },
            )
            for record in records
        ]
```

This example assumes that the supplied client has an asynchronous `search` method returning records with the shown fields.

Use a native synchronous implementation as well when synchronous execution is part of the integration's supported contract.

Do not implement asynchronous methods by blocking the event loop with synchronous network calls.

### 9.3 Retriever design requirements

A production retriever should consider:

- Query validation.
- Tenant and user filtering.
- Authorization.
- Result limits.
- Metadata preservation.
- Timeouts.
- Retry behavior.
- Empty results.
- Async support.
- Ranking quality.
- Observability.
- Source attribution.

### 9.4 Retriever versus vector store

| Retriever                     | Vector store                                 |
| ----------------------------- | -------------------------------------------- |
| Accepts a string query        | Stores and searches documents or vectors     |
| Returns documents             | Supports vector-oriented operations          |
| Can combine multiple sources  | Usually represents one storage backend       |
| May use non-vector search     | Commonly supports similarity search          |
| Focuses on retrieval behavior | Focuses on persistence and search operations |

A vector store can commonly be exposed as a retriever using its retriever conversion method.

---

## 10. Building a Custom Vector Store Integration

A vector store provides a standardized interface for storing documents and retrieving similar documents.

### 10.1 Core responsibilities

A vector store integration commonly supports:

1. Document insertion.
2. Embedding generation or vector ingestion.
3. Similarity search.
4. Search with metadata filters.
5. Document deletion.
6. Document IDs.
7. Optional relevance scoring.
8. Optional asynchronous methods.

The exact methods and capabilities depend on the `VectorStore` interface version.

### 10.2 Conceptual implementation

```text
LangChain VectorStore Interface
              |
              v
       Custom VectorStore
              |
       +------+------+
       |             |
       v             v
  Embeddings     Database Client
       |             |
       +------+------+
              |
              v
       Vector Database
```

A custom vector store should translate LangChain operations into the database's native API.

Conceptual responsibilities:

```python
class CustomVectorStore:
    def add_documents(self, documents, **kwargs):
        # Generate or receive embeddings.
        # Persist vectors and metadata.
        # Return stored document identifiers.
        pass

    def similarity_search(self, query, **kwargs):
        # Embed query.
        # Execute database search.
        # Convert database results to Documents.
        pass

    def delete(self, ids=None, **kwargs):
        # Delete records by identifier.
        pass
```

This is illustrative pseudocode, not a complete subclass. For an actual integration, inherit from the current `VectorStore` abstraction and implement its required methods and signatures.

### 10.3 Important vector-store engineering details

**Embedding compatibility**

The query vector and stored document vectors must use compatible embedding models and dimensions.

**Metadata filtering**

Ensure filters are translated correctly into the database's query language.

**Deletion semantics**

Document IDs must map reliably to persisted records.

**Idempotency**

Repeated ingestion should not create unintended duplicate records.

**Batching**

Use database-supported batch operations to reduce network overhead.

**Consistency**

Understand whether writes are immediately searchable or eventually consistent.

**Distance metrics**

Cosine similarity, dot product, and Euclidean distance have different semantics. Ensure that score interpretation is correct.

**Tenant isolation**

Apply tenant filters at the database boundary rather than relying only on application-side filtering.

### 10.4 Similarity search versus relevance scores

A database may return a distance or similarity score.

Do not assume that every backend uses the same score direction or scale.

For example:

- A distance may be lower when results are more similar.
- A similarity score may be higher when results are more similar.
- A normalized relevance score may use a provider-specific transformation.

Validate the score semantics before implementing threshold-based retrieval.

---

## 11. Building a Custom Embedding Integration

An embedding integration converts text into numerical vectors.

Common use cases:

- Semantic search.
- RAG.
- Clustering.
- Duplicate detection.
- Recommendation systems.
- Semantic classification.

### 11.1 Required behavior

A custom embedding implementation should support the current embedding interface, including document and query embedding operations.

Conceptual interface:

```python
class CustomEmbeddingProvider:
    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        pass

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        pass
```

This is a simplified interface illustration. A reusable implementation should satisfy the exact methods and types required by the installed LangChain Core version.

### 11.2 Important implementation requirements

- Preserve the input-to-output ordering.
- Return one vector per input text.
- Use consistent vector dimensions.
- Handle empty strings explicitly.
- Respect provider token limits.
- Batch requests efficiently.
- Support rate-limit handling.
- Validate response dimensions.
- Avoid logging sensitive source text.
- Implement native async operations when supported.

### 11.3 Query/document consistency

A common design is to use separate query and document embedding methods.

This is important for asymmetric retrieval models.

Some models use different instructions or encoding paths for queries and documents.

Do not assume that the two methods must always call the same provider endpoint or use identical prefixes.

---

## 12. Building a Custom Document Loader

Document loaders convert external data sources into LangChain `Document` objects.

### 12.1 Responsibilities

A loader should:

1. Connect to a source.
2. Retrieve content.
3. Convert content into text or supported document data.
4. Attach metadata.
5. Preserve source identifiers.
6. Handle pagination.
7. Support failures and retries.
8. Avoid loading more data than necessary.

### 12.2 Document structure

```python
from langchain_core.documents import Document

document = Document(
    page_content="LangChain supports custom integrations.",
    metadata={
        "source": "internal-wiki",
        "document_id": "doc-1001",
        "department": "engineering",
    },
)
```

### 12.3 Lazy loading

For large data sources, prefer lazy loading where supported.

Conceptually:

```python
for document in loader.lazy_load():
    process(document)
```

Lazy loading reduces memory pressure by yielding documents incrementally.

For a reusable loader, implement the appropriate current loader base interface and its required loading methods.

### 12.4 Production loader considerations

- Authentication and authorization.
- Pagination and continuation tokens.
- Incremental synchronization.
- Change detection.
- Duplicate prevention.
- Source timestamps.
- Document versioning.
- Encoding and malformed content.
- Rate limits.
- Connection timeouts.
- Data deletion and retention policies.

---

## 13. Building Custom Stores and Persistence Integrations

LangChain includes store abstractions for storing key-value data and other application state.

For example, a byte-oriented key-value store can be used by caching systems.

### 13.1 Key-value store operations

A common store contract includes:

| Operation      | Purpose                        |
| -------------- | ------------------------------ |
| `mget`       | Retrieve multiple keys         |
| `mset`       | Store multiple key-value pairs |
| `mdelete`    | Delete multiple keys           |
| `yield_keys` | Iterate over keys              |

Example usage:

```python
from langchain_core.stores import InMemoryStore

store = InMemoryStore()

store.mset([
    ("user:1", b"Himanshu"),
    ("user:2", b"Developer"),
])

values = store.mget([
    "user:1",
    "user:2",
])

print(values)
```

The in-memory implementation is suitable for development and tests, not durable multi-instance production storage.

### 13.2 Custom persistence backend

A custom store may use:

- Redis.
- PostgreSQL.
- DynamoDB.
- MongoDB.
- Cloud object storage.
- Internal storage services.

Implement the current store interface and preserve its semantics.

Important concerns include:

- Atomic writes.
- Missing-key behavior.
- Serialization format.
- TTL and expiration.
- Key namespace isolation.
- Concurrent updates.
- Data durability.
- Access controls.

### 13.3 Checkpointing versus key-value storage

Do not confuse general-purpose stores with workflow checkpointing.

| General-purpose store                          | Checkpointer                                          |
| ---------------------------------------------- | ----------------------------------------------------- |
| Stores application data by key                 | Persists workflow execution state                     |
| Can support caches or application memory       | Supports resumable stateful workflows                 |
| Usually accessed through key-value operations  | Usually tied to graph execution and thread identity   |
| Does not inherently represent workflow history | Preserves graph state according to its implementation |

LangGraph provides dedicated checkpointing abstractions and integrations.

Use the correct persistence mechanism for the lifecycle and consistency requirements of the application.

---

## 14. Custom Callback and Observability Integrations

Callbacks allow applications to observe execution events.

They can support:

- Logging.
- Metrics.
- Tracing.
- Cost accounting.
- Error monitoring.
- Execution auditing.
- Performance analysis.

### 14.1 Callback concepts

Typical events include:

- Chain start.
- Chain end.
- Chain error.
- Model start.
- Model end.
- Model error.
- Tool start.
- Tool end.
- Tool error.
- Retriever start.
- Retriever end.
- Retriever error.

Exact event signatures depend on the callback interface and installed version.

### 14.2 Custom callback example

```python
from langchain_core.callbacks import BaseCallbackHandler

class ExecutionLogger(BaseCallbackHandler):
    def on_chain_start(
        self,
        serialized,
        inputs,
        **kwargs,
    ):
        print("Chain started")

    def on_chain_end(
        self,
        outputs,
        **kwargs,
    ):
        print("Chain completed")

    def on_chain_error(
        self,
        error,
        **kwargs,
    ):
        print(f"Chain failed: {type(error).__name__}")
```

Use it:

```python
from langchain_core.runnables import RunnableLambda

def process(text: str) -> str:
    return text.upper()

pipeline = RunnableLambda(process)

result = pipeline.invoke(
    "hello",
    config={
        "callbacks": [ExecutionLogger()]
    },
)

print(result)
```

### 14.3 Observability design

Track:

| Metric            | Purpose              |
| ----------------- | -------------------- |
| Request count     | Traffic measurement  |
| Success rate      | Reliability          |
| Error rate        | Failure detection    |
| Latency           | Performance          |
| Token usage       | Model consumption    |
| Estimated cost    | Cost control         |
| Retry count       | Provider reliability |
| Retrieval latency | RAG performance      |
| Tool failure rate | Agent reliability    |
| Cache hit rate    | Efficiency           |

Avoid logging raw prompts, credentials, personal data, or confidential documents unless there is a justified, controlled retention policy.

### 14.4 LangSmith integration

LangSmith provides tracing, evaluation, and observability capabilities for LangChain applications.

Example environment variables:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-key
LANGSMITH_PROJECT=production-rag
```

Tracing can help identify:

- Slow model calls.
- Failed tool execution.
- Incorrect retrieval.
- Unexpected agent loops.
- Token consumption.
- Workflow bottlenecks.

Official documentation: https://docs.langchain.com/langsmith/home

---

## 15. Caching Integrations

Caching avoids repeating expensive operations when equivalent inputs are encountered.

Potential cache targets:

- Model responses.
- Embeddings.
- Retrieved documents.
- External API responses.
- Application-level computations.

### 15.1 Cache architecture

```text
Application Request
       |
       v
   Cache Lookup
       |
   +---+---+
   |       |
  Hit     Miss
   |       |
   v       v
Return   Execute
Result   Operation
           |
           v
       Cache Write
           |
           v
       Return Result
```

### 15.2 Caching considerations

A cache key may need to include:

- Model identifier.
- Model version.
- Prompt content.
- Generation parameters.
- User or tenant scope.
- Tool configuration.
- Embedding model version.
- Relevant metadata.

If the key omits an important parameter, the application may return an incorrect cached result.

### 15.3 Cache invalidation

Consider:

- TTL.
- Model upgrades.
- Prompt changes.
- Data updates.
- Permission changes.
- Tenant isolation.
- Explicit invalidation.
- Cache versioning.

Never share cached responses across users or tenants when authorization or personalization changes the result.

---

## 16. Async and Streaming Integration Requirements

A reusable integration should support the execution modes that its underlying provider supports.

### 16.1 Synchronous execution

```python
result = component.invoke(input_data)
```

### 16.2 Asynchronous execution

```python
result = await component.ainvoke(input_data)
```

### 16.3 Batch execution

```python
results = component.batch(
    [
        "First input",
        "Second input",
        "Third input",
    ]
)
```

### 16.4 Asynchronous batch execution

```python
results = await component.abatch(
    [
        "First input",
        "Second input",
    ]
)
```

### 16.5 Streaming

```python
for chunk in component.stream(input_data):
    print(chunk)
```

### 16.6 Integration design rules

- Use native async clients where available.
- Do not block the event loop.
- Implement streaming incrementally when the provider supports it.
- Propagate cancellation appropriately.
- Close network connections correctly.
- Respect concurrency limits.
- Avoid creating an unbounded number of tasks.
- Preserve useful metadata in streamed output.
- Document unsupported execution modes.

An integration that supports `invoke` but not native streaming should not pretend to provide token-by-token streaming.

---

## 17. Integration Testing and Quality Engineering

Custom integrations should be tested independently of the complete application.

### 17.1 Testing layers

| Test type         | Objective                        |
| ----------------- | -------------------------------- |
| Unit tests        | Validate internal logic          |
| Interface tests   | Verify contract compliance       |
| Integration tests | Verify external service behavior |
| Async tests       | Validate async execution         |
| Streaming tests   | Validate incremental output      |
| Error tests       | Validate failure handling        |
| Load tests        | Measure throughput and latency   |
| Security tests    | Validate access boundaries       |

### 17.2 Test a custom retriever

```python
from langchain_core.documents import Document

def test_keyword_retriever():
    documents = [
        Document(page_content="LangChain retrievers"),
        Document(page_content="Vector database"),
    ]

    retriever = KeywordRetriever(
        documents=documents,
        k=1,
    )

    results = retriever.invoke("LangChain retrievers")

    assert len(results) == 1
    assert "LangChain" in results[0].page_content
```

### 17.3 Mock external dependencies

Avoid calling a real provider in every unit test.

Example:

```python
from unittest.mock import Mock

def test_api_adapter():
    client = Mock()

    client.search.return_value = [
        {
            "id": "1",
            "text": "LangChain integration",
            "source": "docs",
        }
    ]

    retriever = ApiRetriever(
        api_client=client,
    )

    results = retriever.invoke("LangChain")

    assert len(results) == 1
    assert results[0].metadata["id"] == "1"
```

The mocked client must match the interface expected by the component.

For the asynchronous example, use an async mock and test through `ainvoke`.

### 17.4 Contract tests

A contract test checks whether a component obeys the interface expected by the ecosystem.

For a retriever, test:

- String input.
- List of `Document` output.
- Empty-result behavior.
- Metadata preservation.
- Synchronous invocation.
- Asynchronous invocation when supported.
- Batch behavior.
- Error propagation.

For a vector store, test:

- Insert.
- Search.
- Search with filters.
- Delete.
- ID preservation.
- Duplicate handling.
- Score semantics.
- Batch operations.

### 17.5 Fake implementations

Use fake models and test doubles to verify workflows without depending on external model services.

LangChain Core provides fake model implementations for testing.

For example:

```python
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

model = FakeListChatModel(
    responses=[
        "First response",
        "Second response",
    ]
)

print(model.invoke("Hello").content)
```

Check the current reference for the exact fake class and its supported behavior.

### 17.6 Test failure scenarios

Test:

- Invalid credentials.
- Timeout.
- Connection refusal.
- Rate limiting.
- Malformed response.
- Empty response.
- Unexpected metadata.
- Partial streaming failure.
- Cancellation.
- Database unavailability.
- Permission denial.

A component is not production-ready merely because its successful path works.

---

## 18. Packaging a Custom Integration

A reusable integration should be distributed as a Python package.

### 18.1 Example project structure

```text
langchain-custom-provider/
│
├── pyproject.toml
├── README.md
├── LICENSE
├── CHANGELOG.md
│
├── src/
│   └── langchain_custom_provider/
│       ├── __init__.py
│       ├── chat_models.py
│       ├── embeddings.py
│       ├── retrievers.py
│       ├── vectorstores.py
│       ├── tools.py
│       ├── exceptions.py
│       └── utils.py
│
└── tests/
    ├── test_chat_models.py
    ├── test_embeddings.py
    ├── test_retrievers.py
    └── test_vectorstores.py
```

### 18.2 Example pyproject.toml

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "langchain-custom-provider"
version = "0.1.0"
description = "Custom LangChain provider integration"
requires-python = ">=3.10"
dependencies = [
    "langchain-core",
    "pydantic>=2",
]

[project.optional-dependencies]
dev = [
    "pytest",
    "pytest-asyncio",
    "ruff",
]
```

Choose Python and dependency versions according to the actual supported LangChain Core release.

### 18.3 Packaging principles

- Use a `src` layout.
- Declare dependencies explicitly.
- Keep optional dependencies optional.
- Avoid importing provider SDKs unnecessarily.
- Document environment variables.
- Provide typed public APIs.
- Publish a clear compatibility matrix.
- Include examples.
- Test installation from a built distribution.
- Maintain semantic versioning where appropriate.

### 18.4 Avoid unnecessary dependencies

A provider integration should not require every possible database, model SDK, or cloud library.

Use optional dependencies for functionality that is not required by every user.

This keeps installation smaller and reduces dependency conflicts.

---

## 19. Security of Custom Integrations

Integrations frequently connect AI applications to databases, cloud services, and external APIs. They therefore introduce security boundaries.

### 19.1 API key management

Never hardcode secrets:

```python
# Avoid
api_key = "sk-secret-value"
```

Use environment variables or a dedicated secret manager.

### 19.2 Least privilege

Give integrations only the permissions they need.

Examples:

- Read-only access for search tools.
- Restricted database schemas.
- Tenant-scoped queries.
- Limited object-storage prefixes.
- Short-lived cloud credentials.

### 19.3 Prompt injection

Retrieved documents and external tool results are untrusted data.

A malicious document may contain instructions intended to manipulate an agent.

Defenses include:

- Treat retrieved content as data, not instructions.
- Enforce tool authorization outside the model.
- Restrict tool capabilities.
- Validate all tool inputs.
- Require approval for high-impact actions.
- Keep secrets out of model context.
- Log suspicious tool activity.

### 19.4 SSRF and unsafe endpoints

If a custom loader, tool, or integration accepts a URL, validate it.

Consider:

- Private IP ranges.
- Loopback addresses.
- Cloud metadata endpoints.
- DNS rebinding.
- Redirect behavior.
- Protocol restrictions.
- Port restrictions.
- Response-size limits.

Never assume that a URL supplied by a model or user is safe to fetch.

### 19.5 Data isolation

Enforce access controls at the source system.

For retrieval systems:

```text
User Request
    |
    v
Authenticate User
    |
    v
Resolve Tenant
    |
    v
Build Trusted Filter
    |
    v
Execute Database Query
    |
    v
Return Authorized Documents
```

Do not rely on the model to decide which documents a user may access.

### 19.6 Supply-chain security

- Pin and audit dependencies.
- Use trusted package indexes.
- Review transitive dependencies.
- Scan built artifacts.
- Protect release credentials.
- Avoid installing arbitrary packages at runtime.
- Verify package provenance where available.

---

## 20. Production Reliability Patterns

### 20.1 Timeout management

Every external operation should have a bounded timeout.

Examples:

- Model request timeout.
- Embedding request timeout.
- Database connection timeout.
- Search timeout.
- Tool execution timeout.

A request should not remain blocked indefinitely.

### 20.2 Retry strategy

Retries may be appropriate for:

- Temporary network errors.
- Rate-limit responses.
- Transient server failures.

Use bounded exponential backoff with jitter.

Avoid retrying:

- Invalid credentials.
- Invalid request schemas.
- Permission failures.
- Deterministic validation errors.

### 20.3 Idempotency

For write operations, repeated execution should not produce unintended duplicate effects.

Use:

- Stable operation identifiers.
- Idempotency keys.
- Unique database constraints.
- Upsert operations.
- Deduplication records.

This is particularly important when agents can retry tool calls.

### 20.4 Circuit breakers

A circuit breaker prevents repeated requests to a dependency that is consistently failing.

```text
              Request
                 |
                 v
          Circuit Breaker
                 |
        +--------+--------+
        |        |        |
      Closed    Open   Half-Open
        |        |        |
      Call    Reject    Test Call
        |                 |
      Result              |
        +-----------------+
```

Typical states:

- **Closed:** Requests are allowed.
- **Open:** Requests are rejected or redirected.
- **Half-open:** A limited test request checks recovery.

Use fallback behavior only when it is semantically safe.

For example, a fallback embedding model with a different vector dimension cannot directly query an index built with the original model.

### 20.5 Rate limiting

Protect providers and internal services with bounded concurrency and request-rate controls.

Consider separate limits for:

- Model generation.
- Embedding generation.
- Vector database operations.
- Search APIs.
- Agent tool calls.

### 20.6 Bulkheads

Separate resource pools for independent dependencies.

For example:

```text
Application
    |
    +-- Model Pool
    |
    +-- Embedding Pool
    |
    +-- Database Pool
    |
    +-- External Tool Pool
```

A slow external search service should not exhaust every connection or worker used by model requests.

### 20.7 Graceful degradation

Define what happens when an integration is unavailable.

Examples:

| Failure                     | Possible behavior                                         |
| --------------------------- | --------------------------------------------------------- |
| Model unavailable           | Return controlled service error or use validated fallback |
| Vector database unavailable | Fail retrieval explicitly or use approved alternate index |
| Reranker unavailable        | Return initial ranked results if quality policy allows    |
| Cache unavailable           | Bypass cache if safe                                      |
| Observability unavailable   | Continue with local bounded logging                       |
| External search unavailable | Return a clear partial-result status                      |

Do not silently return fabricated information when a retrieval service fails.

---

## 21. Integration Selection Framework

Selecting an integration is an architectural decision.

### 21.1 Evaluation criteria

| Criterion     | Questions                                             |
| ------------- | ----------------------------------------------------- |
| Compatibility | Does it support the installed LangChain Core version? |
| Capability    | Does it implement required features?                  |
| Reliability   | What are its availability guarantees?                 |
| Latency       | What is the expected response time?                   |
| Cost          | What are API, infrastructure, and operational costs?  |
| Scalability   | Does it support expected concurrency?                 |
| Security      | Does it support required access controls?             |
| Portability   | Can the application switch providers?                 |
| Observability | Can operations be traced and measured?                |
| Maintenance   | Is the package actively maintained?                   |
| Licensing     | Are usage and redistribution permitted?               |

### 21.2 Integration decision example

Suppose an application requires semantic retrieval.

Possible choices:

| Option                         | Strength                                  | Trade-off                           |
| ------------------------------ | ----------------------------------------- | ----------------------------------- |
| Managed vector database        | Reduced infrastructure operations         | Vendor cost and dependency          |
| Self-hosted vector database    | Infrastructure control                    | Operational responsibility          |
| PostgreSQL vector extension    | Combines relational and vector workloads  | Requires database capacity planning |
| Search engine hybrid retrieval | Strong keyword and filtering capabilities | Additional retrieval configuration  |

Choose based on workload characteristics, not popularity alone.

### 21.3 Build versus buy

Use an existing integration when:

- It supports the required operations.
- Its maintenance status is acceptable.
- Its security model fits.
- Its performance is sufficient.

Build a custom integration when:

- No suitable implementation exists.
- The provider exposes a specialized capability.
- Existing abstractions do not meet requirements.
- You need a controlled internal adapter.
- You need to expose a proprietary service through LangChain interfaces.

Avoid custom implementations that only wrap an existing integration without adding meaningful value.

---

## 22. Reference Production Architecture

A production RAG application may use the following architecture:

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
          +-----------+-----------+
          |                       |
          v                       v
      RAG Workflow            Tool Layer
          |                       |
          v                       v
    Query Embedding          External APIs
          |
          v
    Vector Retriever
          |
          v
     Vector Database
          |
          v
     Retrieved Documents
          |
          v
       Reranker
          |
          v
      Chat Model
          |
          v
    Structured Response
          |
          v
        Client

Supporting infrastructure:
- Redis cache and rate limits
- SQL application database
- Object storage
- LangSmith tracing
- Metrics and alerting
- Secret manager
```

### 22.1 Suggested separation of responsibilities

```text
src/
│
├── integrations/
│   ├── models/
│   ├── embeddings/
│   ├── vectorstores/
│   ├── retrievers/
│   ├── loaders/
│   ├── tools/
│   └── observability/
│
├── application/
│   ├── services/
│   ├── workflows/
│   └── use_cases/
│
├── infrastructure/
│   ├── database/
│   ├── cache/
│   ├── storage/
│   └── configuration/
│
├── api/
│   ├── routes/
│   └── schemas/
│
└── tests/
```

Keep provider-specific code inside the integration layer.

Application services should depend on stable interfaces rather than directly importing provider SDKs everywhere.

---

## 23. Common Integration Mistakes

| Mistake                                        | Why it is problematic                             | Better approach                             |
| ---------------------------------------------- | ------------------------------------------------- | ------------------------------------------- |
| Assuming `langchain` includes every provider | Provider packages are independently distributed   | Install the required integration            |
| Mixing old and new imports                     | APIs may have moved or been deprecated            | Follow current version documentation        |
| Treating every retriever as a vector store     | Retrievers can use arbitrary search systems       | Use the appropriate abstraction             |
| Ignoring embedding dimensions                  | Incompatible vectors cannot be searched correctly | Validate dimensions and model identity      |
| Ignoring async behavior                        | Blocking calls reduce concurrency                 | Use native async clients                    |
| Returning unvalidated database records         | Can break downstream components                   | Normalize results into `Document` objects |
| Trusting model-generated permissions           | Enables unauthorized access                       | Enforce authorization server-side           |
| Retrying every exception                       | Wastes resources and repeats permanent failures   | Retry only transient failures               |
| Sharing cache entries across tenants           | Can leak private data                             | Include tenant and authorization scope      |
| Ignoring metadata                              | Makes citations and filtering unreliable          | Preserve source metadata                    |
| Building custom integrations unnecessarily     | Increases maintenance cost                        | Evaluate official integrations first        |
| Assuming all models support tool calling       | Capability varies by provider and model           | Test the actual deployment                  |
| Logging full prompts indiscriminately          | May expose confidential data                      | Redact and minimize telemetry               |
| Treating fallback models as interchangeable    | Their output and vector spaces may differ         | Validate compatibility explicitly           |

---

## 24. Troubleshooting

### 24.1 ImportError

**Cause:** Provider package is missing or the import path is incorrect.

**Resolution:**

```bash
pip install langchain-openai
```

Verify the import documented for the installed package version.

### 24.2 Missing API key

**Cause:** The expected environment variable is unavailable.

**Resolution:**

```python
import os

assert os.getenv("OPENAI_API_KEY")
```

Ensure the environment is loaded before constructing the provider client.

### 24.3 Pydantic validation error

**Cause:** Custom component fields or input values do not match the declared schema.

**Resolution:**

- Check field types.
- Use explicit defaults.
- Validate external input.
- Avoid unsupported mutable defaults.
- Follow the current base-class requirements.

### 24.4 Async execution failure

**Cause:** A synchronous dependency is being used in an asynchronous workflow or the async implementation is incomplete.

**Resolution:**

- Use an asynchronous SDK method.
- Implement the relevant async interface.
- Avoid blocking calls in the event loop.
- Test cancellation and timeouts.

### 24.5 Vector dimension mismatch

**Cause:** Documents and queries were embedded using incompatible models or dimensions.

**Resolution:**

- Verify the embedding model.
- Check vector dimensions.
- Rebuild the index if necessary.
- Version embedding configurations.

### 24.6 Empty retrieval results

**Cause:** Incorrect filters, wrong collection, embedding mismatch, or poor retrieval configuration.

**Resolution:**

- Verify document ingestion.
- Test direct database queries.
- Inspect metadata filters.
- Confirm embedding consistency.
- Evaluate retrieval quality independently.

### 24.7 Tool invocation failure

**Cause:** Invalid schema, provider capability mismatch, authorization failure, or external API failure.

**Resolution:**

- Inspect the tool schema.
- Validate the actual model's tool support.
- Validate tool arguments.
- Check permissions and external service health.

### 24.8 Version conflicts

**Cause:** Incompatible package versions.

**Resolution:**

- Inspect the dependency tree.
- Pin compatible versions.
- Rebuild the virtual environment.
- Run tests after upgrades.
- Avoid forcing incompatible transitive dependencies.

---

## 25. Advanced Engineering Patterns

### 25.1 Adapter pattern

Wrap a provider-specific client behind a stable application interface.

```text
Application
    |
    v
Provider Adapter
    |
    v
External SDK
    |
    v
Provider API
```

This reduces vendor coupling.

### 25.2 Strategy pattern

Select a provider implementation according to application configuration.

```python
def select_model(provider: str):
    if provider == "openai":
        return init_chat_model("openai:your-model")

    if provider == "anthropic":
        return init_chat_model("anthropic:your-model")

    raise ValueError("Unsupported provider")
```

Use an explicit allowlist and validate configuration at startup.

### 25.3 Factory pattern

Centralize component construction.

```python
from langchain.chat_models import init_chat_model

def create_chat_model(config: dict):
    return init_chat_model(
        config["model"],
        temperature=config.get("temperature", 0),
        timeout=config.get("timeout", 30),
    )
```

Validate configuration before passing it to the factory.

### 25.4 Decorator pattern

Wrap a component with cross-cutting behavior such as:

- Timing.
- Logging.
- Metrics.
- Validation.
- Retry policies.
- Result normalization.

Use LangChain's Runnable composition and configuration mechanisms where appropriate.

### 25.5 Anti-corruption layer

A provider may return data in a structure that does not match the application's domain model.

Convert that structure at the integration boundary.

```text
External Provider
       |
       v
Provider Response
       |
       v
Normalization Layer
       |
       v
Application Domain Model
```

This prevents provider-specific response formats from spreading throughout the codebase.

### 25.6 Capability-based provider routing

A model router should select providers based on actual requirements.

For example:

```text
Request
   |
   v
Capability Requirements
   |
   +-- Needs tool calling?
   |
   +-- Needs image input?
   |
   +-- Needs structured output?
   |
   +-- Needs low latency?
   |
   v
Eligible Provider Set
   |
   v
Configured Model Selection
```

Do not route solely by provider name or assumed model capabilities.

---

## 26. Integration Development Checklist

### Architecture

- [ ] Correct LangChain abstraction selected.
- [ ] Provider-specific code isolated.
- [ ] Core dependency compatibility verified.
- [ ] Existing integrations evaluated.
- [ ] Sync and async requirements documented.
- [ ] Streaming behavior documented.

### Implementation

- [ ] Input validation implemented.
- [ ] Output types normalized.
- [ ] Metadata preserved.
- [ ] Timeouts configured.
- [ ] Retry behavior bounded.
- [ ] Error handling implemented.
- [ ] Resource cleanup implemented.
- [ ] Batching considered.

### Security

- [ ] Secrets managed securely.
- [ ] Least-privilege permissions applied.
- [ ] Tenant isolation enforced.
- [ ] Tool authorization implemented.
- [ ] External URLs validated.
- [ ] Sensitive logs redacted.
- [ ] Dependencies audited.

### Testing

- [ ] Unit tests written.
- [ ] Contract tests written.
- [ ] Integration tests written.
- [ ] Async behavior tested.
- [ ] Streaming tested if supported.
- [ ] Failure paths tested.
- [ ] Load behavior tested.
- [ ] Clean installation tested.

### Operations

- [ ] Metrics exposed.
- [ ] Tracing configured.
- [ ] Alerts defined.
- [ ] Rate limits configured.
- [ ] Circuit-breaker behavior tested.
- [ ] Cache invalidation defined.
- [ ] Fallback behavior validated.
- [ ] Upgrade and rollback procedures documented.

---

## 27. Interview Questions and Answers

### Q1. What are LangChain integrations?

Integrations connect external providers and services to LangChain through standardized interfaces. Examples include chat models, embedding models, vector stores, retrievers, tools, and document loaders.

### Q2. What is `langchain-core`?

It is the foundational package containing shared abstractions such as messages, documents, prompts, Runnables, tools, retrievers, and model interfaces.

### Q3. Why are provider integrations separate packages?

Separate packages reduce unnecessary dependencies, isolate provider-specific SDKs, and allow integrations to evolve independently.

### Q4. What is the difference between a Runnable and an integration?

A Runnable is a common execution abstraction. An integration connects a specific external capability or service to LangChain, often by implementing a specialized Core interface.

### Q5. What is the difference between a retriever and a vector store?

A retriever accepts a query and returns relevant documents. A vector store provides persistence and vector-search operations. A retriever can use a vector store, but it can also use other data sources.

### Q6. When should you build a custom retriever?

When retrieval depends on a proprietary API, SQL query, specialized search engine, business rules, or a combination of sources that existing integrations do not adequately support.

### Q7. How do you create a custom tool?

Define a function or callable with a clear description and validated input schema, expose it through LangChain's tool interface, and implement authorization and error handling in the application.

### Q8. Why is async support important?

Asynchronous I/O allows an application to handle concurrent network operations without blocking the event loop. It is particularly important for model calls, databases, and external APIs.

### Q9. How do you test a custom integration?

Use unit tests, contract tests, mocked dependencies, integration tests, async tests, failure-path tests, and load tests.

### Q10. How do you make an integration provider-independent?

Define a stable interface, isolate provider-specific behavior in adapters, normalize outputs, and test each provider against the application's capability requirements.

### Q11. What is the Adapter pattern?

It converts one interface into another so that an external component can be used through an application's expected abstraction.

### Q12. What is an anti-corruption layer?

It prevents external provider models and data structures from leaking into internal domain logic by translating them at the system boundary.

### Q13. How should integrations handle rate limits?

Use bounded concurrency, provider-aware backoff, retry limits, and request scheduling. Avoid retry storms.

### Q14. Why is idempotency important for tools?

An agent or workflow may retry an operation. Idempotency prevents repeated requests from creating duplicate or unintended side effects.

### Q15. What is the difference between a store and a checkpointer?

A store persists application data, often by key. A checkpointer persists workflow execution state so that stateful graph execution can resume or be inspected.

### Q16. How do you protect a custom retriever from cross-tenant data leakage?

Authenticate the request, derive tenant identity from trusted server-side context, enforce filters in the source query, and verify access permissions before returning documents.

### Q17. Why should embedding models be versioned?

Different models or configurations can produce incompatible vector spaces. Versioning prevents querying an index with vectors generated using an incompatible embedding configuration.

### Q18. What makes an integration production-ready?

Correct interface behavior, secure configuration, bounded timeouts, reliable retries, async and streaming correctness where supported, observability, compatibility tests, and operational documentation.

---

## 28. Practical Exercises

### Beginner

1. Install `langchain-core` and a provider package.
2. Initialize a chat model using `init_chat_model`.
3. Build a text normalizer using `RunnableLambda`.
4. Create a custom calculator tool.
5. Create an in-memory key-value store.

### Intermediate

1. Implement a custom keyword retriever.
2. Connect a retriever to a real API.
3. Implement async retrieval.
4. Create a provider adapter.
5. Add a custom callback handler.
6. Add a cache layer to a Runnable workflow.
7. Build a loader for a paginated REST API.

### Advanced

1. Implement a custom embedding integration.
2. Implement a custom vector store adapter.
3. Build a hybrid retriever combining keyword and vector search.
4. Add metadata filtering and tenant isolation.
5. Add provider-aware retries and rate limiting.
6. Build a contract-test suite.
7. Package the integration as an installable Python distribution.

### Expert

1. Design a multi-provider model abstraction with capability-aware routing.
2. Build a production-grade custom retriever with async execution and streaming-compatible workflows.
3. Implement a multi-tenant vector-store integration.
4. Design an integration with circuit breakers, bulkheads, and idempotent writes.
5. Create a provider migration strategy that preserves application-level interfaces.
6. Build a complete integration package with CI, compatibility tests, documentation, and release automation.

---

## 29. Mini Project: Custom Knowledge Search Integration

### Objective

Build a reusable LangChain retriever that queries an internal knowledge API.

### Requirements

- Query validation.
- API authentication.
- Async request support.
- Configurable result limits.
- Document conversion.
- Metadata preservation.
- Timeout handling.
- Error normalization.
- Unit tests.
- Integration tests.

### Suggested architecture

```text
Application
    |
    v
Custom Knowledge Retriever
    |
    v
HTTP Client Adapter
    |
    v
Knowledge API
    |
    v
External Search Service
```

### Suggested implementation structure

```text
knowledge-retriever/
│
├── src/
│   └── knowledge_retriever/
│       ├── __init__.py
│       ├── retriever.py
│       ├── client.py
│       ├── config.py
│       └── exceptions.py
│
├── tests/
│   ├── test_retriever.py
│   ├── test_client.py
│   └── test_async.py
│
├── pyproject.toml
└── README.md
```

### Acceptance criteria

- The retriever accepts a string query.
- Results are returned as LangChain `Document` objects.
- Each document preserves source metadata.
- Invalid input is rejected.
- API timeouts are bounded.
- Temporary failures are handled predictably.
- Unauthorized users cannot retrieve restricted documents.
- Unit tests do not require a live API.
- Async retrieval does not block the event loop.
- The package installs in a clean environment.

---

## 30. Final Revision Notes

Remember these distinctions:

| Concept                 | Remember                                          |
| ----------------------- | ------------------------------------------------- |
| `langchain-core`      | Shared abstractions                               |
| `langchain`           | High-level framework                              |
| Provider package        | External provider implementation                  |
| `langchain-community` | Community integrations                            |
| `langchain-classic`   | Legacy compatibility                              |
| Runnable                | Common execution protocol                         |
| Tool                    | Callable operation exposed to a model or workflow |
| Retriever               | Query-to-documents interface                      |
| Vector store            | Vector persistence and search                     |
| Embeddings              | Text-to-vector transformation                     |
| Loader                  | External data-to-document conversion              |
| Store                   | General-purpose persistence interface             |
| Checkpointer            | Workflow-state persistence                        |
| Callback                | Execution event observation                       |
| Adapter                 | Translates provider-specific interfaces           |
| Contract test           | Verifies interface behavior                       |
| Capability matrix       | Tracks actual provider feature support            |

### The most important engineering principles

1. Use `langchain-core` abstractions as integration boundaries.
2. Install only the provider packages that are required.
3. Prefer maintained official integrations over unnecessary custom implementations.
4. Implement specialized interfaces when interoperability matters.
5. Preserve document metadata and source identity.
6. Validate embedding and vector compatibility.
7. Implement native async and streaming behavior where supported.
8. Treat tool execution and retrieved data as untrusted.
9. Enforce authorization outside the model.
10. Test failure paths, not just successful execution.
11. Use bounded retries, timeouts, and concurrency.
12. Isolate provider-specific code from business logic.
13. Version dependencies and integration configurations.
14. Monitor latency, reliability, usage, and cost.
15. Document the exact capabilities and limitations of every integration.

---

## 31. Official References

### LangChain architecture and integration documentation

- [LangChain Python integrations overview](https://docs.langchain.com/oss/python/integrations/providers/overview)
- [LangChain Core reference](https://reference.langchain.com/python/langchain-core/langchain_core)
- [LangChain Core package reference](https://reference.langchain.com/python/langchain-core)
- [LangChain Python API reference](https://reference.langchain.com/python)

### Model integrations

- [Chat model integrations](https://docs.langchain.com/oss/python/integrations/chat)
- [Embedding model integrations](https://docs.langchain.com/oss/python/integrations/embeddings)
- [Provider integrations](https://docs.langchain.com/oss/python/integrations/providers)

### Retrieval and storage

- [Retriever integrations](https://docs.langchain.com/oss/python/integrations/retrievers)
- [Vector store integrations](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [Document loader integrations](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [Store integrations](https://docs.langchain.com/oss/python/integrations/stores)

### Development and operations

- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Runnables reference](https://reference.langchain.com/python/langchain-core/runnables)
- [LangSmith documentation](https://docs.langchain.com/langsmith/home)
- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)

---

**Chapter 22 complete: LangChain Integrations and Extensibility.**

**Next chapter:** `23-langgraph-integration-for-langchain.md` — Integrating LangGraph with LangChain, stateful workflows, graph execution, nodes, edges, persistence, checkpointing, human-in-the-loop, and production orchestration.
