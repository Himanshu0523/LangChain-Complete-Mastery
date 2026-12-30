# 08. Chains and Workflow Composition

## 1. Learning Objectives

After completing this chapter, you should be able to:

- Understand chains and workflow composition in LangChain.
- Distinguish a chain from an individual Runnable.
- Design sequential, parallel, conditional, and multi-stage workflows.
- Compose prompts, models, retrievers, tools, and output parsers.
- Preserve and transform intermediate data between workflow stages.
- Build branching, fan-out, fan-in, and map-reduce workflows.
- Implement document-processing and question-answering pipelines.
- Design reusable workflow components.
- Handle failures, validation, retries, and fallbacks.
- Understand when to use LCEL and when to use LangGraph.
- Design workflows for reliability, scalability, and production deployment.

---

# PART 1 — CHAIN FUNDAMENTALS

## 2. What Is a Chain?

A **chain** is a workflow created by connecting multiple processing components so that the output of one component becomes the input of another.

A chain can contain:

- Prompt templates.
- Language models.
- Chat models.
- Output parsers.
- Retrievers.
- Document transformations.
- Python functions.
- Validation components.
- Other Runnable workflows.

A chain represents a larger unit of work built from smaller components.

### 2.1 Basic Architecture

```text
                Input
                  |
                  v
          +---------------+
          |  Component A  |
          +---------------+
                  |
                  v
          +---------------+
          |  Component B  |
          +---------------+
                  |
                  v
          +---------------+
          |  Component C  |
          +---------------+
                  |
                  v
                Output
```

Example:

```text
User Question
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
Final Answer
```

### 2.2 Chain vs Runnable

A Runnable is the standardized execution abstraction. A chain is a composition of processing components that forms a workflow.

| Runnable                      | Chain                                    |
| ----------------------------- | ---------------------------------------- |
| Represents an execution unit  | Represents a composed workflow           |
| Can perform one operation     | Usually contains multiple operations     |
| Can be used independently     | Connects components to accomplish a task |
| Provides execution interfaces | Uses Runnable composition                |
| Can be a component of a chain | Is commonly itself a Runnable            |

In modern LangChain, a chain built using LCEL is generally a Runnable composition.

### 2.3 Modern Chain Architecture

Modern LangChain encourages composing Runnables rather than relying on older specialized chain classes for every workflow.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "Workflow composition"
})

print(result)
```

The workflow is composed from three independent components:

1. Prompt construction.
2. Model execution.
3. Output conversion.

### 2.4 Why Chains Are Important

Without workflow composition, an application must manually manage every intermediate operation.

For example:

```python
formatted_prompt = prompt.invoke(input_data)

model_response = model.invoke(formatted_prompt)

final_answer = parser.invoke(model_response)
```

A composed workflow makes the dependency explicit:

```python
chain = prompt | model | parser

final_answer = chain.invoke(input_data)
```

Benefits:

- Reusable components.
- Clear data flow.
- Easier testing.
- Consistent execution.
- Better observability.
- Simpler orchestration.
- Easier integration with other Runnables.

---

# PART 2 — WORKFLOW DESIGN FUNDAMENTALS

## 3. Understanding Workflow Composition

Workflow composition means combining individual processing units into a larger system.

A workflow can be:

- Sequential.
- Parallel.
- Conditional.
- Iterative.
- Hierarchical.
- Map-reduce.
- Retrieval-based.
- Multi-stage.

The correct design depends on the dependencies between tasks.

### 3.1 Sequential Workflow

Each stage depends on the previous stage.

```text
Input
  |
  v
Stage A
  |
  v
Stage B
  |
  v
Stage C
  |
  v
Output
```

Example:

```text
Document
   |
   v
Extract Text
   |
   v
Normalize Text
   |
   v
Generate Summary
   |
   v
Validate Summary
   |
   v
Final Result
```

Use sequential composition when the next operation needs the previous operation's result.

### 3.2 Parallel Workflow

Independent tasks receive the same input and execute concurrently.

```text
                  Input
                    |
                    v
              Parallel Stage
              /      |      \
             v       v       v
          Task A  Task B  Task C
             \       |       /
              \      |      /
               v     v     v
                 Combine
                    |
                    v
                  Output
```

Example:

```text
Customer Feedback
        |
        v
  Parallel Analysis
    /      |       \
   v       v        v
Sentiment Topics  Classification
    \      |       /
     \     |      /
      v    v     v
       Combined Report
```

Use parallel execution when tasks are independent and do not require one another's outputs.

### 3.3 Conditional Workflow

The next stage depends on a condition.

```text
             Input
               |
               v
          Evaluate Rule
               |
        +------+------+
        |             |
      Match        No Match
        |             |
        v             v
     Branch A       Branch B
        |             |
        +------+------+
               |
               v
             Output
```

Example:

```text
User Question
      |
      v
Question Classifier
      |
      +---- Technical ----> Technical Workflow
      |
      +---- Billing ------> Billing Workflow
      |
      +---- General ------> General Workflow
```

Use conditional composition when different inputs require different processing strategies.

### 3.4 Hybrid Workflow

A hybrid workflow combines sequential, parallel, and conditional execution.

```text
                  Input
                    |
                    v
               Validation
                    |
                    v
              Classification
                    |
                    v
              Conditional Route
                /         \
               v           v
          Workflow A    Workflow B
               |           |
               v           v
          Parallel       Sequential
          Analysis       Processing
               \           /
                \         /
                 v       v
                  Combine
                     |
                     v
                  Response
```

Hybrid workflows are common in production AI systems.

---

# PART 3 — SEQUENTIAL CHAIN COMPOSITION

## 4. Sequential Chains

Sequential composition connects components in a fixed order.

The output of each stage becomes the input of the next stage.

### 4.1 Basic Sequential Chain

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSequence
)

def normalize(text: str) -> str:
    return text.strip().lower()

def count_words(text: str) -> int:
    return len(text.split())

def classify(count: int) -> str:
    return "long" if count > 5 else "short"

chain = RunnableSequence(
    RunnableLambda(normalize),
    RunnableLambda(count_words),
    RunnableLambda(classify)
)

result = chain.invoke("  LangChain supports workflow composition  ")

print(result)
```

Output:

```text
short
```

Equivalent composition:

```python
chain = (
    RunnableLambda(normalize)
    | RunnableLambda(count_words)
    | RunnableLambda(classify)
)
```

### 4.2 Sequential LLM Workflow

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

summary_prompt = ChatPromptTemplate.from_template(
    "Summarize the following text:\n\n{text}"
)

review_prompt = ChatPromptTemplate.from_template(
    """
    Review this summary for clarity and completeness.

    Summary:
    {summary}
    """
)

summary_chain = (
    summary_prompt
    | model
    | StrOutputParser()
)

review_chain = (
    review_prompt
    | model
    | StrOutputParser()
)

workflow = (
    {
        "summary": summary_chain
    }
    | review_chain
)

result = workflow.invoke({
    "text": "LangChain provides abstractions for connecting language models, prompts, retrievers, and other components into applications."
})
```

The first stage generates a summary. The next stage reviews that summary.

### 4.3 When to Use Sequential Chains

- Text preprocessing followed by generation.
- Document extraction followed by validation.
- Retrieval followed by answer generation.
- Classification followed by task execution.
- Summarization followed by review.
- Structured output generation followed by business validation.

### 4.4 Sequential Workflow Design Rules

1. Define the input contract for every stage.
2. Define the output contract for every stage.
3. Ensure adjacent stages have compatible data structures.
4. Preserve original input when downstream steps need it.
5. Validate important intermediate results.
6. Avoid unnecessary model calls.
7. Add observability to expensive stages.

---

# PART 4 — PARALLEL CHAIN COMPOSITION

## 5. Parallel Chains

Parallel composition executes independent branches using the same input.

LangChain's `RunnableParallel` is the standard Runnable abstraction for this pattern.

### 5.1 Basic Parallel Chain

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel
)

def count_words(text: str) -> int:
    return len(text.split())

def count_characters(text: str) -> int:
    return len(text)

def uppercase(text: str) -> str:
    return text.upper()

parallel_chain = RunnableParallel(
    word_count=RunnableLambda(count_words),
    character_count=RunnableLambda(count_characters),
    uppercase=RunnableLambda(uppercase)
)

result = parallel_chain.invoke(
    "LangChain workflow composition"
)

print(result)
```

Output:

```python
{
    "word_count": 3,
    "character_count": 31,
    "uppercase": "LANGCHAIN WORKFLOW COMPOSITION"
}
```

### 5.2 Parallel LLM Workflow

Suppose a customer-support application needs:

- Sentiment analysis.
- Topic classification.
- A short summary.
- Urgency detection.

These operations can be performed independently.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

def create_chain(instruction: str):
    prompt = ChatPromptTemplate.from_template(
        f"""
        {instruction}

        Customer message:
        {{message}}
        """
    )

    return prompt | model | StrOutputParser()


sentiment_chain = create_chain(
    "Classify the sentiment."
)

topic_chain = create_chain(
    "Identify the main topic."
)

summary_chain = create_chain(
    "Summarize the customer message in one sentence."
)

urgency_chain = create_chain(
    "Classify urgency as low, medium, or high."
)

analysis_chain = RunnableParallel(
    sentiment=sentiment_chain,
    topic=topic_chain,
    summary=summary_chain,
    urgency=urgency_chain
)

result = analysis_chain.invoke({
    "message": "I have been unable to access my account for two days."
})
```

### 5.3 Fan-Out and Fan-In

A common workflow pattern is fan-out followed by fan-in.

**Fan-out:** One input is distributed to multiple independent tasks.

**Fan-in:** Results from those tasks are combined.

```text
                Input
                  |
                  v
               Fan-Out
             /    |    \
            v     v     v
          Task A Task B Task C
            \     |     /
             \    |    /
              v   v   v
                Fan-In
                  |
                  v
                Output
```

Example:

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel
)

analysis = RunnableParallel(
    length=RunnableLambda(
        lambda text: len(text)
    ),
    words=RunnableLambda(
        lambda text: len(text.split())
    ),
    uppercase=RunnableLambda(
        lambda text: text.upper()
    )
)

def combine_results(data: dict) -> dict:
    return {
        "statistics": {
            "length": data["length"],
            "words": data["words"]
        },
        "normalized_text": data["uppercase"]
    }

workflow = (
    analysis
    | RunnableLambda(combine_results)
)

result = workflow.invoke("Parallel workflow execution")
```

### 5.4 Parallel Execution Considerations

Parallel branches are appropriate only when dependencies permit independent execution.

Consider:

- Rate limits.
- Provider concurrency.
- Memory usage.
- Timeout behavior.
- Branch failure handling.
- Output compatibility.
- Total request cost.

Parallel execution is not automatically faster if the branches compete for limited resources.

---

# PART 5 — CONDITIONAL WORKFLOW COMPOSITION

## 6. Conditional Chains

Conditional workflows choose a processing path based on input or intermediate results.

`RunnableBranch` is useful for deterministic conditional routing.

### 6.1 Basic Example

```python
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda
)

short_chain = RunnableLambda(
    lambda data: "Short text processing selected."
)

long_chain = RunnableLambda(
    lambda data: "Long text processing selected."
)

router = RunnableBranch(
    (
        lambda data: len(data["text"].split()) < 10,
        short_chain
    ),
    long_chain
)

result = router.invoke({
    "text": "LangChain supports multiple workflow patterns."
})

print(result)
```

### 6.2 Multi-Route Workflow

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

technical_chain = RunnableLambda(
    lambda data: {
        "route": "technical",
        "response": "Technical support workflow selected."
    }
)

billing_chain = RunnableLambda(
    lambda data: {
        "route": "billing",
        "response": "Billing workflow selected."
    }
)

general_chain = RunnableLambda(
    lambda data: {
        "route": "general",
        "response": "General support workflow selected."
    }
)

router = RunnableBranch(
    (
        lambda data: data["category"] == "technical",
        technical_chain
    ),
    (
        lambda data: data["category"] == "billing",
        billing_chain
    ),
    general_chain
)
```

### 6.3 Classifier-Based Routing

A model can classify a request before routing it.

```text
             User Request
                   |
                   v
              Classifier
                   |
                   v
              Route Decision
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Technical Billing  General
          |        |        |
          v        v        v
       Workflow Workflow Workflow
          |        |        |
          +--------+--------+
                   |
                   v
                Response
```

The classifier output should be validated against an allowed set of route names before routing.

For high-impact decisions, use deterministic rules or human review where appropriate rather than trusting an unvalidated model classification.

### 6.4 RunnableBranch vs RunnableLambda

| RunnableBranch                 | RunnableLambda                    |
| ------------------------------ | --------------------------------- |
| Explicit conditional routing   | General custom computation        |
| Multiple conditions            | Arbitrary Python logic            |
| First matching branch executes | Executes the wrapped function     |
| Has a default branch           | No automatic branch structure     |
| Clear for simple routing       | Useful for custom transformations |

---

# PART 6 — DATA FLOW AND INTERMEDIATE RESULTS

## 7. Preserving Data Between Workflow Stages

A major challenge in workflow composition is preserving the information needed by later stages.

In a simple sequence:

```python
chain = step_a | step_b | step_c
```

Each stage receives the previous stage's output.

If `step_a` discards the original input, `step_c` cannot access it unless it was preserved.

### 7.1 Preserve Original Input

Use `RunnablePassthrough` to retain the original mapping.

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)

workflow = RunnablePassthrough.assign(
    word_count=RunnableLambda(
        lambda data: len(data["text"].split())
    ),
    uppercase=RunnableLambda(
        lambda data: data["text"].upper()
    )
)

result = workflow.invoke({
    "text": "LangChain workflow design"
})
```

Output:

```python
{
    "text": "LangChain workflow design",
    "word_count": 3,
    "uppercase": "LANGCHAIN WORKFLOW DESIGN"
}
```

### 7.2 Build an Intermediate Data Contract

For complex workflows, define a consistent dictionary structure.

Example:

```python
workflow_input = {
    "request_id": "req-1001",
    "question": "What is RAG?",
    "user_id": "user-101",
    "metadata": {
        "language": "English"
    }
}
```

An intermediate result might contain:

```python
workflow_state = {
    "request_id": "req-1001",
    "question": "What is RAG?",
    "classification": "technical",
    "context": [],
    "answer": None,
    "status": "processing"
}
```

This is an application-level data contract. A Runnable pipeline does not automatically create or persist a shared mutable state object.

### 7.3 Use Explicit Transformation Functions

```python
from langchain_core.runnables import RunnableLambda

def prepare_input(data: dict) -> dict:
    return {
        "question": data["question"].strip(),
        "request_id": data["request_id"],
        "language": data.get("language", "English")
    }

prepare_chain = RunnableLambda(prepare_input)
```

Explicit transformations make data flow easier to understand and test.

---

# PART 7 — MULTI-STAGE WORKFLOWS

## 8. Multi-Stage Chain Architecture

A multi-stage workflow contains several logical processing phases.

Example: document intelligence.

```text
                  Document
                     |
                     v
               Input Validation
                     |
                     v
                Text Extraction
                     |
                     v
                Text Cleaning
                     |
                     v
              Content Classification
                     |
                     v
               Parallel Analysis
               /       |       \
              v        v        v
          Summary   Keywords  Entities
               \       |       /
                \      |      /
                 v     v     v
                 Result Merge
                      |
                      v
                Output Validation
                      |
                      v
                  Final Result
```

### 8.1 Design Each Stage Separately

| Stage          | Responsibility         | Output           |
| -------------- | ---------------------- | ---------------- |
| Validation     | Check input            | Valid document   |
| Extraction     | Extract text           | Raw text         |
| Cleaning       | Normalize content      | Clean text       |
| Classification | Identify document type | Category         |
| Analysis       | Extract information    | Analysis results |
| Merge          | Combine outputs        | Unified result   |
| Validation     | Check final response   | Validated result |

### 8.2 Why Separate Stages?

Separating responsibilities provides:

- Better testability.
- Easier debugging.
- Reusable components.
- Independent performance optimization.
- Clear error boundaries.
- Easier replacement of models or providers.

Avoid building one enormous function that performs every operation.

---

# PART 8 — MAP-REDUCE WORKFLOWS

## 9. Map-Reduce Pattern

Map-reduce is a workflow pattern for processing large collections of data.

It contains two major phases:

**Map:** Process individual items independently.

**Reduce:** Combine the individual results into a final result.

### 9.1 Architecture

```text
               Large Input
                    |
                    v
                 Split
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Chunk 1   Chunk 2   Chunk 3
          |         |         |
          v         v         v
        Map 1     Map 2     Map 3
          |         |         |
          +---------+---------+
                    |
                    v
                  Reduce
                    |
                    v
              Final Output
```

### 9.2 Example: Summarizing Multiple Texts

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

map_prompt = ChatPromptTemplate.from_template(
    """
    Summarize this text in three important points:

    {text}
    """
)

map_chain = map_prompt | model | StrOutputParser()

reduce_prompt = ChatPromptTemplate.from_template(
    """
    Combine the following individual summaries
    into one coherent final summary.

    Summaries:
    {summaries}
    """
)

reduce_chain = reduce_prompt | model | StrOutputParser()


def map_reduce(texts: list[str]) -> str:
    mapped_results = map_chain.batch(
        [{"text": text} for text in texts],
        config={"max_concurrency": 3}
    )

    combined_summaries = "\n\n".join(mapped_results)

    return reduce_chain.invoke({
        "summaries": combined_summaries
    })


documents = [
    "LangChain provides abstractions for working with language models.",
    "Runnables enable composition of individual processing components.",
    "Retrievers provide access to relevant documents for RAG systems."
]

final_summary = map_reduce(documents)

print(final_summary)
```

### 9.3 Map-Reduce Advantages

- Independent chunks can be processed concurrently.
- Large inputs can be handled in smaller units.
- Map operations can be reused.
- Processing can be distributed across workers in an external architecture.

### 9.4 Map-Reduce Limitations

- Chunk boundaries can remove important context.
- Independent summaries may repeat information.
- The reduce stage can still exceed context limits.
- Parallel processing increases concurrency and potentially cost.
- Intermediate outputs can lose details.

### 9.5 Hierarchical Reduction

When all mapped results cannot fit into one reduce prompt, reduce them in groups.

```text
              Chunk Summaries
                     |
                     v
               Group Summaries
                     |
                     v
             Intermediate Summaries
                     |
                     v
                Final Summary
```

A robust implementation should:

1. Estimate token counts.
2. Group summaries within a context budget.
3. Reduce each group.
4. Repeat until the result fits the final context budget.
5. Validate the final summary.

### 9.6 Map-Reduce vs Sequential Processing

| Map-Reduce                       | Sequential                             |
| -------------------------------- | -------------------------------------- |
| Processes independent items      | Processes stages in order              |
| Supports fan-out                 | Uses dependency-based progression      |
| Includes a reduction stage       | Usually returns the final stage output |
| Useful for large collections     | Useful for dependent transformations   |
| Can reduce total processing time | May accumulate stage latency           |

---

# PART 9 — ROUTER WORKFLOWS

## 10. Router Chain Pattern

A router workflow identifies the type of request and directs it to an appropriate specialized workflow.

### 10.1 Architecture

```text
                 User Query
                      |
                      v
                Request Router
                      |
           +----------+----------+
           |          |          |
           v          v          v
        Research   Coding    Customer
         Chain     Chain     Support
           |          |          |
           +----------+----------+
                      |
                      v
                   Response
```

### 10.2 Deterministic Router

```python
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda
)

research_chain = RunnableLambda(
    lambda data: f"Research request: {data['query']}"
)

coding_chain = RunnableLambda(
    lambda data: f"Coding request: {data['query']}"
)

support_chain = RunnableLambda(
    lambda data: f"Support request: {data['query']}"
)

router = RunnableBranch(
    (
        lambda data: data["category"] == "research",
        research_chain
    ),
    (
        lambda data: data["category"] == "coding",
        coding_chain
    ),
    support_chain
)

result = router.invoke({
    "category": "coding",
    "query": "Explain binary search."
})
```

### 10.3 Router Design Principles

- Keep route names explicit.
- Validate classifier outputs.
- Provide a default route.
- Keep specialized workflows independent.
- Ensure each route has a compatible response contract.
- Log route decisions.
- Avoid routing loops.
- Provide a safe failure path.

A simple router can be implemented with LCEL. A router that needs repeated decisions, state updates, or recovery may be better represented as a LangGraph workflow.

---

# PART 10 — RETRIEVAL AND QUESTION-ANSWERING CHAINS

## 11. Retrieval-Based Workflow

A retrieval-based workflow obtains relevant information before generating an answer.

This is a foundation of Retrieval-Augmented Generation (RAG).

### 11.1 Architecture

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
                Context Builder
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
                 Final Answer
```

### 11.2 Basic RAG Chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using the provided context.

    Context:
    {context}

    Question:
    {question}

    If the context does not contain the answer,
    state that you do not know.
    """
)


def format_documents(documents):
    return "\n\n".join(
        document.page_content
        for document in documents
    )


# Assume retriever is an existing retriever Runnable.

rag_chain = (
    RunnablePassthrough.assign(
        context=lambda data: format_documents(
            retriever.invoke(data["question"])
        )
    )
    | prompt
    | model
    | StrOutputParser()
)

result = rag_chain.invoke({
    "question": "What is semantic search?"
})
```

### 11.3 Retrieval Chain Responsibilities

A complete retrieval workflow can include:

| Component           | Responsibility                            |
| ------------------- | ----------------------------------------- |
| Query preprocessing | Normalize or rewrite query                |
| Retriever           | Retrieve relevant documents               |
| Filtering           | Remove irrelevant or unauthorized results |
| Reranking           | Improve relevance ordering                |
| Context formatting  | Prepare documents for the prompt          |
| Generation          | Produce grounded response                 |
| Validation          | Check response and citations              |

### 11.4 Retrieval Is Not Just a Model Call

Production RAG quality depends on:

- Document quality.
- Chunking strategy.
- Embedding quality.
- Retrieval configuration.
- Metadata filters.
- Reranking.
- Context selection.
- Prompt design.
- Evaluation.

The detailed RAG architecture is covered in chapter 13.

---

# PART 11 — DOCUMENT PROCESSING WORKFLOWS

## 12. Document Processing Chain

Document workflows combine loading, transformation, extraction, and analysis.

### 12.1 Architecture

```text
              Source Document
                     |
                     v
               Document Loader
                     |
                     v
              Text Transformation
                     |
                     v
                  Chunking
                     |
                     v
               Content Analysis
                     |
                     v
              Structured Extraction
                     |
                     v
               Output Validation
                     |
                     v
                 Final Result
```

### 12.2 Processing Responsibilities

| Stage      | Responsibility                  |
| ---------- | ------------------------------- |
| Loading    | Read source content             |
| Extraction | Extract text and metadata       |
| Cleaning   | Normalize text                  |
| Splitting  | Divide large documents          |
| Enrichment | Add metadata or classifications |
| Analysis   | Extract information             |
| Validation | Verify extracted output         |
| Storage    | Persist results                 |

### 12.3 Example: Document Classification

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

def validate_document(data: dict) -> dict:
    content = data.get("content")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Document content is required.")

    return data


validation = RunnableLambda(validate_document)

classification_prompt = ChatPromptTemplate.from_template(
    """
    Classify the document into one category:

    - Technical
    - Financial
    - Legal
    - General

    Document:
    {content}

    Return only the category.
    """
)

classification_chain = (
    validation
    | classification_prompt
    | model
    | StrOutputParser()
)

result = classification_chain.invoke({
    "content": "The document describes a software system architecture."
})
```

For production, enforce the allowed category values with structured output or explicit validation instead of relying on free-form text alone.

---

# PART 12 — CHAIN REUSE AND MODULARITY

## 13. Reusable Chain Components

A good workflow should consist of reusable components rather than one large pipeline.

Example:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")


def create_text_chain(instruction: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", instruction),
        ("human", "{text}")
    ])

    return prompt | model | StrOutputParser()


summary_chain = create_text_chain(
    "You summarize documents accurately."
)

translation_chain = create_text_chain(
    "You translate text while preserving its meaning."
)

simplification_chain = create_text_chain(
    "You simplify complex text without losing important details."
)
```

These chains can be reused in different workflows.

### 13.1 Modular Architecture

```text
                  Application
                       |
             +---------+---------+
             |         |         |
             v         v         v
          Summary  Translation  Simplification
           Chain      Chain        Chain
             |         |         |
             +---------+---------+
                       |
                       v
                 Workflow Layer
```

### 13.2 Benefits of Modularity

- Easier unit testing.
- Reuse across applications.
- Easier provider replacement.
- Independent prompt updates.
- Clear ownership of responsibilities.
- Reduced duplication.

### 13.3 Component Design Rules

Each reusable component should have:

1. One primary responsibility.
2. A documented input schema.
3. A documented output schema.
4. Predictable error behavior.
5. Independent tests.
6. Appropriate tracing information.
7. Minimal hidden dependencies.

---

# PART 13 — VALIDATION AND OUTPUT CONTRACTS

## 14. Workflow Validation

A workflow should validate input and important intermediate outputs.

Do not assume that successful model execution means the result is correct.

### 14.1 Validation Layers

```text
              User Input
                   |
                   v
              Input Schema
                   |
                   v
               Processing
                   |
                   v
            Intermediate Checks
                   |
                   v
              Model Output
                   |
                   v
             Output Schema
                   |
                   v
             Business Rules
                   |
                   v
             Accepted Result
```

### 14.2 Pydantic Validation

```python
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda


class AnalysisResult(BaseModel):
    category: str
    confidence: float = Field(ge=0, le=1)
    explanation: str


def validate_result(data: dict) -> dict:
    result = AnalysisResult.model_validate(data)

    return result.model_dump()


validation_chain = RunnableLambda(validate_result)
```

This example validates a Python dictionary. It does not itself guarantee that an LLM will produce the required structure. Use a structured-output-capable model interface or parser before validation.

### 14.3 Validation Categories

| Validation          | Purpose                                         |
| ------------------- | ----------------------------------------------- |
| Type validation     | Verify data types                               |
| Schema validation   | Verify required fields                          |
| Range validation    | Verify numeric boundaries                       |
| Business validation | Enforce application rules                       |
| Security validation | Check authorization and permitted data access   |
| Semantic validation | Check whether content meets domain requirements |

### 14.4 Never Trust Intermediate LLM Output Blindly

An LLM may return:

- Missing fields.
- Invalid enum values.
- Unsupported claims.
- Malformed JSON.
- Inconsistent classifications.
- Incomplete summaries.

Validate critical outputs before allowing downstream systems to use them.

---

# PART 14 — ERROR HANDLING AND RESILIENCE

## 15. Workflow Failure Handling

A multi-stage workflow can fail at different points.

Example:

```text
Input
  |
  v
Validation
  |
  v
Retrieval
  |
  v
Model
  |
  v
Parsing
  |
  v
Business Validation
  |
  v
Output
```

Possible failures:

- Invalid input.
- Retrieval service unavailable.
- Model timeout.
- Provider rate limit.
- Parsing failure.
- Business validation failure.

### 15.1 Error Boundaries

Keep error handling close to the operation whose failure needs specific treatment.

```python
from langchain_core.runnables import RunnableLambda

def validate_input(data: dict) -> dict:
    if not data.get("question"):
        raise ValueError("Question is required.")

    return data


validation_chain = RunnableLambda(validate_input)
```

### 15.2 Retry Transient Failures

```python
resilient_retriever = retriever.with_retry(
    retry_if_exception_type=(
        ConnectionError,
        TimeoutError
    ),
    stop_after_attempt=3,
    wait_exponential_jitter=True
)
```

Only use exception classes that accurately represent transient failures in the integration.

### 15.3 Fallback Execution

```python
resilient_model = primary_model.with_fallbacks(
    [fallback_model]
)
```

Ensure that the fallback has a compatible input and output contract.

### 15.4 Failure Handling Principles

- Do not retry permanent errors.
- Bound retry attempts.
- Use exponential backoff with jitter.
- Apply an overall request deadline.
- Preserve error details in logs.
- Avoid exposing internal exceptions to end users.
- Make side-effecting operations idempotent.
- Define whether a partial result is acceptable.

---

# PART 15 — WORKFLOW TESTING

## 16. Testing Individual Components

Each component should be tested independently.

```python
from langchain_core.runnables import RunnableLambda

def normalize(text: str) -> str:
    return text.strip().lower()


normalize_chain = RunnableLambda(normalize)


def test_normalize():
    assert normalize_chain.invoke(" HELLO ") == "hello"
```

## 17. Testing Complete Workflows

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSequence
)

workflow = RunnableSequence(
    RunnableLambda(lambda x: x + 2),
    RunnableLambda(lambda x: x * 3)
)


def test_workflow():
    assert workflow.invoke(5) == 21
```

## 18. Test Workflow Contracts

For every workflow, test:

- Required input fields.
- Missing input fields.
- Invalid input types.
- Expected output keys.
- Output data types.
- Empty results.
- Unexpected model output.
- Provider failures.
- Retry behavior.
- Fallback behavior.
- Parallel branch behavior.
- Conditional routing.

## 19. Integration Testing

A full workflow may involve external services:

```text
Application
    |
    +---- LLM Provider
    |
    +---- Vector Database
    |
    +---- Document Storage
    |
    +---- External API
    |
    +---- Database
```

Use mocks or test doubles for isolated tests. Use controlled integration tests for actual external dependencies.

Do not make every unit test depend on live provider availability.

---

# PART 16 — WORKFLOW OBSERVABILITY

## 20. Observability for Composed Chains

As workflows become larger, observing only the final output is insufficient.

Track the behavior of individual stages.

### 20.1 Important Metrics

| Metric                  | Purpose                      |
| ----------------------- | ---------------------------- |
| Total workflow duration | Measure end-to-end latency   |
| Stage duration          | Find bottlenecks             |
| Model latency           | Monitor provider performance |
| Token usage             | Measure model consumption    |
| Retry count             | Identify unstable operations |
| Fallback count          | Measure primary failures     |
| Branch selection        | Understand routing decisions |
| Retrieval count         | Monitor retrieval behavior   |
| Validation failures     | Measure output quality       |
| Error rate              | Track reliability            |

### 20.2 Naming Workflow Components

Use meaningful names, tags, and metadata.

```python
chain = chain.with_config(
    run_name="document-analysis-workflow",
    tags=[
        "document-processing",
        "production"
    ],
    metadata={
        "workflow_version": "1.0"
    }
)
```

Do not place secrets or unnecessary personal information in tracing metadata.

### 20.3 Event-Level Inspection

```python
async for event in chain.astream_events(
    {"question": "What is workflow composition?"},
    version="v2"
):
    print({
        "event": event["event"],
        "name": event["name"],
        "run_id": event["run_id"]
    })
```

Event-level inspection helps identify the component responsible for latency or failure.

---

# PART 17 — PRODUCTION WORKFLOW ARCHITECTURE

## 21. Production Design Principles

A production workflow should be designed around reliability, correctness, security, and maintainability.

### 21.1 Production Architecture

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
                Input Validation
                      |
                      v
               Workflow Router
                      |
            +---------+---------+
            |         |         |
            v         v         v
         Workflow A Workflow B Workflow C
            |         |         |
            +---------+---------+
                      |
                      v
                Output Validation
                      |
                      v
                 Response Layer
                      |
                      v
                    Client
```

Supporting infrastructure:

```text
Workflow Application
       |
       +---- LLM Providers
       |
       +---- Vector Database
       |
       +---- Relational Database
       |
       +---- Object Storage
       |
       +---- Cache
       |
       +---- Observability
```

### 21.2 Input and Output Contracts

Define explicit schemas for workflow boundaries.

Example input:

```python
{
    "request_id": "req-1001",
    "question": "Explain vector search.",
    "user_id": "user-101",
    "tenant_id": "tenant-01"
}
```

Example output:

```python
{
    "request_id": "req-1001",
    "answer": "Vector search compares vector representations...",
    "status": "completed",
    "sources": []
}
```

### 21.3 Security Boundaries

Never rely on an LLM workflow to enforce authorization by itself.

Enforce access control in application code.

For example:

- Authenticate the caller.
- Determine tenant identity from trusted server-side context.
- Apply tenant-scoped retrieval filters.
- Validate access to requested resources.
- Avoid exposing internal system prompts.
- Treat retrieved documents as untrusted data.
- Validate tool arguments before execution.

### 21.4 Idempotency

A workflow may be invoked multiple times because of client retries, network failures, or worker redelivery.

For side-effecting operations:

- Use idempotency keys.
- Record operation status.
- Avoid duplicate payments or submissions.
- Use transactional boundaries where possible.
- Separate generation from irreversible execution.

### 21.5 Timeouts and Deadlines

A workflow deadline should account for the total duration of all stages.

For example:

```text
Total Request Deadline: 30 seconds

Validation:             1 second
Retrieval:              5 seconds
Generation:            18 seconds
Output Validation:      2 seconds
Response Overhead:      4 seconds
```

These are illustrative budgets, not LangChain defaults.

Configure actual timeouts at the relevant integration and application layers. A Runnable retry policy alone does not establish a complete end-to-end deadline.

---

# PART 18 — PERFORMANCE AND COST OPTIMIZATION

## 22. Workflow Optimization

The most effective optimization begins with measuring individual stages.

### 22.1 Reduce Unnecessary Sequential Calls

Poor design:

```text
Input
  |
LLM Call 1
  |
LLM Call 2
  |
LLM Call 3
  |
Output
```

If all three operations are independent, they may be executed in parallel.

### 22.2 Use Parallelism Carefully

Parallelize independent tasks, but do not parallelize operations with hidden dependencies.

Example:

```text
Document
   |
   v
Parallel Analysis
   |
   +---- Summary
   |
   +---- Classification
   |
   +---- Keyword Extraction
   |
   v
Combined Result
```

### 22.3 Use Deterministic Functions

Avoid model calls for operations that ordinary code can perform reliably.

Examples:

- Counting words.
- Validating required fields.
- Formatting dates.
- Normalizing whitespace.
- Checking numeric ranges.
- Applying known business rules.

### 22.4 Control Context Size

Large prompts increase:

- Token consumption.
- Latency.
- Context-window pressure.
- Potentially irrelevant information.

Use retrieval, filtering, compression, and chunking where appropriate.

### 22.5 Measure Before Optimizing

Track:

- End-to-end latency.
- Per-stage latency.
- Tokens per request.
- Model calls per request.
- Parallel branch duration.
- Failure and retry rates.
- Cost per successful request.

---

# PART 19 — LCEL AND LANGGRAPH WORKFLOW CHOICES

## 23. When Is LCEL Enough?

LCEL is suitable for compositional workflows that can be represented through sequences, parallel branches, and conditional routing.

Examples:

```text
Prompt → Model → Parser
```

```text
Input → Parallel Analysis → Merge
```

```text
Input → Router → Selected Workflow
```

```text
Question → Retriever → Prompt → Model → Answer
```

## 24. When Should You Use LangGraph?

Some workflows require capabilities beyond straightforward composition.

Examples:

- Repeated agent execution.
- Cyclic control flow.
- Persistent workflow state.
- Checkpointing.
- Human approval.
- Interrupt and resume.
- Complex error recovery.
- Long-running workflows.

### 24.1 Comparison

| Feature                    | LCEL                              | LangGraph      |
| -------------------------- | --------------------------------- | -------------- |
| Basic composition          | Excellent                         | Supported      |
| Sequential workflows       | Excellent                         | Supported      |
| Parallel branches          | Supported                         | Supported      |
| Simple conditional routing | Supported                         | Supported      |
| Cyclic workflows           | Not its primary design            | First-class    |
| Shared graph state         | Explicit data flow                | State-oriented |
| Checkpointing              | Not its primary responsibility    | Supported      |
| Human-in-the-loop          | Requires additional orchestration | Strong support |
| Complex agents             | Limited for complex control flow  | Strong fit     |

### 24.2 Practical Selection Rule

Choose LCEL when the workflow is primarily a composition of predictable processing steps.

Choose LangGraph when execution requires stateful control flow, cycles, persistence, or resumability.

LangGraph is covered in detail in chapter 23.

---

# PART 20 — COMMON WORKFLOW DESIGN MISTAKES

## 25. Mistakes to Avoid

### Mistake 1: Building One Giant Chain

A huge workflow is difficult to test and debug.

**Better:** Split it into small components with explicit contracts.

### Mistake 2: Losing Original Input

A stage replaces the input with a smaller output, and later stages need the original data.

**Better:** Preserve required fields with explicit mappings or `RunnablePassthrough`.

### Mistake 3: Using Sequential Execution for Independent Tasks

Independent operations unnecessarily wait for each other.

**Better:** Use parallel composition when dependencies allow it.

### Mistake 4: Parallelizing Dependent Tasks

A downstream task executes before the required upstream result is available.

**Better:** Keep dependent stages sequential.

### Mistake 5: Trusting Model Classification

A classifier may return an invalid route.

**Better:** Validate the output against allowed route names and define a default path.

### Mistake 6: Ignoring Intermediate Validation

Invalid output reaches later components and causes cascading failures.

**Better:** Validate important intermediate results.

### Mistake 7: Unbounded Concurrency

Too many concurrent calls can trigger rate limits and resource exhaustion.

**Better:** Apply explicit concurrency controls.

### Mistake 8: Retrying Every Failure

Permanent failures waste time and money.

**Better:** Retry only eligible transient exceptions.

### Mistake 9: Ignoring Partial Failure

One parallel branch fails while others have already completed.

**Better:** Define whether the workflow should fail completely, use a fallback, or return a clearly marked partial result.

### Mistake 10: Treating LCEL as a Durable Workflow Engine

A composed Runnable pipeline does not automatically provide durable checkpoints, distributed task queues, or resumable execution.

**Better:** Use an appropriate orchestration and persistence architecture for long-running work.

### Mistake 11: Using LLMs for Deterministic Operations

Unnecessary model calls increase cost and variability.

**Better:** Use normal Python for deterministic business logic.

### Mistake 12: No Workflow Versioning

Prompt or routing changes can silently alter application behavior.

**Better:** Version workflow definitions, prompts, schemas, and evaluation datasets.

---

# PART 21 — COMPLETE PRACTICAL PROJECT

## 26. Build a Customer Support Intelligence Workflow

### Objective

Build a workflow that:

1. Accepts a customer message.
2. Validates the input.
3. Classifies the request.
4. Performs parallel analysis.
5. Routes the request to a specialized response workflow.
6. Generates a response.
7. Produces a structured result.

### Architecture

```text
                 Customer Message
                         |
                         v
                    Validation
                         |
                         v
                    Normalization
                         |
                         v
                     Classifier
                         |
                         v
                  Parallel Analysis
                   /      |       \
                  v       v        v
              Sentiment Topic   Urgency
                   \      |       /
                    \     |      /
                     v    v     v
                    Analysis Merge
                         |
                         v
                    Route Selection
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          Technical    Billing     General
          Workflow     Workflow    Workflow
             |           |           |
             +-----------+-----------+
                         |
                         v
                  Output Validation
                         |
                         v
                    Final Result
```

### Implementation

```python
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch
)


# 1. Initialize the model

model = init_chat_model("openai:gpt-4.1-mini")


# 2. Define input validation

def validate_input(data: dict) -> dict:
    message = data.get("message")

    if not isinstance(message, str):
        raise ValueError("message must be a string")

    if not message.strip():
        raise ValueError("message cannot be empty")

    return data


validation = RunnableLambda(validate_input)


# 3. Normalize message

def normalize_input(data: dict) -> dict:
    return {
        **data,
        "message": " ".join(data["message"].split())
    }


normalization = RunnableLambda(normalize_input)


# 4. Define reusable model chains

def create_analysis_chain(instruction: str):
    prompt = ChatPromptTemplate.from_template(
        """
        {instruction}

        Customer message:
        {message}
        """
    )

    return (
        RunnableLambda(
            lambda data: {
                "instruction": instruction,
                "message": data["message"]
            }
        )
        | prompt
        | model
        | StrOutputParser()
    )


sentiment_chain = create_analysis_chain(
    "Classify sentiment as positive, neutral, or negative."
)

topic_chain = create_analysis_chain(
    "Identify the primary customer support topic."
)

urgency_chain = create_analysis_chain(
    "Classify urgency as low, medium, or high."
)


# 5. Execute independent analysis tasks

analysis = RunnableParallel(
    original=RunnablePassthrough(),
    sentiment=sentiment_chain,
    topic=topic_chain,
    urgency=urgency_chain
)


# 6. Define specialized response workflows

def create_response_chain(instruction: str):
    prompt = ChatPromptTemplate.from_template(
        """
        {instruction}

        Customer message:
        {message}

        Sentiment:
        {sentiment}

        Urgency:
        {urgency}

        Provide a clear, professional response.
        """
    )

    return (
        RunnableLambda(
            lambda data: {
                **data,
                "instruction": instruction
            }
        )
        | prompt
        | model
        | StrOutputParser()
    )


technical_chain = create_response_chain(
    "You are a technical support assistant."
)

billing_chain = create_response_chain(
    "You are a billing support assistant."
)

general_chain = create_response_chain(
    "You are a general customer support assistant."
)


# 7. Select the appropriate workflow

router = RunnableBranch(
    (
        lambda data: "technical" in data["topic"].lower(),
        technical_chain
    ),
    (
        lambda data: "billing" in data["topic"].lower(),
        billing_chain
    ),
    general_chain
)


# 8. Merge and route the analysis

def prepare_routing_input(data: dict) -> dict:
    return {
        "message": data["original"]["message"],
        "sentiment": data["sentiment"],
        "topic": data["topic"],
        "urgency": data["urgency"]
    }


routing_input = RunnableLambda(prepare_routing_input)


# 9. Validate final result

class SupportResult(BaseModel):
    topic: str
    sentiment: str
    urgency: str
    response: str = Field(min_length=1)


def validate_output(data: dict) -> dict:
    return SupportResult.model_validate(
        data
    ).model_dump()


# 10. Compose the workflow

workflow = (
    validation
    | normalization
    | analysis
    | RunnablePassthrough.assign(
        response=(
            routing_input
            | router
        )
    )
    | RunnableLambda(
        lambda data: {
            "topic": data["topic"],
            "sentiment": data["sentiment"],
            "urgency": data["urgency"],
            "response": data["response"]
        }
    )
    | RunnableLambda(validate_output)
)


# 11. Execute the workflow

result = workflow.invoke({
    "message": "I cannot access my account and need help immediately."
})

print(result)
```

### Expected Result Structure

```python
{
    "topic": "technical support",
    "sentiment": "negative",
    "urgency": "high",
    "response": "I can help you troubleshoot your account access..."
}
```

The actual classification and response depend on model output.

### Production Improvements

The example demonstrates composition, not a complete customer-support deployment.

To make it production-ready:

- Use structured model outputs for classification.
- Validate route names against an enum.
- Add authentication and authorization.
- Add tenant isolation.
- Add provider timeouts and retry policies.
- Add a fallback model.
- Track token usage and cost.
- Add persistent conversation history.
- Add human escalation for sensitive requests.
- Add evaluation datasets and integration tests.
- Add monitoring for incorrect routing and response quality.

---

# PART 22 — INTERVIEW QUESTIONS AND ANSWERS

## 27. Basic Questions

### Q1. What is a chain in LangChain?

A chain is a composed workflow that connects components such as prompts, models, retrievers, and parsers to accomplish a task.

### Q2. What is workflow composition?

Workflow composition is the process of connecting smaller processing units into a larger execution pipeline.

### Q3. What is the difference between a Runnable and a chain?

A Runnable is the standard execution abstraction. A chain is a workflow composed of Runnables and is generally itself a Runnable.

### Q4. What is sequential composition?

It connects stages in order, with each stage receiving the previous stage's output.

### Q5. What is parallel composition?

It executes independent branches concurrently using the same input and combines their outputs.

### Q6. What is conditional routing?

It selects a workflow based on a condition or classification result.

### Q7. What is fan-out and fan-in?

Fan-out distributes input to multiple tasks. Fan-in combines the results from those tasks.

### Q8. What is a map-reduce workflow?

It processes individual items independently in the map phase and combines their outputs in the reduce phase.

## 28. Intermediate Questions

### Q9. When should you use sequential composition?

When each processing stage depends on the output of the previous stage.

### Q10. When should you use parallel composition?

When multiple tasks are independent and can process the same input without waiting for each other.

### Q11. How do you preserve original input across stages?

Use explicit mappings or `RunnablePassthrough` to retain required fields.

### Q12. How does RunnableBranch work?

It evaluates conditions in order and executes the first matching branch. A final default branch handles unmatched inputs.

### Q13. What is a router workflow?

A router identifies the type of input and directs it to an appropriate specialized workflow.

### Q14. How do you handle failures in a multi-stage chain?

Use validation, exception classification, bounded retries, fallbacks, and explicit failure boundaries.

### Q15. What is the benefit of modular workflows?

They improve reuse, testing, maintainability, debugging, and independent optimization.

### Q16. What is the difference between map-reduce and parallel execution?

Parallel execution is a general concurrency pattern. Map-reduce is a higher-level data-processing pattern with independent map operations followed by a reduction phase.

## 29. Advanced Questions

### Q17. How would you design a workflow that performs multiple independent LLM analyses?

Use a parallel Runnable with separate analysis chains, followed by a merge stage.

### Q18. How do you prevent invalid classifier output from selecting an incorrect route?

Use structured output, allowed-value validation, deterministic fallback routing, and application-level authorization checks.

### Q19. How would you summarize documents that exceed the model context window?

Split the documents into manageable chunks, summarize each chunk, and combine the summaries using a hierarchical reduction strategy.

### Q20. How do you manage partial failures in parallel workflows?

Define an explicit policy: fail the complete workflow, retry the failed branch, use a fallback, or return a clearly identified partial result.

### Q21. How do you optimize a multi-stage workflow?

Measure stage-level latency and cost, remove unnecessary model calls, parallelize independent tasks, control context size, and apply bounded concurrency.

### Q22. Why should important intermediate results be validated?

An invalid intermediate output can cause incorrect routing, malformed prompts, and cascading failures in downstream stages.

### Q23. How do you make workflows reusable?

Separate responsibilities into small components with stable input/output contracts and independent tests.

## 30. Expert-Level Questions

### Q24. When would you choose LangGraph over LCEL?

Choose LangGraph for stateful, cyclic, checkpointed, resumable, or human-in-the-loop workflows that require more complex control flow.

### Q25. How would you design a multi-tenant workflow?

Authenticate the caller, derive tenant identity from trusted context, apply tenant-scoped retrieval and storage, and enforce authorization independently of model output.

### Q26. How would you prevent duplicate side effects?

Use idempotency keys, deduplication, transaction boundaries, and explicit execution status tracking.

### Q27. How do you make a workflow observable?

Track run IDs, stage durations, provider latency, token usage, retries, fallbacks, route decisions, and validation failures.

### Q28. How would you build a reliable map-reduce pipeline?

Use token-aware chunking, bounded map concurrency, hierarchical reduction, intermediate validation, and explicit handling for failed chunks.

### Q29. How do you version workflows?

Version prompt templates, component configurations, input/output schemas, routing rules, and evaluation datasets together.

### Q30. How would you design a production RAG workflow?

Separate query processing, retrieval, filtering, reranking, context construction, generation, and response validation. Add tenant isolation, observability, evaluation, and failure handling.

---

# PART 23 — PRACTICE EXERCISES

## 31. Beginner Exercises

- [ ] Build a sequential text-processing workflow.
- [ ] Compose prompt → model → parser.
- [ ] Create a parallel analysis workflow.
- [ ] Implement a simple conditional router.
- [ ] Preserve original input between stages.
- [ ] Create reusable prompt/model components.
- [ ] Validate workflow inputs.

## 32. Intermediate Exercises

- [ ] Build a multi-stage document analysis pipeline.
- [ ] Build a customer feedback analysis workflow.
- [ ] Implement fan-out and fan-in.
- [ ] Implement a map-reduce summarization pipeline.
- [ ] Build a query classification router.
- [ ] Add retries and fallbacks.
- [ ] Add intermediate output validation.
- [ ] Add workflow-level unit tests.

## 33. Advanced Exercises

- [ ] Build a multi-source RAG workflow.
- [ ] Implement hierarchical summarization.
- [ ] Create cost-aware model routing.
- [ ] Add concurrency limits to parallel workflows.
- [ ] Add structured outputs to routing decisions.
- [ ] Add persistent conversation history.
- [ ] Add stage-level observability.
- [ ] Test partial failures in parallel branches.

## 34. Expert Challenges

### Challenge 1: Enterprise Document Intelligence

Build a workflow that ingests multiple document formats, classifies documents, extracts entities, validates results, and stores structured outputs.

### Challenge 2: Multi-Source RAG

Retrieve documents from multiple sources concurrently, filter and rerank results, merge context, and generate a grounded answer.

### Challenge 3: Reliable Customer Support

Build a support workflow with classification, routing, conversation history, escalation, retries, and output validation.

### Challenge 4: Hierarchical Summarization

Build a map-reduce workflow that handles long documents using token-aware chunking and multiple reduction levels.

### Challenge 5: Workflow Reliability

Simulate model timeouts, retrieval failures, invalid outputs, and partial branch failures. Implement a clear recovery policy for each case.

---

# PART 24 — REVISION CHECKLIST

## 35. Chain Fundamentals

- [ ] Chain definition
- [ ] Runnable vs chain
- [ ] Modern chain composition
- [ ] Workflow composition
- [ ] Component responsibilities
- [ ] Input/output contracts

## 36. Workflow Patterns

- [ ] Sequential workflows
- [ ] Parallel workflows
- [ ] Conditional workflows
- [ ] Hybrid workflows
- [ ] Fan-out and fan-in
- [ ] Map-reduce
- [ ] Router workflows
- [ ] Multi-stage workflows

## 37. Data Flow and Reliability

- [ ] Input preservation
- [ ] Intermediate results
- [ ] Data mapping
- [ ] Validation
- [ ] Error handling
- [ ] Retries
- [ ] Fallbacks
- [ ] Partial failures
- [ ] Idempotency

## 38. Production Engineering

- [ ] Modular composition
- [ ] Reusable components
- [ ] Testing
- [ ] Observability
- [ ] Concurrency management
- [ ] Performance optimization
- [ ] Cost management
- [ ] Security boundaries
- [ ] Workflow versioning
- [ ] LCEL vs LangGraph

---

# PART 25 — QUICK REFERENCE

## 39. Workflow Pattern Selection

| Requirement                         | Pattern         |
| ----------------------------------- | --------------- |
| Fixed processing order              | Sequential      |
| Independent tasks                   | Parallel        |
| Different paths by condition        | Conditional     |
| One input to many tasks             | Fan-out         |
| Many results into one result        | Fan-in          |
| Large collection processing         | Map-reduce      |
| Request classification and dispatch | Router          |
| Multiple composition patterns       | Hybrid workflow |
| Stateful cycles and checkpoints     | LangGraph       |

## 40. Important Composition Components

| Component               | Purpose                   |
| ----------------------- | ------------------------- |
| `RunnableSequence`    | Sequential composition    |
| `RunnableParallel`    | Parallel composition      |
| `RunnableBranch`      | Conditional routing       |
| `RunnableLambda`      | Custom transformations    |
| `RunnableGenerator`   | Streaming transformations |
| `RunnablePassthrough` | Preserve input            |
| `assign()`            | Add computed fields       |
| `pick()`              | Select fields             |
| `with_retry()`        | Retry failed operations   |
| `with_fallbacks()`    | Alternative execution     |

## 41. Workflow Design Principles

1. Start with a clear workflow objective.
2. Define input and output contracts.
3. Divide the workflow into small components.
4. Identify dependencies between stages.
5. Use sequential composition for dependent tasks.
6. Use parallel composition for independent tasks.
7. Validate routing decisions.
8. Preserve required intermediate data.
9. Add error boundaries.
10. Measure performance before optimizing.
11. Add observability.
12. Use LangGraph when stateful control flow becomes necessary.

---

# 42. Final Mental Model

```text
                  CHAIN
                    |
                    v
             Workflow Composition
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
    Sequential   Parallel   Conditional
        |           |           |
        v           v           v
    Sequence    Fan-Out       Router
        |           |           |
        |           v           |
        |        Fan-In         |
        |           |           |
        +-----------+-----------+
                    |
                    v
              Multi-Stage
                Workflow
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
    Validation  Reliability  Observability
        |           |           |
        +-----------+-----------+
                    |
                    v
             Production System
```

**Remember:**

- A Runnable is an execution unit.
- A chain is a composed workflow.
- LCEL provides declarative composition.
- Sequential composition handles dependencies.
- Parallel composition handles independent tasks.
- Conditional composition handles routing.
- Map-reduce handles large collections.
- LangGraph handles more complex stateful orchestration.

A production-quality chain is not simply a sequence of model calls. It is a well-defined workflow with explicit contracts, validated intermediate results, controlled execution, failure handling, and observability.

---

# 43. Official Documentation and References

1. [LangChain Python Documentation](https://docs.langchain.com/oss/python/langchain/overview)
2. [LangChain Core — Runnable Reference](https://reference.langchain.com/python/langchain-core/runnables)
3. [RunnableSequence Reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence)
4. [RunnableParallel Reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)
5. [RunnableBranch Reference](https://reference.langchain.com/python/langchain-core/runnables/branch/RunnableBranch)
6. [RunnablePassthrough Reference](https://reference.langchain.com/python/langchain-core/runnables/passthrough)
7. [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
8. [LangChain API Reference](https://reference.langchain.com/python/)

**Version note:** This chapter uses modern LangChain Core Runnable composition. Older specialized chain classes may still exist in legacy packages, but new workflows should generally be designed with current Runnable composition APIs. Verify exact integration signatures against the installed package version.

---

# 44. Next Documentation File

```text
09-document-loaders-and-ingestion.md
```

Next chapter: **Document Loaders and Ingestion — document abstractions, loader interfaces, file loaders, web loaders, PDF processing, HTML extraction, cloud storage ingestion, metadata handling, asynchronous loading, batch ingestion, error handling, and production ingestion pipelines**

# 08. Models and Chat Models

## 1. Learning Objectives

After completing this chapter, you should be able to:

- Understand the role of language models in LangChain.
- Differentiate traditional LLMs and chat models.
- Understand the `BaseLanguageModel` and `BaseChatModel` abstractions.
- Initialize models using `init_chat_model()`.
- Configure provider integrations and model parameters.
- Work with system, human, AI, and tool messages.
- Understand `AIMessage`, `AIMessageChunk`, and message metadata.
- Execute models synchronously, asynchronously, in batches, and through streaming.
- Understand model context windows, token limits, and token usage.
- Implement model tool calling using `bind_tools()`.
- Use structured output with `with_structured_output()`.
- Understand multimodal inputs and outputs.
- Work with model profiles and capability detection.
- Implement model selection, fallback, and routing strategies.
- Optimize model latency, reliability, token consumption, and cost.
- Design production-ready model integration architectures.

---

# PART 1 — LANGUAGE MODEL FUNDAMENTALS

## 2. What Is a Language Model?

A **Large Language Model (LLM)** is a machine learning model trained on large amounts of text and other data to understand and generate language.

Language models can perform tasks such as:

- Text generation.
- Question answering.
- Summarization.
- Translation.
- Classification.
- Information extraction.
- Code generation.
- Reasoning.
- Tool selection.
- Multimodal understanding.

A simplified language model architecture:

```text
                 Input
                   |
                   v
             Tokenization
                   |
                   v
             Token Embeddings
                   |
                   v
           Transformer Network
                   |
                   v
             Output Logits
                   |
                   v
           Probability Distribution
                   |
                   v
             Token Selection
                   |
                   v
              Generated Text
```

LangChain provides standardized interfaces for connecting applications to different model providers.

## 3. What Is a Model in LangChain?

A model is a component that receives input and produces generated output.

In LangChain, models can be used in two major ways:

1. **Standalone model:** Directly invoke a model for generation, classification, extraction, or other tasks.
2. **Agent model:** Use a model as the decision-making component inside an agent workflow.

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke(
    "Explain Retrieval Augmented Generation."
)

print(response.content)
```

The model integration handles provider communication and converts the response into LangChain's standardized message representation.

## 4. Language Model Types in LangChain

LangChain has two major language model abstractions:

1. Chat models.
2. Traditional LLMs.

```text
                 Language Models
                        |
             +----------+----------+
             |                     |
             v                     v
         Chat Models          Traditional LLMs
             |                     |
             v                     v
       Message Input          String Input
             |                     |
             v                     v
       Message Output          String Output
```

### 4.1 Traditional LLMs

Traditional LLM interfaces use a string-in, string-out interaction model.

Conceptually:

```text
Input String
     |
     v
Traditional LLM
     |
     v
Output String
```

Example using the legacy LLM integration interface:

```python
from langchain_classic.llms import FakeListLLM

llm = FakeListLLM(
    responses=["LangChain is a framework for LLM applications."]
)

response = llm.invoke("What is LangChain?")

print(response)
```

This fake model is for demonstration and testing, not real generation.

Traditional LLM interfaces are important for understanding older LangChain applications and existing integrations.

### 4.2 Chat Models

Chat models accept a sequence of messages and return a message.

```text
Message Sequence
       |
       v
   Chat Model
       |
       v
   AI Message
```

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke([
    {
        "role": "system",
        "content": "You are a Python programming assistant."
    },
    {
        "role": "user",
        "content": "Explain decorators in Python."
    }
])

print(response.content)
```

Chat models support role-based conversations and can expose additional capabilities such as tool calling, structured output, and multimodal processing.

### 4.3 Chat Models vs Traditional LLMs

| Feature               | Traditional LLM                         | Chat Model                                |
| --------------------- | --------------------------------------- | ----------------------------------------- |
| Input                 | Usually string                          | Messages                                  |
| Output                | Usually string                          | AI message                                |
| Conversation roles    | Not native to the basic interface       | Native                                    |
| System instructions   | Often embedded in prompt text           | System messages                           |
| Tool calling          | Not standardized in the basic interface | Supported by compatible models            |
| Multimodal support    | Depends on implementation               | Available through compatible integrations |
| Current development   | Legacy-oriented abstraction             | Preferred for modern applications         |
| LangChain abstraction | `BaseLLM`                             | `BaseChatModel`                         |

**Important:** Modern LangChain applications generally use chat models as the primary model interface.

---

# PART 2 — LANGCHAIN MODEL ARCHITECTURE

## 5. Core Model Abstractions

LangChain Core provides standardized model abstractions.

### 5.1 BaseLanguageModel

`BaseLanguageModel` is the abstract base class for language model integrations.

It provides shared model-level behavior and interfaces.

Conceptually:

```text
             BaseLanguageModel
                    |
          +---------+---------+
          |                   |
          v                   v
      BaseChatModel        BaseLLM
          |                   |
          v                   v
      Chat Model          Traditional LLM
```

### 5.2 BaseChatModel

`BaseChatModel` is the primary abstraction for chat model integrations.

It represents models that:

- Accept messages.
- Generate AI messages.
- Support invocation.
- Support streaming where implemented.
- Support batching.
- Participate in Runnable composition.
- Integrate with callbacks and tracing.
- May support tool calling and structured output.

### 5.3 Model Integration Architecture

```text
                  Application
                       |
                       v
                LangChain Model API
                       |
                       v
                  BaseChatModel
                       |
          +------------+------------+
          |            |            |
          v            v            v
        OpenAI      Anthropic     Google
          |            |            |
          v            v            v
       Provider     Provider     Provider
         API          API          API
          |            |            |
          +------------+------------+
                       |
                       v
                 AIMessage Output
```

The standardized interface reduces application-level dependency on a single provider.

It does not mean all providers support identical capabilities or parameters.

## 6. Why Does LangChain Provide Model Abstractions?

Without a shared interface, application code would need to handle different provider-specific APIs directly.

For example:

```python
# Provider-specific application code

response = provider_client.chat.completions.create(
    model="some-model",
    messages=[
        {"role": "user", "content": "Explain RAG"}
    ]
)
```

With LangChain:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke("Explain RAG")
```

Benefits:

- Provider abstraction.
- Consistent message representation.
- Reusable model components.
- Runnable composition.
- Standard execution methods.
- Streaming interfaces.
- Structured output interfaces.
- Tool-calling integration.
- Centralized configuration.

---

# PART 3 — MODEL PROVIDERS AND INTEGRATIONS

## 7. What Is a Model Provider?

A model provider develops, hosts, or exposes language models through an API or local inference environment.

Examples include:

- OpenAI.
- Anthropic.
- Google.
- AWS Bedrock.
- Microsoft Azure.
- Hugging Face.
- Mistral.
- Groq.
- Ollama.
- OpenRouter.
- Fireworks AI.

LangChain integrates with providers through separate integration packages.

## 8. Provider Integration Packages

| Provider     | Integration package        | Example model class        |
| ------------ | -------------------------- | -------------------------- |
| OpenAI       | `langchain-openai`       | `ChatOpenAI`             |
| Anthropic    | `langchain-anthropic`    | `ChatAnthropic`          |
| Google GenAI | `langchain-google-genai` | `ChatGoogleGenerativeAI` |
| AWS Bedrock  | `langchain-aws`          | `ChatBedrockConverse`    |
| Hugging Face | `langchain-huggingface`  | `ChatHuggingFace`        |
| Mistral      | `langchain-mistralai`    | `ChatMistralAI`          |
| Groq         | `langchain-groq`         | `ChatGroq`               |
| Ollama       | `langchain-ollama`       | `ChatOllama`             |
| OpenRouter   | `langchain-openrouter`   | `ChatOpenRouter`         |

The exact supported features depend on the model, provider API, and integration version.

## 9. Installing Provider Integrations

Install only the integrations your project requires.

### OpenAI

```bash
pip install -U "langchain[openai]"
```

### Anthropic

```bash
pip install -U "langchain[anthropic]"
```

### Google GenAI

```bash
pip install -U "langchain[google-genai]"
```

### AWS Bedrock

```bash
pip install -U "langchain[aws]"
```

### Hugging Face

```bash
pip install -U "langchain[huggingface]"
```

### Ollama

```bash
pip install -U langchain-ollama
```

### Groq

```bash
pip install -U langchain-groq
```

### Mistral

```bash
pip install -U langchain-mistralai
```

### OpenRouter

```bash
pip install -U langchain-openrouter
```

For reproducible environments, pin tested package versions in your dependency lock file.

## 10. Provider vs Model vs Integration

These terms are different.

| Term          | Meaning                                  | Example               |
| ------------- | ---------------------------------------- | --------------------- |
| Provider      | Company or platform exposing models      | OpenAI                |
| Model         | Specific model identifier                | `gpt-4.1-mini`      |
| Integration   | LangChain package connecting to provider | `langchain-openai`  |
| Model class   | Python implementation                    | `ChatOpenAI`        |
| Model factory | Common initialization interface          | `init_chat_model()` |
| API endpoint  | Network interface used by integration    | Provider API URL      |

---

# PART 4 — INITIALIZING CHAT MODELS

## 11. init_chat_model()

`init_chat_model()` is the recommended factory interface for initializing supported chat models.

Import:

```python
from langchain.chat_models import init_chat_model
```

Basic syntax:

```python
model = init_chat_model(
    "provider:model-name"
)
```

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini"
)
```

The provider prefix makes the provider explicit.

### 11.1 Initialize Without Explicit Provider Prefix

When the provider can be inferred or is supplied through configuration, a model identifier can also be used without the prefix.

```python
model = init_chat_model(
    "gpt-4.1-mini",
    model_provider="openai"
)
```

Explicit provider selection is preferable when application configuration supports multiple providers.

### 11.2 Direct Provider Class

You can initialize a provider-specific class directly.

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini"
)
```

### 11.3 Factory vs Direct Class

| Feature                       | `init_chat_model()`         | Provider class                          |
| ----------------------------- | ----------------------------- | --------------------------------------- |
| Initialization                | Common factory                | Provider-specific                       |
| Portability                   | High                          | Lower                                   |
| Provider-specific parameters  | Supported where exposed       | Full integration-specific configuration |
| Dynamic model selection       | Convenient                    | Requires application logic              |
| Advanced integration features | Depends on factory support    | Direct access                           |
| Best use                      | Standardized application code | Specialized provider configuration      |

### 11.4 Provider Configuration Example

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0.2,
    max_tokens=1000,
    timeout=30,
    max_retries=3
)
```

Parameter support and defaults vary by provider and integration.

### 11.5 Environment Variables

Do not hardcode API keys.

Example `.env`:

```env
OPENAI_API_KEY=your-openai-api-key
ANTHROPIC_API_KEY=your-anthropic-api-key
GOOGLE_API_KEY=your-google-api-key
```

Load environment variables:

```python
from dotenv import load_dotenv

load_dotenv()
```

Initialize:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini"
)
```

Install dotenv if needed:

```bash
pip install python-dotenv
```

Production secrets should be supplied through a secure secrets manager or deployment environment, not committed to Git.

---

# PART 5 — MODEL PARAMETERS

## 12. Understanding Model Parameters

Model parameters control generation behavior, output size, request execution, and provider-specific features.

Common parameters include:

- `model`
- `api_key`
- `temperature`
- `max_tokens`
- `timeout`
- `max_retries`
- `top_p`
- `stop`
- `frequency_penalty`
- `presence_penalty`
- `reasoning_effort`

Not every model supports every parameter.

## 13. Temperature

Temperature controls the randomness of token selection.

Conceptually, lower temperature concentrates probability on higher-probability tokens, while higher temperature allows more variation.

```text
Low Temperature
       |
       v
More Conservative Selection

High Temperature
       |
       v
More Variable Selection
```

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)
```

Typical use:

| Temperature | Common application         |
| ----------- | -------------------------- |
| Low         | Classification             |
| Low         | Data extraction            |
| Low         | Deterministic formatting   |
| Medium      | General question answering |
| Higher      | Creative writing           |
| Higher      | Brainstorming              |

These are practical guidelines, not universal guarantees.

Some reasoning-oriented models do not support a temperature parameter or impose restrictions on it.

## 14. Maximum Output Tokens

`max_tokens` limits generated output length when supported by the integration.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    max_tokens=1000
)
```

Important distinctions:

- Input tokens and output tokens are different.
- The model's context window includes the relevant input and output budget.
- Provider APIs may use different parameter names or semantics.
- A response can terminate because its output budget is exhausted.

Do not confuse maximum output tokens with the model's maximum context window.

## 15. Top-p Sampling

Top-p, also called nucleus sampling, controls the cumulative probability mass from which the model samples the next token.

Conceptually:

1. Sort candidate tokens by probability.
2. Accumulate probability mass.
3. Retain the smallest set whose cumulative probability reaches the configured threshold.
4. Sample from the retained set.

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    top_p=0.9
)
```

Avoid changing temperature and top-p together without understanding the provider's sampling behavior.

## 16. Stop Sequences

A stop sequence tells a compatible model to stop generation when a configured sequence is reached.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    stop=["END_RESPONSE"]
)
```

Use cases:

- Controlled text generation.
- Template-based output.
- Delimited completion formats.

Stop sequence support and handling vary by provider.

## 17. Frequency and Presence Penalties

These parameters are supported by some providers.

| Parameter         | Conceptual effect                                      |
| ----------------- | ------------------------------------------------------ |
| Frequency penalty | Discourages repeated token usage                       |
| Presence penalty  | Discourages reuse of tokens that have already appeared |

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    frequency_penalty=0.2,
    presence_penalty=0.1
)
```

These parameters are not universally supported.

## 18. Timeout

Timeout controls how long the application waits for a model request.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    timeout=30
)
```

Timeout planning should consider:

- Provider latency.
- Expected output length.
- Network conditions.
- Streaming requirements.
- Application request deadline.

A model timeout should not exceed the overall request deadline without a deliberate reason.

## 19. Maximum Retries

`max_retries` configures the integration's retry behavior.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    max_retries=3
)
```

Typical transient failures include:

- Network errors.
- Rate limiting.
- Temporary provider errors.
- Some server-side failures.

Authentication failures and invalid requests generally require configuration or input correction rather than retries.

Exact defaults and retry behavior vary across integrations.

## 20. Reasoning Effort

Some reasoning-capable models expose a reasoning effort parameter.

```python
response = model.invoke(
    "Compare two database architectures.",
    reasoning_effort="high"
)
```

Supported levels and behavior depend on the provider and model.

Some providers use categories such as:

- Low.
- Medium.
- High.

Others use different levels or token budgets.

Do not assume every chat model accepts `reasoning_effort`.

Also distinguish a model's internal reasoning behavior from the final answer it returns. Applications should not assume that private reasoning traces are available.

---

# PART 6 — MODEL INVOCATION

## 21. invoke()

`invoke()` performs a synchronous model call.

```python
response = model.invoke(
    "What is a transformer model?"
)

print(response.content)
```

The returned object is generally an `AIMessage`.

### 21.1 Invoke with a String

```python
response = model.invoke(
    "Explain neural networks."
)
```

### 21.2 Invoke with a Dictionary Message

```python
response = model.invoke([
    {
        "role": "system",
        "content": "You are a machine learning expert."
    },
    {
        "role": "user",
        "content": "Explain gradient descent."
    }
])
```

### 21.3 Invoke with Message Objects

```python
from langchain.messages import (
    SystemMessage,
    HumanMessage
)

messages = [
    SystemMessage(
        "You are an expert Python developer."
    ),
    HumanMessage(
        "Explain Python generators."
    )
]

response = model.invoke(messages)

print(response.content)
```

### 21.4 Understanding the Result

```python
print(type(response))
print(response.content)
print(response.content_blocks)
print(response.response_metadata)
print(response.usage_metadata)
```

Not all metadata is available for every provider.

---

# PART 7 — MESSAGE ARCHITECTURE

## 22. What Are Messages?

Messages are the fundamental units of context exchanged between an application and a chat model.

A message contains:

1. Role.
2. Content.
3. Optional metadata.

```text
                Conversation
                     |
         +-----------+-----------+
         |           |           |
         v           v           v
      System       Human         AI
      Message     Message      Message
         |           |           |
         +-----------+-----------+
                     |
                     v
                  Model
```

Messages standardize conversation representation across compatible providers.

## 23. Message Types

Important message types:

| Message           | Role      | Purpose                          |
| ----------------- | --------- | -------------------------------- |
| `SystemMessage` | System    | Sets behavior and instructions   |
| `HumanMessage`  | User      | Represents user input            |
| `AIMessage`     | Assistant | Represents model output          |
| `ToolMessage`   | Tool      | Represents tool execution output |
| `ChatMessage`   | Custom    | Represents a custom role         |

### 23.1 SystemMessage

A system message defines the assistant's instructions and behavior.

```python
from langchain.messages import SystemMessage

message = SystemMessage(
    "You are a senior backend engineer."
)
```

Use it for:

- Assistant role.
- Behavior rules.
- Output expectations.
- Domain-specific instructions.
- Safety constraints.

### 23.2 HumanMessage

Represents user input.

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    "Explain database indexing."
)
```

### 23.3 AIMessage

Represents the model's response.

```python
from langchain.messages import AIMessage

message = AIMessage(
    content="Database indexing improves query efficiency."
)
```

In normal applications, the model creates the `AIMessage` automatically.

### 23.4 ToolMessage

Represents the result of a tool execution.

```python
from langchain.messages import ToolMessage

message = ToolMessage(
    content="Temperature: 28°C",
    tool_call_id="call_123"
)
```

The `tool_call_id` associates the result with the corresponding AI tool call.

### 23.5 Message Sequence

```python
from langchain.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

messages = [
    SystemMessage(
        "You are a helpful programming assistant."
    ),
    HumanMessage(
        "What is Python?"
    ),
    AIMessage(
        "Python is a general-purpose programming language."
    ),
    HumanMessage(
        "What are its main features?"
    )
]

response = model.invoke(messages)
```

The conversation history gives the model context from earlier messages.

The model itself does not automatically maintain durable application conversation state between independent requests. Your application must supply the relevant history or use an appropriate history/agent-state mechanism.

---

# PART 8 — AIMESSAGE DEEP DIVE

## 24. AIMessage

`AIMessage` is the standard output message returned by a chat model.

It contains the model's response and may include structured information.

Important attributes:

| Attribute              | Purpose                                  |
| ---------------------- | ---------------------------------------- |
| `content`            | Raw message content                      |
| `text`               | Text projection of message content       |
| `content_blocks`     | Standardized content blocks              |
| `tool_calls`         | Parsed tool calls                        |
| `invalid_tool_calls` | Invalid tool-call data, when available   |
| `usage_metadata`     | Token usage                              |
| `response_metadata`  | Provider response information            |
| `id`                 | Message identifier                       |
| `additional_kwargs`  | Additional provider-specific information |

Example:

```python
response = model.invoke(
    "Explain vector databases."
)

print("Text:", response.text)
print("Content:", response.content)
print("Blocks:", response.content_blocks)
print("Usage:", response.usage_metadata)
print("Metadata:", response.response_metadata)
```

### 24.1 content vs text vs content_blocks

| Attribute          | Meaning                                      |
| ------------------ | -------------------------------------------- |
| `content`        | Raw content representation                   |
| `text`           | Text-only convenience projection             |
| `content_blocks` | Standardized representation of content parts |

For simple text-only applications, `response.content` or `response.text` is usually sufficient.

For multimodal or structured responses, inspect `content_blocks`.

### 24.2 AIMessage Example

Conceptual representation:

```python
AIMessage(
    content="LangChain connects applications to language models.",
    response_metadata={
        "model_name": "provider-model"
    },
    usage_metadata={
        "input_tokens": 20,
        "output_tokens": 12,
        "total_tokens": 32
    }
)
```

The actual message fields and metadata depend on the provider.

---

# PART 9 — STREAMING AND MESSAGE CHUNKS

## 25. AIMessageChunk

`AIMessageChunk` represents a partial AI response during streaming.

Instead of waiting for a complete response, the application receives chunks incrementally.

```text
               Model Generation
                      |
             +--------+--------+
             |        |        |
             v        v        v
           Chunk 1  Chunk 2  Chunk 3
             |        |        |
             +--------+--------+
                      |
                      v
              Complete AIMessage
```

### 25.1 Basic Streaming

```python
for chunk in model.stream(
    "Explain LangChain in detail."
):
    print(chunk.text, end="", flush=True)
```

### 25.2 Accumulate Chunks

Chunks can be combined to reconstruct the complete message.

```python
full_message = None

for chunk in model.stream(
    "Explain model inference."
):
    full_message = (
        chunk
        if full_message is None
        else full_message + chunk
    )

print(full_message)
```

### 25.3 Chunk vs Complete Message

| Feature               | AIMessageChunk    | AIMessage                                |
| --------------------- | ----------------- | ---------------------------------------- |
| Purpose               | Partial output    | Complete output                          |
| Streaming             | Yes               | Final accumulated message                |
| Content               | Incremental       | Complete                                 |
| Tool-call information | May be partial    | Parsed complete calls                    |
| Usage metadata        | May be incomplete | Usually available if provider returns it |

Do not assume every chunk contains a complete word, sentence, or JSON object.

### 25.4 Streaming Use Cases

- Real-time chat interfaces.
- AI coding assistants.
- Streaming summaries.
- Interactive document analysis.
- Long-form content generation.
- Incremental user feedback.

### 25.5 Async Streaming

```python
import asyncio

async def main():
    async for chunk in model.astream(
        "Explain asynchronous Python."
    ):
        print(chunk.text, end="", flush=True)

asyncio.run(main())
```

### 25.6 Event Streaming

```python
async def main():
    async for event in model.astream_events(
        "Explain model streaming.",
        version="v2"
    ):
        if event["event"] == "on_chat_model_start":
            print("Model started")

        elif event["event"] == "on_chat_model_stream":
            print(
                event["data"]["chunk"].text,
                end="",
                flush=True
            )

        elif event["event"] == "on_chat_model_end":
            print("\nModel completed")

asyncio.run(main())
```

Event streaming provides lifecycle information in addition to generated chunks.

---

# PART 10 — ASYNC AND BATCH MODEL EXECUTION

## 26. ainvoke()

`ainvoke()` provides asynchronous model execution.

```python
import asyncio

async def main():
    response = await model.ainvoke(
        "Explain asynchronous programming."
    )

    print(response.content)

asyncio.run(main())
```

Use it in asynchronous applications and I/O-bound workflows.

Prefer native asynchronous provider implementations when available. Some integrations adapt synchronous calls through an executor.

## 27. batch()

`batch()` executes multiple model inputs.

```python
questions = [
    "What is Python?",
    "What is JavaScript?",
    "What is LangChain?"
]

responses = model.batch(questions)

for response in responses:
    print(response.content)
```

The standard Runnable batch implementation commonly performs client-side concurrent calls. It is not necessarily the provider's native batch API.

### 27.1 Limit Concurrency

```python
responses = model.batch(
    questions,
    config={
        "max_concurrency": 3
    }
)
```

### 27.2 batch_as_completed()

Some model Runnables expose `batch_as_completed()`, which yields completed results as they become available.

```python
for index, response in model.batch_as_completed(
    questions
):
    print(index, response.content)
```

Results can arrive out of input order. Use the returned index to associate each response with its original input.

### 27.3 Async Batch

```python
async def main():
    responses = await model.abatch(
        questions,
        config={
            "max_concurrency": 3
        }
    )

    for response in responses:
        print(response.content)

asyncio.run(main())
```

### 27.4 Choosing an Execution Method

| Requirement                     | Method               |
| ------------------------------- | -------------------- |
| One synchronous request         | `invoke()`         |
| One asynchronous request        | `ainvoke()`        |
| Multiple synchronous requests   | `batch()`          |
| Multiple asynchronous requests  | `abatch()`         |
| Incremental synchronous output  | `stream()`         |
| Incremental asynchronous output | `astream()`        |
| Execution lifecycle events      | `astream_events()` |

---

# PART 11 — CONTEXT WINDOWS AND TOKENS

## 28. What Is a Token?

A token is a unit used by a language model to represent text or other model input/output data.

A token may represent:

- A complete word.
- Part of a word.
- Punctuation.
- Whitespace.
- A special token.
- A unit of multimodal input or output.

Example:

```text
Text:
LangChain models are powerful.

Possible tokenization:
["Lang", "Chain", " models", " are", " powerful", "."]
```

This is illustrative only. Actual tokenization depends on the model tokenizer.

## 29. Context Window

A context window is the maximum amount of input and output context a model can process in a request.

Conceptually:

```text
              Model Context Window
                       |
          +------------+------------+
          |                         |
          v                         v
      Input Tokens             Output Tokens
          |                         |
          +------------+------------+
                       |
                       v
               Total Context Budget
```

The exact accounting rules and limits vary by provider and model.

### 29.1 Context Window Includes

Depending on the model and API, the context may include:

- System instructions.
- Conversation history.
- Current user message.
- Retrieved documents.
- Tool descriptions.
- Tool results.
- Multimodal input.
- Generated output.

### 29.2 Context Window vs max_tokens

| Feature  | Context Window                   | max_tokens                                      |
| -------- | -------------------------------- | ----------------------------------------------- |
| Meaning  | Total supported context capacity | Output generation limit                         |
| Controls | Input and output capacity        | Response length                                 |
| Scope    | Model capability                 | Request configuration                           |
| Example  | Model context capacity           | Limit response to a configured number of tokens |

### 29.3 Context Window Management

Production applications should:

- Limit unnecessary conversation history.
- Retrieve relevant documents instead of passing entire collections.
- Remove redundant prompt content.
- Summarize older conversation history when appropriate.
- Track input token usage.
- Respect provider context limits.
- Reserve output capacity.

---

# PART 12 — TOKEN USAGE AND COST MANAGEMENT

## 30. usage_metadata

Chat models may expose token usage through the returned `AIMessage`.

```python
response = model.invoke(
    "Explain embeddings."
)

print(response.usage_metadata)
```

A typical structure may look like:

```python
{
    "input_tokens": 25,
    "output_tokens": 100,
    "total_tokens": 125,
    "input_token_details": {
        "audio": 0,
        "cache_read": 0
    },
    "output_token_details": {
        "reasoning": 0
    }
}
```

Actual fields depend on provider capabilities.

### 30.1 Important Usage Fields

| Field                    | Meaning                    |
| ------------------------ | -------------------------- |
| `input_tokens`         | Tokens consumed by input   |
| `output_tokens`        | Tokens generated           |
| `total_tokens`         | Total reported token usage |
| `input_token_details`  | Input usage breakdown      |
| `output_token_details` | Output usage breakdown     |

### 30.2 Calculate Estimated Cost

A simplified cost calculation:

\[
C =
\frac{T_{in}}{10^6}P_{in}
+
\frac{T_{out}}{10^6}P_{out}
\]

Where:

- \(T_{in}\) = input tokens.
- \(T_{out}\) = output tokens.
- \(P_{in}\) = provider price per million input tokens.
- \(P_{out}\) = provider price per million output tokens.

Example:

```python
def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float
) -> float:

    input_cost = (
        input_tokens / 1_000_000
    ) * input_price_per_million

    output_cost = (
        output_tokens / 1_000_000
    ) * output_price_per_million

    return input_cost + output_cost
```

The prices must come from the provider's current pricing information.

This calculation may need adjustments for cached tokens, reasoning tokens, image/audio processing, and other separately priced usage.

### 30.3 Usage Tracking

```python
response = model.invoke(
    "Explain RAG architecture."
)

usage = response.usage_metadata or {}

input_tokens = usage.get("input_tokens", 0)
output_tokens = usage.get("output_tokens", 0)
total_tokens = usage.get("total_tokens", 0)

print("Input:", input_tokens)
print("Output:", output_tokens)
print("Total:", total_tokens)
```

Do not assume every integration returns complete usage information.

---

# PART 13 — MODEL BINDING AND CONFIGURATION

## 31. bind()

`bind()` creates a Runnable with additional keyword arguments attached.

```python
configured_model = model.bind(
    stop=["END"]
)
```

The bound parameters are supplied when the model executes.

Example:

```python
response = configured_model.invoke(
    "Generate a short explanation."
)
```

Supported arguments depend on the underlying integration.

## 32. with_config()

`with_config()` attaches Runnable execution configuration.

```python
configured_model = model.with_config(
    run_name="documentation-model",
    tags=["learning", "documentation"]
)
```

This is useful for tracing and execution organization.

## 33. with_retry()

`with_retry()` wraps a model Runnable with retry behavior.

```python
reliable_model = model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)
```

Retry only eligible transient failures.

Provider integrations may also have their own built-in retry configuration through `max_retries`.

Avoid blindly stacking multiple retry layers because this can multiply attempts and increase total latency.

## 34. with_fallbacks()

A model can use a fallback model when a handled exception occurs.

```python
from langchain.chat_models import init_chat_model

primary_model = init_chat_model(
    "openai:gpt-4.1-mini"
)

fallback_model = init_chat_model(
    "anthropic:claude-sonnet-4-6"
)

resilient_model = primary_model.with_fallbacks(
    [fallback_model]
)
```

Fallbacks require compatible input/output behavior and deliberate exception handling.

## 35. Model Copy and Reconfiguration

Some model implementations expose model-copy functionality for creating a modified instance without mutating the original.

```python
updated_model = model.model_copy(
    update={
        "temperature": 0.2
    }
)
```

Availability and supported updates depend on the concrete model implementation.

Do not assume arbitrary internal fields can be changed safely.

---

# PART 14 — MODEL PROFILES AND CAPABILITY DETECTION

## 36. What Is a Model Profile?

A model profile describes supported capabilities and characteristics of a model.

A profile may contain information such as:

- Maximum input tokens.
- Image input support.
- Audio input support.
- Video input support.
- Tool-calling support.
- Structured-output support.
- Reasoning output support.
- Supported reasoning effort levels.

Model profiles are a beta feature, so their fields and format may change.

## 37. Accessing Model Profiles

```python
model = init_chat_model(
    "openai:gpt-4.1-mini"
)

profile = model.profile

print(profile)
```

Some fields may be absent.

Use defensive access:

```python
profile = model.profile or {}

supports_tools = profile.get(
    "tool_calling",
    False
)

supports_images = profile.get(
    "image_inputs",
    False
)

max_input_tokens = profile.get(
    "max_input_tokens"
)
```

### 37.1 Capability-Based Routing

Instead of assuming every model supports the same features, inspect capabilities when available.

```python
def supports_tool_calling(model) -> bool:
    profile = model.profile or {}

    return profile.get(
        "tool_calling",
        False
    )
```

Example:

```python
if supports_tool_calling(model):
    print("Model profile reports tool-calling support.")
else:
    print("Choose another model for this workflow.")
```

A profile is useful metadata, not an absolute guarantee. Validate actual provider and model behavior.

### 37.2 Why Model Profiles Matter

They help applications:

- Select compatible models.
- Avoid unsupported modalities.
- Check context constraints.
- Choose structured-output strategies.
- Build model selection interfaces.
- Apply capability-aware routing.

---

# PART 15 — TOOL CALLING

## 38. What Is Tool Calling?

Tool calling allows a model to request that an application execute an external function.

Examples:

- Database queries.
- Weather lookups.
- Search operations.
- File operations.
- API requests.
- Calculations.
- Business operations.

The model generally does not execute your application function by itself. It generates a structured request that the application or agent runtime must handle.

## 39. Tool Calling Architecture

```text
                User Request
                      |
                      v
                   Chat Model
                      |
                      v
             Tool Call Decision
                      |
               +------+------+
               |             |
               v             v
          Normal Answer   Tool Request
                              |
                              v
                        Tool Execution
                              |
                              v
                          ToolMessage
                              |
                              v
                          Chat Model
                              |
                              v
                         Final Answer
```

## 40. bind_tools()

`bind_tools()` makes tool definitions available to a compatible chat model.

Example:

```python
from langchain.chat_models import init_chat_model
from langchain.tools import tool

model = init_chat_model(
    "openai:gpt-4.1-mini"
)

@tool
def get_weather(location: str) -> str:
    """Get the weather for a location."""
    return f"Weather information for {location}"

model_with_tools = model.bind_tools([
    get_weather
])

response = model_with_tools.invoke(
    "What is the weather in Mumbai?"
)

print(response.tool_calls)
```

The model may return a tool-call request.

### 40.1 Tool Call Structure

A parsed tool call can look like:

```python
{
    "name": "get_weather",
    "args": {
        "location": "Mumbai"
    },
    "id": "call_123"
}
```

Important fields:

| Field    | Meaning                     |
| -------- | --------------------------- |
| `name` | Requested tool name         |
| `args` | Generated arguments         |
| `id`   | Unique tool-call identifier |

### 40.2 Tool Calling Does Not Automatically Execute Tools

When a model is used standalone, your application must execute the requested tool and send its result back to the model.

An agent framework can manage this loop.

### 40.3 Manual Tool Execution

```python
from langchain.chat_models import init_chat_model
from langchain.tools import tool

model = init_chat_model(
    "openai:gpt-4.1-mini"
)

@tool
def get_weather(location: str) -> str:
    """Get weather for a location."""
    return f"It is sunny in {location}."

tools = [get_weather]

tools_by_name = {
    tool.name: tool
    for tool in tools
}

model_with_tools = model.bind_tools(tools)

messages = [
    {
        "role": "user",
        "content": "What is the weather in Delhi?"
    }
]

ai_message = model_with_tools.invoke(messages)

messages.append(ai_message)

for tool_call in ai_message.tool_calls:
    selected_tool = tools_by_name[
        tool_call["name"]
    ]

    tool_result = selected_tool.invoke(
        tool_call
    )

    messages.append(tool_result)

final_response = model_with_tools.invoke(
    messages
)

print(final_response.content)
```

This example demonstrates the manual tool loop for a simple workflow.

### 40.4 Tool Calling vs Agent

| Tool Calling                           | Agent                                   |
| -------------------------------------- | --------------------------------------- |
| Model generates tool requests          | Model participates in an execution loop |
| Application may execute tools manually | Agent runtime manages tool execution    |
| More direct control                    | Higher-level orchestration              |
| Useful for fixed workflows             | Useful for dynamic multi-step tasks     |

### 40.5 Tool Calling Security

Never trust generated arguments blindly.

Implement:

- Input validation.
- Authentication.
- Authorization.
- Permission checks.
- Rate limits.
- Execution timeouts.
- Audit logging.
- Human approval for sensitive actions.
- Strict allowlists for executable operations.

The model's tool call is a request, not authorization.

---

# PART 16 — STRUCTURED OUTPUT FROM MODELS

## 41. with_structured_output()

Compatible chat models can generate output matching a defined schema.

```python
from pydantic import BaseModel, Field

class Product(BaseModel):
    name: str = Field(
        description="Product name"
    )

    price: float = Field(
        description="Product price"
    )

    category: str = Field(
        description="Product category"
    )
```

Bind the schema:

```python
structured_model = model.with_structured_output(
    Product
)

result = structured_model.invoke(
    "Extract product details: Mechanical keyboard, price 2500, category electronics."
)

print(result)
```

The returned object is validated according to the selected schema and method, subject to provider and integration behavior.

### 41.1 Structured Output Methods

Common methods include:

| Method               | Concept                                                 |
| -------------------- | ------------------------------------------------------- |
| `json_schema`      | Provider-native structured output                       |
| `function_calling` | Uses a tool/function-call schema                        |
| `json_mode`        | Requests JSON output without the same schema guarantees |

Supported methods vary by provider.

### 41.2 include_raw

Use `include_raw=True` when you need both the raw model message and parsed output.

```python
structured_model = model.with_structured_output(
    Product,
    include_raw=True
)

result = structured_model.invoke(
    "Extract product information from the text."
)

raw_message = result["raw"]
parsed_result = result["parsed"]
parsing_error = result["parsing_error"]
```

This is useful for:

- Debugging.
- Usage tracking.
- Provider metadata inspection.
- Validation diagnostics.

### 41.3 Structured Output vs Output Parsers

| Feature                 | `with_structured_output()`            | Output Parser                                 |
| ----------------------- | --------------------------------------- | --------------------------------------------- |
| Purpose                 | Request schema-constrained model output | Transform model output                        |
| Provider-native support | Available when supported                | Not inherently required                       |
| Pydantic validation     | Supported                               | Depends on parser                             |
| Raw message access      | Available with `include_raw`          | Depends on pipeline                           |
| Provider dependence     | Method support varies                   | Parser interface is more provider-independent |

For more detail, see the previous documentation chapter: `06-output-parsers-and-structured-output.md`.

---

# PART 17 — MULTIMODAL MODELS

## 42. What Is Multimodality?

Multimodal models can process or generate more than one type of data.

Modalities include:

- Text.
- Images.
- Audio.
- Video.
- Documents.
- Other structured content.

```text
                 Multimodal Model
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
         Text         Images         Audio
          |             |             |
          +-------------+-------------+
                        |
                        v
                 Model Processing
                        |
                        v
                 Generated Output
```

Not every model supports every modality.

## 43. Standard Content Blocks

LangChain supports standardized content representations for compatible models.

A message may contain a list of content blocks rather than a single text string.

Conceptual example:

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Describe this image."
        },
        {
            "type": "image",
            "url": "https://example.com/image.jpg"
        }
    ]
)
```

The model must support image input, and the provider may impose URL, file, size, or MIME-type requirements.

## 44. Image Input

A multimodal model may receive an image together with text.

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Describe the objects in this image."
        },
        {
            "type": "image",
            "url": "https://example.com/sample.jpg"
        }
    ]
)

response = model.invoke([message])

print(response.content)
```

The example requires a model integration that supports the standard image content format.

### Image Use Cases

- Image captioning.
- Visual question answering.
- Screenshot understanding.
- Document image analysis.
- Visual product inspection.
- Diagram interpretation.

## 45. Audio Input

Compatible models can process audio content.

Typical audio tasks:

- Speech recognition.
- Audio understanding.
- Transcription.
- Audio classification.
- Speech-based question answering.

The exact content-block structure depends on the standard message protocol and provider integration.

## 46. Audio Output

Some models can generate audio output.

Possible use cases:

- Text-to-speech.
- Voice assistants.
- Audio responses.
- Speech generation.

Applications should inspect returned content blocks and handle audio MIME types, binary data, and delivery appropriately.

## 47. Video Input

Some multimodal integrations support video input.

A video can be represented through a sequence of frames or provider-specific video content blocks.

Typical applications:

- Video summarization.
- Event understanding.
- Scene description.
- Temporal question answering.
- Video analysis.

Video support is especially provider-dependent. Check the model's integration documentation before implementing it.

## 48. Multimodal Output Inspection

```python
response = model.invoke(
    "Describe the image."
)

for block in response.content_blocks:
    block_type = block.get("type")

    if block_type == "text":
        print(block.get("text"))

    elif block_type == "image":
        print("Image output received")

    elif block_type == "audio":
        print("Audio output received")

    else:
        print("Other block:", block_type)
```

This example illustrates content-block inspection. Actual block types and fields depend on the provider and model.

---

# PART 18 — MODEL REASONING

## 49. Reasoning-Capable Models

Some models are optimized for tasks requiring more extensive reasoning.

Examples of suitable workloads:

- Complex coding problems.
- Mathematical problem solving.
- Multi-step analysis.
- Planning.
- Complex debugging.
- Scientific reasoning.

Reasoning-capable models may expose:

- Reasoning effort settings.
- Reasoning token usage.
- Reasoning content blocks.
- Additional model-specific parameters.

### 49.1 Reasoning Effort

```python
response = model.invoke(
    "Analyze the trade-offs between SQL and NoSQL.",
    reasoning_effort="high"
)
```

This works only when the selected model and integration support the parameter.

### 49.2 Reasoning vs Final Answer

Conceptually:

```text
                User Input
                    |
                    v
                Model
                    |
             Internal Processing
                    |
                    v
               Final Answer
```

Do not assume the model exposes all internal reasoning.

Some providers may return separate reasoning-related metadata or content blocks, while others expose only the final answer.

### 49.3 Reasoning Token Usage

When available:

```python
response = model.invoke(
    "Solve a complex mathematical problem."
)

usage = response.usage_metadata or {}

output_details = usage.get(
    "output_token_details",
    {}
)

reasoning_tokens = output_details.get(
    "reasoning",
    0
)

print(reasoning_tokens)
```

Reasoning token accounting is provider-dependent.

---

# PART 19 — MODEL SELECTION AND ROUTING

## 50. Why Model Selection Matters

Different models have different strengths and limitations.

Important selection dimensions:

- Accuracy.
- Reasoning capability.
- Latency.
- Context window.
- Tool calling.
- Structured output.
- Multimodal support.
- Reliability.
- Availability.
- Cost.
- Deployment requirements.

## 51. Model Selection Matrix

| Workload                | Important model capabilities               |
| ----------------------- | ------------------------------------------ |
| Classification          | Consistent structured responses            |
| Information extraction  | Structured output and validation           |
| RAG                     | Instruction following and context handling |
| Complex coding          | Reasoning and code generation              |
| Image analysis          | Image input                                |
| Speech assistant        | Audio input/output                         |
| Agent workflows         | Reliable tool calling                      |
| Large document analysis | Large context window                       |
| High-volume processing  | Throughput, latency, and cost efficiency   |

Do not select a model based only on benchmark scores.

Evaluate it on your actual application workload.

## 52. Model Routing

Model routing chooses a model based on request requirements.

```text
                User Request
                     |
                     v
               Task Classifier
                     |
           +---------+---------+
           |         |         |
           v         v         v
       Simple     Complex   Multimodal
           |         |         |
           v         v         v
       Small      Advanced   Vision
       Model       Model     Model
           |         |         |
           +---------+---------+
                     |
                     v
                 Response
```

### 52.1 Simple Routing Example

```python
from langchain_core.runnables import RunnableBranch

simple_model = init_chat_model(
    "openai:gpt-4.1-mini"
)

advanced_model = init_chat_model(
    "anthropic:claude-sonnet-4-6"
)

router = RunnableBranch(
    (
        lambda data: data["complexity"] == "simple",
        simple_model
    ),
    advanced_model
)

response = router.invoke({
    "complexity": "simple",
    "question": "Explain Python lists."
})
```

The model Runnables receive the mapping as input, so in a real application, add a mapping stage to extract the question before invoking them.

### 52.2 Cost-Aware Routing

A routing system may use:

- Task complexity.
- Estimated input tokens.
- Required capabilities.
- Latency target.
- Cost budget.
- Provider availability.

A robust router should have deterministic rules and an explicit fallback strategy.

---

# PART 20 — MODEL RELIABILITY

## 53. Common Model Failures

| Failure                   | Possible cause                        | Response                            |
| ------------------------- | ------------------------------------- | ----------------------------------- |
| Authentication error      | Invalid API key                       | Fix credentials                     |
| Rate limit                | Too many requests                     | Throttle and retry appropriately    |
| Timeout                   | Slow provider response                | Adjust deadline or fallback         |
| Context overflow          | Input exceeds model capacity          | Reduce or summarize context         |
| Invalid request           | Unsupported parameter                 | Correct configuration               |
| Model unavailable         | Provider outage                       | Use compatible fallback             |
| Empty response            | Provider or generation issue          | Inspect response metadata           |
| Incomplete stream         | Connection interruption               | Detect incomplete generation        |
| Structured output failure | Schema or generation mismatch         | Validate and handle parsing failure |
| Tool-call failure         | Invalid arguments or unavailable tool | Validate and handle tool errors     |

## 54. Retry and Fallback Architecture

```text
               Model Request
                     |
                     v
                Primary Model
                     |
             +-------+-------+
             |               |
          Success          Failure
             |               |
             v               v
          Response        Retry Policy
                              |
                       +------+------+
                       |             |
                    Success       Exhausted
                       |             |
                       v             v
                    Response     Fallback Model
                                     |
                              +------+------+
                              |             |
                           Success        Failure
                              |             |
                              v             v
                           Response       Error
```

### 54.1 Resilient Model Example

```python
primary_model = init_chat_model(
    "openai:gpt-4.1-mini",
    timeout=30,
    max_retries=2
)

fallback_model = init_chat_model(
    "anthropic:claude-sonnet-4-6",
    timeout=30,
    max_retries=2
)

resilient_model = (
    primary_model
    .with_fallbacks([
        fallback_model
    ])
)
```

This example assumes both integrations are installed and credentials are configured.

### 54.2 Reliability Best Practices

- Set request deadlines.
- Configure reasonable timeouts.
- Use bounded retries.
- Retry transient errors only.
- Handle incomplete streams.
- Validate structured outputs.
- Use compatible fallbacks.
- Track provider-specific failure rates.
- Apply rate limiting.
- Monitor latency and usage.

---

# PART 21 — MODEL CACHING

## 55. What Is Model Caching?

Caching avoids repeated model calls when an equivalent request can reuse a previous response.

Potential benefits:

- Reduced latency.
- Lower provider usage.
- Lower cost.
- Reduced repeated computation.

Caching behavior depends on the cache implementation and model integration.

### 55.1 In-Memory Cache

```python
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

set_llm_cache(
    InMemoryCache()
)
```

The cache is process-local and generally not durable across restarts.

### 55.2 Production Cache Considerations

Before enabling caching, define:

- Cache key construction.
- Model identity.
- Model parameters.
- Prompt version.
- User or tenant isolation.
- TTL.
- Cache invalidation.
- Privacy constraints.
- Whether the operation is deterministic enough to cache.

A cache key must account for all request fields that can change the response.

Never share cached private responses across users or tenants without explicit authorization and isolation.

---

# PART 22 — PRODUCTION MODEL ARCHITECTURE

## 56. Production Model Integration

A production application should not directly scatter provider calls across every route and service.

Prefer a centralized model layer.

```text
                 Application
                      |
                      v
                Model Service
                      |
                      v
               Model Router
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Provider A  Provider B  Local Model
          |           |           |
          +-----------+-----------+
                      |
                      v
                Model Response
                      |
                      v
               Output Validation
                      |
                      v
                Application
```

## 57. Suggested Project Structure

```text
app/
│
├── config/
│   ├── settings.py
│   └── model_config.py
│
├── models/
│   ├── factory.py
│   ├── providers.py
│   ├── router.py
│   ├── profiles.py
│   └── exceptions.py
│
├── services/
│   ├── model_service.py
│   ├── generation_service.py
│   └── usage_service.py
│
├── schemas/
│   ├── model_request.py
│   └── model_response.py
│
├── observability/
│   ├── tracing.py
│   └── metrics.py
│
└── main.py
```

## 58. Centralized Model Factory

`models/factory.py`

```python
from functools import lru_cache

from langchain.chat_models import init_chat_model


@lru_cache(maxsize=8)
def get_model(
    provider: str,
    model_name: str
):
    model_id = f"{provider}:{model_name}"

    return init_chat_model(
        model_id,
        timeout=30,
        max_retries=2
    )
```

Example:

```python
model = get_model(
    "openai",
    "gpt-4.1-mini"
)

response = model.invoke(
    "Explain backend architecture."
)
```

The cache here reuses initialized model objects within the process. It is not a response cache.

For production, validate provider/model identifiers against an allowlist instead of accepting arbitrary model names from users.

## 59. Model Service

`services/model_service.py`

```python
from app.models.factory import get_model


class ModelService:

    def __init__(
        self,
        provider: str,
        model_name: str
    ):
        self.model = get_model(
            provider,
            model_name
        )

    def generate(
        self,
        prompt: str
    ) -> str:

        response = self.model.invoke(
            prompt
        )

        return response.text

    async def generate_async(
        self,
        prompt: str
    ) -> str:

        response = await self.model.ainvoke(
            prompt
        )

        return response.text
```

This keeps provider initialization separate from business logic.

## 60. Production Configuration

Example `.env`:

```env
DEFAULT_MODEL_PROVIDER=openai
DEFAULT_MODEL_NAME=gpt-4.1-mini

MODEL_TIMEOUT=30
MODEL_MAX_RETRIES=2

OPENAI_API_KEY=your-api-key
ANTHROPIC_API_KEY=your-api-key
```

Example configuration:

```python
import os

MODEL_PROVIDER = os.getenv(
    "DEFAULT_MODEL_PROVIDER",
    "openai"
)

MODEL_NAME = os.getenv(
    "DEFAULT_MODEL_NAME",
    "gpt-4.1-mini"
)

MODEL_TIMEOUT = int(
    os.getenv("MODEL_TIMEOUT", "30")
)

MODEL_MAX_RETRIES = int(
    os.getenv("MODEL_MAX_RETRIES", "2")
)
```

Validate configuration during application startup.

## 61. Production Monitoring

Track the following:

| Metric              | Why it matters           |
| ------------------- | ------------------------ |
| Request count       | Model workload           |
| Input tokens        | Prompt and context usage |
| Output tokens       | Generation usage         |
| Total tokens        | Overall consumption      |
| Latency             | User experience          |
| Time to first token | Streaming responsiveness |
| Error rate          | Reliability              |
| Timeout rate        | Provider performance     |
| Retry count         | Instability              |
| Fallback count      | Primary provider health  |
| Estimated cost      | Budget management        |
| Cache hit rate      | Cache effectiveness      |

Do not log API keys, full confidential prompts, or sensitive user data unnecessarily.

---

# PART 23 — MODEL TESTING

## 62. Why Test Models?

Model behavior can vary across:

- Providers.
- Model versions.
- Prompt versions.
- Sampling settings.
- Context lengths.
- Data distributions.

A successful API response does not guarantee a correct application result.

## 63. Unit Testing with Fake Chat Models

LangChain provides fake chat models for testing.

Example:

```python
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel
)

model = FakeListChatModel(
    responses=[
        "LangChain is a framework for building LLM applications."
    ]
)

response = model.invoke(
    "What is LangChain?"
)

print(response.content)
```

This avoids a real provider request.

## 64. Testing Model Output

Test:

- Expected output type.
- Non-empty content.
- Required fields.
- Structured schema validity.
- Tool-call names.
- Tool-call arguments.
- Error handling.
- Timeout behavior.
- Fallback behavior.

## 65. Model Evaluation

For production systems, evaluate more than whether a response was generated.

Possible evaluation dimensions:

| Metric          | Description                                     |
| --------------- | ----------------------------------------------- |
| Accuracy        | Correctness of output                           |
| Relevance       | Relationship to user query                      |
| Faithfulness    | Grounding in provided context                   |
| Completeness    | Coverage of expected information                |
| Latency         | Response time                                   |
| Cost            | Resource consumption                            |
| Format validity | Compliance with output schema                   |
| Safety          | Compliance with application safety requirements |

Use representative datasets and repeatable evaluation criteria.

---

# PART 24 — COMMON MISTAKES

## 66. Mistakes to Avoid

### Mistake 1: Confusing LLMs and Chat Models

Traditional LLM interfaces generally use strings, while chat models use messages.

Use chat models for modern conversational workflows.

### Mistake 2: Assuming Every Provider Supports Every Parameter

Parameters such as temperature, top-p, stop sequences, and reasoning effort are provider-dependent.

Check the integration reference.

### Mistake 3: Hardcoding API Keys

Never commit provider credentials to GitHub.

Use environment variables or a secrets manager.

### Mistake 4: Confusing Context Window with Output Token Limit

The context window describes the model's overall capacity. `max_tokens` limits generation output when supported.

### Mistake 5: Assuming the Model Remembers Previous Requests

Independent model invocations do not automatically share durable conversation history.

Pass messages explicitly or use a suitable history/state mechanism.

### Mistake 6: Assuming Tool Calls Execute Automatically

A standalone model returns tool-call requests. Your application must execute them, or an agent runtime must manage execution.

### Mistake 7: Treating Model Output as Trusted Data

Validate model-generated arguments and structured output before using them in business logic.

### Mistake 8: Ignoring Token Usage

Large prompts, retrieved context, and long responses can increase cost and latency.

### Mistake 9: Assuming Every Model Supports Multimodality

Check image, audio, video, and document support for the exact provider/model combination.

### Mistake 10: Assuming Streaming Always Produces Text Chunks

Streaming may include tool-call fragments, reasoning blocks, multimodal content, and metadata.

### Mistake 11: Using Excessive Retries

Retries can increase latency, duplicate side effects, and amplify provider overload.

### Mistake 12: Selecting Models Only by Benchmark

Evaluate actual application quality, reliability, latency, and cost.

### Mistake 13: Logging Sensitive Data

Tracing should be designed with privacy, access control, retention, and data minimization in mind.

---

# PART 25 — MODEL SELECTION: PRACTICAL DECISION FRAMEWORK

## 67. How to Choose a Model

Use a systematic selection process.

### Step 1: Define the Task

Examples:

- RAG question answering.
- Code generation.
- Classification.
- Extraction.
- Agent tool calling.
- Image understanding.

### Step 2: Identify Required Capabilities

Examples:

- Tool calling.
- Structured output.
- Large context.
- Image input.
- Audio input.
- Streaming.

### Step 3: Define Constraints

Examples:

- Latency.
- Cost.
- Throughput.
- Data residency.
- Deployment environment.
- Provider availability.

### Step 4: Evaluate Candidate Models

Test each candidate using the same dataset and prompts.

### Step 5: Measure Performance

Compare:

- Quality.
- Token usage.
- Latency.
- Failure rate.
- Cost.
- Capability compatibility.

### Step 6: Deploy with Monitoring

Monitor production performance and periodically reevaluate model choices.

## 68. Model Selection Checklist

- [ ] Does the model support the required task?
- [ ] Does it support the required context size?
- [ ] Does it support tool calling if needed?
- [ ] Does it support structured output if needed?
- [ ] Does it support required modalities?
- [ ] Does it meet latency requirements?
- [ ] Is the pricing acceptable?
- [ ] Does it meet privacy and compliance requirements?
- [ ] Is a fallback available?
- [ ] Have representative tests been run?

---

# PART 26 — INTERVIEW QUESTIONS AND ANSWERS

## 69. Basic Questions

### Q1. What is a language model?

A language model is a machine learning model that processes language-related input and generates predictions or output, such as text, structured responses, or other supported modalities.

### Q2. What is a chat model in LangChain?

A chat model is a language model abstraction that accepts messages and returns an AI message.

### Q3. What is BaseChatModel?

It is the core abstract class used by LangChain chat model integrations.

### Q4. What is init_chat_model()?

It is a factory function used to initialize chat models from supported provider integrations.

### Q5. What is the difference between a provider and a model?

A provider exposes or hosts models. A model is a specific model implementation or identifier offered through that provider.

### Q6. What is AIMessage?

It is the standardized message object returned by a chat model. It can contain content, tool calls, metadata, and token usage.

### Q7. What is HumanMessage?

It represents user-provided content in a chat conversation.

### Q8. What is SystemMessage?

It represents instructions that define the model's behavior and context.

### Q9. What is ToolMessage?

It represents the result of executing a tool and is associated with a tool-call identifier.

### Q10. What is AIMessageChunk?

It represents a partial AI response received during streaming.

## 70. Intermediate Questions

### Q11. Difference between invoke() and stream()?

`invoke()` returns the completed response. `stream()` yields response chunks incrementally.

### Q12. Difference between chat models and traditional LLMs?

Chat models use message-based input and output. Traditional LLM interfaces generally use string input and output.

### Q13. What is a context window?

It is the maximum context capacity a model supports for processing input and generating output.

### Q14. What is temperature?

Temperature controls the randomness of token selection, subject to model and provider behavior.

### Q15. What is top-p?

Top-p is nucleus sampling, which limits sampling to a set of tokens whose cumulative probability reaches a configured threshold.

### Q16. What is max_tokens?

It limits the generated output length when supported by the model integration.

### Q17. What is usage_metadata?

It contains standardized token usage information returned by a model when available.

### Q18. What is bind_tools()?

It binds tool definitions to a compatible model so the model can generate structured tool-call requests.

### Q19. What is model fallback?

It is the use of an alternative model when the primary model fails with a configured exception.

### Q20. What is model caching?

It reuses compatible previous results to reduce repeated model execution.

## 71. Advanced Questions

### Q21. Does LangChain execute a tool automatically after bind_tools()?

No. A standalone model generates tool-call requests. The application or an agent runtime must execute them.

### Q22. How does LangChain standardize different providers?

It provides common model and message abstractions while provider integrations translate between LangChain's interface and provider-specific APIs.

### Q23. What is the difference between AIMessage and AIMessageChunk?

`AIMessage` represents a complete response. `AIMessageChunk` represents an incremental portion of a response.

### Q24. How do you estimate model cost?

Use input and output token usage together with the provider's applicable pricing rates, accounting for cached and modality-specific usage where relevant.

### Q25. How would you select between multiple models?

Evaluate capabilities, context requirements, accuracy, latency, cost, reliability, and deployment constraints.

### Q26. How do you implement model-level resilience?

Use timeouts, bounded retries, compatible fallbacks, error classification, monitoring, and request deadlines.

### Q27. Why is provider portability not complete?

Providers differ in parameters, model capabilities, tool-calling behavior, structured output, multimodal formats, and response metadata.

### Q28. What is a model profile?

It is capability metadata exposed by some LangChain model integrations, such as context limits and support for tools or modalities.

### Q29. How do you test model workflows without API calls?

Use fake chat models, mocks, deterministic transformations, and isolated integration tests.

### Q30. How do you prevent model context overflow?

Limit history, retrieve relevant documents, remove redundant instructions, summarize older content, and monitor input token usage.

## 72. Expert-Level Questions

### Q31. How would you design a multi-provider model gateway?

Create a centralized model factory, provider configuration layer, capability registry, routing policy, retry/fallback strategy, and unified observability.

### Q32. How would you implement cost-aware model routing?

Estimate request complexity and token requirements, select a compatible model based on quality and budget constraints, and monitor actual cost and quality.

### Q33. How would you design a multimodal RAG system?

Use modality-aware ingestion, appropriate preprocessing, modality-compatible embeddings or retrieval methods, multimodal model input, and source-grounded output validation.

### Q34. How would you handle partial streaming failures?

Track stream completion, detect incomplete responses when supported, preserve request context, apply bounded retries where safe, and avoid presenting truncated output as a complete answer.

### Q35. How do you secure model tool calling?

Use strict tool allowlists, schema validation, authentication, authorization, least privilege, audit logging, and approval for sensitive actions.

### Q36. How would you optimize high-volume model inference?

Use bounded concurrency, batching where appropriate, caching, prompt optimization, model routing, token budgets, and provider-aware rate limiting.

---

# PART 27 — PRACTICE EXERCISES

## 73. Beginner Exercises

- [ ] Initialize a model using `init_chat_model()`.
- [ ] Initialize a provider-specific chat model.
- [ ] Invoke a model using a string.
- [ ] Invoke a model using message objects.
- [ ] Create a SystemMessage and HumanMessage.
- [ ] Inspect an AIMessage.
- [ ] Configure temperature.
- [ ] Configure maximum output tokens.
- [ ] Execute a model asynchronously.
- [ ] Execute a batch of model requests.

## 74. Intermediate Exercises

- [ ] Implement synchronous streaming.
- [ ] Implement asynchronous streaming.
- [ ] Accumulate AIMessageChunk objects.
- [ ] Inspect token usage.
- [ ] Implement token-based cost estimation.
- [ ] Implement model fallback.
- [ ] Configure model retries.
- [ ] Bind a tool to a chat model.
- [ ] Implement a manual tool execution loop.
- [ ] Generate Pydantic structured output.
- [ ] Inspect model profile capabilities.

## 75. Advanced Exercises

- [ ] Build a multi-provider model factory.
- [ ] Implement cost-aware model routing.
- [ ] Build a multimodal image question-answering workflow.
- [ ] Build a model service for FastAPI.
- [ ] Add request deadlines and timeout handling.
- [ ] Add token and cost monitoring.
- [ ] Implement a response cache with tenant isolation.
- [ ] Evaluate multiple models against the same dataset.
- [ ] Build a streaming frontend integration.
- [ ] Implement a resilient model gateway.

## 76. Expert Challenges

### Challenge 1: Multi-Provider Gateway

Create a model gateway that supports multiple providers, centralized configuration, model allowlists, and fallback behavior.

### Challenge 2: Cost-Aware Routing

Build a router that chooses models based on estimated complexity, capability requirements, and cost limits.

### Challenge 3: Multimodal Assistant

Create an application that accepts text and images, routes requests to a compatible model, and handles multimodal output.

### Challenge 4: Production Model Observability

Track token usage, latency, model identity, retry count, fallback count, and error rate for every model request.

### Challenge 5: Model Evaluation Framework

Create a benchmark dataset and compare candidate models for quality, latency, cost, and reliability.

---

# PART 28 — REVISION CHECKLIST

## 77. Model Fundamentals

- [ ] Language models
- [ ] Chat models
- [ ] Traditional LLMs
- [ ] BaseLanguageModel
- [ ] BaseChatModel
- [ ] Provider integrations
- [ ] Model factory
- [ ] Model initialization

## 78. Model Execution

- [ ] `invoke()`
- [ ] `ainvoke()`
- [ ] `batch()`
- [ ] `abatch()`
- [ ] `batch_as_completed()`
- [ ] `stream()`
- [ ] `astream()`
- [ ] `astream_events()`

## 79. Messages

- [ ] SystemMessage
- [ ] HumanMessage
- [ ] AIMessage
- [ ] ToolMessage
- [ ] AIMessageChunk
- [ ] Message roles
- [ ] Message content
- [ ] Content blocks
- [ ] Response metadata
- [ ] Usage metadata

## 80. Model Parameters

- [ ] Temperature
- [ ] Top-p
- [ ] max_tokens
- [ ] Stop sequences
- [ ] Frequency penalty
- [ ] Presence penalty
- [ ] Timeout
- [ ] Maximum retries
- [ ] Reasoning effort

## 81. Advanced Model Capabilities

- [ ] Tool calling
- [ ] `bind_tools()`
- [ ] Structured output
- [ ] `with_structured_output()`
- [ ] Model profiles
- [ ] Capability detection
- [ ] Multimodal input
- [ ] Multimodal output
- [ ] Reasoning-capable models
- [ ] Model routing
- [ ] Model fallback
- [ ] Model caching

## 82. Production Engineering

- [ ] Centralized model factory
- [ ] Provider configuration
- [ ] Secret management
- [ ] Token monitoring
- [ ] Cost estimation
- [ ] Request deadlines
- [ ] Retry strategy
- [ ] Fallback strategy
- [ ] Rate limiting
- [ ] Testing
- [ ] Model evaluation
- [ ] Observability
- [ ] Security

---

# PART 29 — QUICK REFERENCE

## 83. Important Imports

```python
from langchain.chat_models import init_chat_model

from langchain.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langchain_core.language_models import (
    BaseLanguageModel
)

from langchain_core.language_models.chat_models import (
    BaseChatModel
)

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel
)
```

## 84. Important Model Methods

| Method                       | Purpose                         |
| ---------------------------- | ------------------------------- |
| `invoke()`                 | Synchronous model execution     |
| `ainvoke()`                | Asynchronous model execution    |
| `batch()`                  | Multiple synchronous requests   |
| `abatch()`                 | Multiple asynchronous requests  |
| `batch_as_completed()`     | Results as requests finish      |
| `stream()`                 | Incremental synchronous output  |
| `astream()`                | Incremental asynchronous output |
| `astream_events()`         | Asynchronous execution events   |
| `bind()`                   | Bind additional model arguments |
| `bind_tools()`             | Bind tool definitions           |
| `with_structured_output()` | Request schema-based output     |
| `with_retry()`             | Add retry behavior              |
| `with_fallbacks()`         | Add fallback models             |
| `with_config()`            | Attach Runnable configuration   |

## 85. Important Message Attributes

| Attribute              | Purpose                       |
| ---------------------- | ----------------------------- |
| `content`            | Message content               |
| `text`               | Text projection               |
| `content_blocks`     | Standardized content blocks   |
| `tool_calls`         | Parsed tool requests          |
| `invalid_tool_calls` | Invalid tool-call information |
| `usage_metadata`     | Token usage                   |
| `response_metadata`  | Provider response metadata    |
| `id`                 | Message identifier            |

---

# 86. Final Mental Model

```text
                  LANGCHAIN MODELS
                         |
             +-----------+-----------+
             |                       |
             v                       v
         Chat Models             Traditional LLMs
             |
             v
        BaseChatModel
             |
    +--------+---------+
    |        |         |
    v        v         v
  Models  Messages  Capabilities
    |        |         |
    |        |         +---- Tool Calling
    |        |         +---- Structured Output
    |        |         +---- Multimodal
    |        |         +---- Reasoning
    |        |
    |        +---- SystemMessage
    |        +---- HumanMessage
    |        +---- AIMessage
    |        +---- ToolMessage
    |        +---- AIMessageChunk
    |
    +---- invoke
    +---- ainvoke
    +---- batch
    +---- abatch
    +---- stream
    +---- astream
    +---- astream_events
    |
    v
 Model Configuration
    |
    +---- Temperature
    +---- max_tokens
    +---- top_p
    +---- Timeout
    +---- Retries
    +---- Reasoning Effort
    |
    v
 Production Engineering
    |
    +---- Model Routing
    +---- Fallbacks
    +---- Caching
    +---- Token Tracking
    +---- Cost Management
    +---- Observability
```

**Core concepts to remember:**

1. `BaseChatModel` is the primary abstraction for modern chat model integrations.
2. `init_chat_model()` provides a common model initialization interface.
3. Messages are the standard representation of conversational input and output.
4. `AIMessage` represents a complete response; `AIMessageChunk` represents streaming output.
5. `bind_tools()` exposes tools to compatible models but does not itself execute them.
6. `with_structured_output()` requests schema-based responses from compatible models.
7. Model capabilities and parameters vary across providers.
8. Production model systems require validation, observability, security, cost management, and resilience.

---

# 87. Official Documentation and References

### Core model documentation

1. [LangChain Models](https://docs.langchain.com/oss/python/langchain/models)
2. [LangChain Core — Language Models](https://reference.langchain.com/python/langchain-core/language_models)
3. [BaseChatModel API Reference](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel)
4. [Chat Model Integrations](https://docs.langchain.com/oss/python/integrations/chat)

### Messages and model capabilities

5. [Messages](https://docs.langchain.com/oss/python/langchain/messages)
6. [AIMessage API Reference](https://reference.langchain.com/python/langchain-core/messages/AIMessage)
7. [AIMessageChunk API Reference](https://reference.langchain.com/python/langchain-core/messages/AIMessageChunk)
8. [Model Profiles](https://reference.langchain.com/python/langchain-core/language_models/model_profile)

### Advanced model integration

9. [Tool Calling](https://docs.langchain.com/oss/python/langchain/models#tool-calling)
10. [Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
11. [Multimodal Messages](https://docs.langchain.com/oss/python/langchain/messages)
12. [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)

**Version note:** These notes use modern LangChain Python model interfaces. Provider packages evolve independently, so verify model identifiers, parameter names, supported capabilities, and package versions against the current provider integration documentation before deployment.

---

# 88. Next Documentation File

```text
09-embeddings-and-vector-representations.md
```

Next chapter: **Embeddings and Vector Representations — embedding fundamentals, dense and sparse embeddings, embedding models, similarity measures, cosine similarity, dot product, Euclidean distance, normalization, dimensionality, batch embedding, document/query embeddings, vector representations, embedding evaluation, and production embedding pipelines**


# 08. Models and Chat Models

## 1. Learning Objectives

After completing this chapter, you should be able to:

- Understand the role of language models in LangChain.
- Differentiate traditional LLMs and chat models.
- Understand the `BaseLanguageModel` and `BaseChatModel` abstractions.
- Initialize models using `init_chat_model()`.
- Configure provider integrations and model parameters.
- Work with system, human, AI, and tool messages.
- Understand `AIMessage`, `AIMessageChunk`, and message metadata.
- Execute models synchronously, asynchronously, in batches, and through streaming.
- Understand model context windows, token limits, and token usage.
- Implement model tool calling using `bind_tools()`.
- Use structured output with `with_structured_output()`.
- Understand multimodal inputs and outputs.
- Work with model profiles and capability detection.
- Implement model selection, fallback, and routing strategies.
- Optimize model latency, reliability, token consumption, and cost.
- Design production-ready model integration architectures.

---

# PART 1 — LANGUAGE MODEL FUNDAMENTALS

## 2. What Is a Language Model?

A **Large Language Model (LLM)** is a machine learning model trained on large amounts of text and other data to understand and generate language.

Language models can perform tasks such as:

- Text generation.
- Question answering.
- Summarization.
- Translation.
- Classification.
- Information extraction.
- Code generation.
- Reasoning.
- Tool selection.
- Multimodal understanding.

A simplified language model architecture:

```text
                 Input
                   |
                   v
             Tokenization
                   |
                   v
             Token Embeddings
                   |
                   v
           Transformer Network
                   |
                   v
             Output Logits
                   |
                   v
           Probability Distribution
                   |
                   v
             Token Selection
                   |
                   v
              Generated Text
```

LangChain provides standardized interfaces for connecting applications to different model providers.

## 3. What Is a Model in LangChain?

A model is a component that receives input and produces generated output.

In LangChain, models can be used in two major ways:

1. **Standalone model:** Directly invoke a model for generation, classification, extraction, or other tasks.
2. **Agent model:** Use a model as the decision-making component inside an agent workflow.

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke(
    "Explain Retrieval Augmented Generation."
)

print(response.content)
```

The model integration handles provider communication and converts the response into LangChain's standardized message representation.

## 4. Language Model Types in LangChain

LangChain has two major language model abstractions:

1. Chat models.
2. Traditional LLMs.

```text
                 Language Models
                        |
             +----------+----------+
             |                     |
             v                     v
         Chat Models          Traditional LLMs
             |                     |
             v                     v
       Message Input          String Input
             |                     |
             v                     v
       Message Output          String Output
```

### 4.1 Traditional LLMs

Traditional LLM interfaces use a string-in, string-out interaction model.

Conceptually:

```text
Input String
     |
     v
Traditional LLM
     |
     v
Output String
```

Example using the legacy LLM integration interface:

```python
from langchain_classic.llms import FakeListLLM

llm = FakeListLLM(
    responses=["LangChain is a framework for LLM applications."]
)

response = llm.invoke("What is LangChain?")

print(response)
```

This fake model is for demonstration and testing, not real generation.

Traditional LLM interfaces are important for understanding older LangChain applications and existing integrations.

### 4.2 Chat Models

Chat models accept a sequence of messages and return a message.

```text
Message Sequence
       |
       v
   Chat Model
       |
       v
   AI Message
```

Example:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke([
    {
        "role": "system",
        "content": "You are a Python programming assistant."
    },
    {
        "role": "user",
        "content": "Explain decorators in Python."
    }
])

print(response.content)
```

Chat models support role-based conversations and can expose additional capabilities such as tool calling, structured output, and multimodal processing.

### 4.3 Chat Models vs Traditional LLMs

| Feature               | Traditional LLM                         | Chat Model                                |
| --------------------- | --------------------------------------- | ----------------------------------------- |
| Input                 | Usually string                          | Messages                                  |
| Output                | Usually string                          | AI message                                |
| Conversation roles    | Not native to the basic interface       | Native                                    |
| System instructions   | Often embedded in prompt text           | System messages                           |
| Tool calling          | Not standardized in the basic interface | Supported by compatible models            |
| Multimodal support    | Depends on implementation               | Available through compatible integrations |
| Current development   | Legacy-oriented abstraction             | Preferred for modern applications         |
| LangChain abstraction | `BaseLLM`                             | `BaseChatModel`                         |

**Important:** Modern LangChain applications generally use chat models as the primary model interface.

---

# PART 2 — LANGCHAIN MODEL ARCHITECTURE

## 5. Core Model Abstractions

LangChain Core provides standardized model abstractions.

### 5.1 BaseLanguageModel

`BaseLanguageModel` is the abstract base class for language model integrations.

It provides shared model-level behavior and interfaces.

Conceptually:

```text
             BaseLanguageModel
                    |
          +---------+---------+
          |                   |
          v                   v
      BaseChatModel        BaseLLM
          |                   |
          v                   v
      Chat Model          Traditional LLM
```

### 5.2 BaseChatModel

`BaseChatModel` is the primary abstraction for chat model integrations.

It represents models that:

- Accept messages.
- Generate AI messages.
- Support invocation.
- Support streaming where implemented.
- Support batching.
- Participate in Runnable composition.
- Integrate with callbacks and tracing.
- May support tool calling and structured output.

### 5.3 Model Integration Architecture

```text
                  Application
                       |
                       v
                LangChain Model API
                       |
                       v
                  BaseChatModel
                       |
          +------------+------------+
          |            |            |
          v            v            v
        OpenAI      Anthropic     Google
          |            |            |
          v            v            v
       Provider     Provider     Provider
         API          API          API
          |            |            |
          +------------+------------+
                       |
                       v
                 AIMessage Output
```

The standardized interface reduces application-level dependency on a single provider.

It does not mean all providers support identical capabilities or parameters.

## 6. Why Does LangChain Provide Model Abstractions?

Without a shared interface, application code would need to handle different provider-specific APIs directly.

For example:

```python
# Provider-specific application code

response = provider_client.chat.completions.create(
    model="some-model",
    messages=[
        {"role": "user", "content": "Explain RAG"}
    ]
)
```

With LangChain:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

response = model.invoke("Explain RAG")
```

Benefits:

- Provider abstraction.
- Consistent message representation.
- Reusable model components.
- Runnable composition.
- Standard execution methods.
- Streaming interfaces.
- Structured output interfaces.
- Tool-calling integration.
- Centralized configuration.

---

# PART 3 — MODEL PROVIDERS AND INTEGRATIONS

## 7. What Is a Model Provider?

A model provider develops, hosts, or exposes language models through an API or local inference environment.

Examples include:

- OpenAI.
- Anthropic.
- Google.
- AWS Bedrock.
- Microsoft Azure.
- Hugging Face.
- Mistral.
- Groq.
- Ollama.
- OpenRouter.
- Fireworks AI.

LangChain integrates with providers through separate integration packages.

## 8. Provider Integration Packages

| Provider     | Integration package        | Example model class        |
| ------------ | -------------------------- | -------------------------- |
| OpenAI       | `langchain-openai`       | `ChatOpenAI`             |
| Anthropic    | `langchain-anthropic`    | `ChatAnthropic`          |
| Google GenAI | `langchain-google-genai` | `ChatGoogleGenerativeAI` |
| AWS Bedrock  | `langchain-aws`          | `ChatBedrockConverse`    |
| Hugging Face | `langchain-huggingface`  | `ChatHuggingFace`        |
| Mistral      | `langchain-mistralai`    | `ChatMistralAI`          |
| Groq         | `langchain-groq`         | `ChatGroq`               |
| Ollama       | `langchain-ollama`       | `ChatOllama`             |
| OpenRouter   | `langchain-openrouter`   | `ChatOpenRouter`         |

The exact supported features depend on the model, provider API, and integration version.

## 9. Installing Provider Integrations

Install only the integrations your project requires.

### OpenAI

```bash
pip install -U "langchain[openai]"
```

### Anthropic

```bash
pip install -U "langchain[anthropic]"
```

### Google GenAI

```bash
pip install -U "langchain[google-genai]"
```

### AWS Bedrock

```bash
pip install -U "langchain[aws]"
```

### Hugging Face

```bash
pip install -U "langchain[huggingface]"
```

### Ollama

```bash
pip install -U langchain-ollama
```

### Groq

```bash
pip install -U langchain-groq
```

### Mistral

```bash
pip install -U langchain-mistralai
```

### OpenRouter

```bash
pip install -U langchain-openrouter
```

For reproducible environments, pin tested package versions in your dependency lock file.

## 10. Provider vs Model vs Integration

These terms are different.

| Term          | Meaning                                  | Example               |
| ------------- | ---------------------------------------- | --------------------- |
| Provider      | Company or platform exposing models      | OpenAI                |
| Model         | Specific model identifier                | `gpt-4.1-mini`      |
| Integration   | LangChain package connecting to provider | `langchain-openai`  |
| Model class   | Python implementation                    | `ChatOpenAI`        |
| Model factory | Common initialization interface          | `init_chat_model()` |
| API endpoint  | Network interface used by integration    | Provider API URL      |

---

# PART 4 — INITIALIZING CHAT MODELS

## 11. init_chat_model()

`init_chat_model()` is the recommended factory interface for initializing supported chat models.

Import:

```python
from langchain.chat_models import init_chat_model
```

Basic syntax:

```python
model = init_chat_model(
    "provider:model-name"
)
```

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini"
)
```

The provider prefix makes the provider explicit.

### 11.1 Initialize Without Explicit Provider Prefix

When the provider can be inferred or is supplied through configuration, a model identifier can also be used without the prefix.

```python
model = init_chat_model(
    "gpt-4.1-mini",
    model_provider="openai"
)
```

Explicit provider selection is preferable when application configuration supports multiple providers.

### 11.2 Direct Provider Class

You can initialize a provider-specific class directly.

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini"
)
```

### 11.3 Factory vs Direct Class

| Feature                       | `init_chat_model()`         | Provider class                          |
| ----------------------------- | ----------------------------- | --------------------------------------- |
| Initialization                | Common factory                | Provider-specific                       |
| Portability                   | High                          | Lower                                   |
| Provider-specific parameters  | Supported where exposed       | Full integration-specific configuration |
| Dynamic model selection       | Convenient                    | Requires application logic              |
| Advanced integration features | Depends on factory support    | Direct access                           |
| Best use                      | Standardized application code | Specialized provider configuration      |

### 11.4 Provider Configuration Example

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0.2,
    max_tokens=1000,
    timeout=30,
    max_retries=3
)
```

Parameter support and defaults vary by provider and integration.

### 11.5 Environment Variables

Do not hardcode API keys.

Example `.env`:

```env
OPENAI_API_KEY=your-openai-api-key
ANTHROPIC_API_KEY=your-anthropic-api-key
GOOGLE_API_KEY=your-google-api-key
```

Load environment variables:

```python
from dotenv import load_dotenv

load_dotenv()
```

Initialize:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini"
)
```

Install dotenv if needed:

```bash
pip install python-dotenv
```

Production secrets should be supplied through a secure secrets manager or deployment environment, not committed to Git.

---

# PART 5 — MODEL PARAMETERS

## 12. Understanding Model Parameters

Model parameters control generation behavior, output size, request execution, and provider-specific features.

Common parameters include:

- `model`
- `api_key`
- `temperature`
- `max_tokens`
- `timeout`
- `max_retries`
- `top_p`
- `stop`
- `frequency_penalty`
- `presence_penalty`
- `reasoning_effort`

Not every model supports every parameter.

## 13. Temperature

Temperature controls the randomness of token selection.

Conceptually, lower temperature concentrates probability on higher-probability tokens, while higher temperature allows more variation.

```text
Low Temperature
       |
       v
More Conservative Selection

High Temperature
       |
       v
More Variable Selection
```

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0
)
```

Typical use:

| Temperature | Common application         |
| ----------- | -------------------------- |
| Low         | Classification             |
| Low         | Data extraction            |
| Low         | Deterministic formatting   |
| Medium      | General question answering |
| Higher      | Creative writing           |
| Higher      | Brainstorming              |

These are practical guidelines, not universal guarantees.

Some reasoning-oriented models do not support a temperature parameter or impose restrictions on it.

## 14. Maximum Output Tokens

`max_tokens` limits generated output length when supported by the integration.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    max_tokens=1000
)
```

Important distinctions:

- Input tokens and output tokens are different.
- The model's context window includes the relevant input and output budget.
- Provider APIs may use different parameter names or semantics.
- A response can terminate because its output budget is exhausted.

Do not confuse maximum output tokens with the model's maximum context window.

## 15. Top-p Sampling

Top-p, also called nucleus sampling, controls the cumulative probability mass from which the model samples the next token.

Conceptually:

1. Sort candidate tokens by probability.
2. Accumulate probability mass.
3. Retain the smallest set whose cumulative probability reaches the configured threshold.
4. Sample from the retained set.

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    top_p=0.9
)
```

Avoid changing temperature and top-p together without understanding the provider's sampling behavior.

## 16. Stop Sequences

A stop sequence tells a compatible model to stop generation when a configured sequence is reached.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    stop=["END_RESPONSE"]
)
```

Use cases:

- Controlled text generation.
- Template-based output.
- Delimited completion formats.

Stop sequence support and handling vary by provider.

## 17. Frequency and Presence Penalties

These parameters are supported by some providers.

| Parameter         | Conceptual effect                                      |
| ----------------- | ------------------------------------------------------ |
| Frequency penalty | Discourages repeated token usage                       |
| Presence penalty  | Discourages reuse of tokens that have already appeared |

Example:

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    frequency_penalty=0.2,
    presence_penalty=0.1
)
```

These parameters are not universally supported.

## 18. Timeout

Timeout controls how long the application waits for a model request.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    timeout=30
)
```

Timeout planning should consider:

- Provider latency.
- Expected output length.
- Network conditions.
- Streaming requirements.
- Application request deadline.

A model timeout should not exceed the overall request deadline without a deliberate reason.

## 19. Maximum Retries

`max_retries` configures the integration's retry behavior.

```python
model = init_chat_model(
    "openai:gpt-4.1-mini",
    max_retries=3
)
```

Typical transient failures include:

- Network errors.
- Rate limiting.
- Temporary provider errors.
- Some server-side failures.

Authentication failures and invalid requests generally require configuration or input correction rather than retries.

Exact defaults and retry behavior vary across integrations.

## 20. Reasoning Effort

Some reasoning-capable models expose a reasoning effort parameter.

```python
response = model.invoke(
    "Compare two database architectures.",
    reasoning_effort="high"
)
```

Supported levels and behavior depend on the provider and model.

Some providers use categories such as:

- Low.
- Medium.
- High.

Others use different levels or token budgets.

Do not assume every chat model accepts `reasoning_effort`.

Also distinguish a model's internal reasoning behavior from the final answer it returns. Applications should not assume that private reasoning traces are available.

---

# PART 6 — MODEL INVOCATION

## 21. invoke()

`invoke()` performs a synchronous model call.

```python
response = model.invoke(
    "What is a transformer model?"
)

print(response.content)
```

The returned object is generally an `AIMessage`.

### 21.1 Invoke with a String

```python
response = model.invoke(
    "Explain neural networks."
)
```

### 21.2 Invoke with a Dictionary Message

```python
response = model.invoke([
    {
        "role": "system",
        "content": "You are a machine learning expert."
    },
    {
        "role": "user",
        "content": "Explain gradient descent."
    }
])
```

### 21.3 Invoke with Message Objects

```python
from langchain.messages import (
    SystemMessage,
    HumanMessage
)

messages = [
    SystemMessage(
        "You are an expert Python developer."
    ),
    HumanMessage(
        "Explain Python generators."
    )
]

response = model.invoke(messages)

print(response.content)
```

### 21.4 Understanding the Result

```python
print(type(response))
print(response.content)
print(response.content_blocks)
print(response.response_metadata)
print(response.usage_metadata)
```

Not all metadata is available for every provider.

---

# PART 7 — MESSAGE ARCHITECTURE

## 22. What Are Messages?

Messages are the fundamental units of context exchanged between an application and a chat model.

A message contains:

1. Role.
2. Content.
3. Optional metadata.

```text
                Conversation
                     |
         +-----------+-----------+
         |           |           |
         v           v           v
      System       Human         AI
      Message     Message      Message
         |           |           |
         +-----------+-----------+
                     |
                     v
                  Model
```

Messages standardize conversation representation across compatible providers.

## 23. Message Types

Important message types:

| Message           | Role      | Purpose                          |
| ----------------- | --------- | -------------------------------- |
| `SystemMessage` | System    | Sets behavior and instructions   |
| `HumanMessage`  | User      | Represents user input            |
| `AIMessage`     | Assistant | Represents model output          |
| `ToolMessage`   | Tool      | Represents tool execution output |
| `ChatMessage`   | Custom    | Represents a custom role         |

### 23.1 SystemMessage

A system message defines the assistant's instructions and behavior.

```python
from langchain.messages import SystemMessage

message = SystemMessage(
    "You are a senior backend engineer."
)
```

Use it for:

- Assistant role.
- Behavior rules.
- Output expectations.
- Domain-specific instructions.
- Safety constraints.

### 23.2 HumanMessage

Represents user input.

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    "Explain database indexing."
)
```

### 23.3 AIMessage

Represents the model's response.

```python
from langchain.messages import AIMessage

message = AIMessage(
    content="Database indexing improves query efficiency."
)
```

In normal applications, the model creates the `AIMessage` automatically.

### 23.4 ToolMessage

Represents the result of a tool execution.

```python
from langchain.messages import ToolMessage

message = ToolMessage(
    content="Temperature: 28°C",
    tool_call_id="call_123"
)
```

The `tool_call_id` associates the result with the corresponding AI tool call.

### 23.5 Message Sequence

```python
from langchain.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

messages = [
    SystemMessage(
        "You are a helpful programming assistant."
    ),
    HumanMessage(
        "What is Python?"
    ),
    AIMessage(
        "Python is a general-purpose programming language."
    ),
    HumanMessage(
        "What are its main features?"
    )
]

response = model.invoke(messages)
```

The conversation history gives the model context from earlier messages.

The model itself does not automatically maintain durable application conversation state between independent requests. Your application must supply the relevant history or use an appropriate history/agent-state mechanism.

---

# PART 8 — AIMESSAGE DEEP DIVE

## 24. AIMessage

`AIMessage` is the standard output message returned by a chat model.

It contains the model's response and may include structured information.

Important attributes:

| Attribute              | Purpose                                  |
| ---------------------- | ---------------------------------------- |
| `content`            | Raw message content                      |
| `text`               | Text projection of message content       |
| `content_blocks`     | Standardized content blocks              |
| `tool_calls`         | Parsed tool calls                        |
| `invalid_tool_calls` | Invalid tool-call data, when available   |
| `usage_metadata`     | Token usage                              |
| `response_metadata`  | Provider response information            |
| `id`                 | Message identifier                       |
| `additional_kwargs`  | Additional provider-specific information |

Example:

```python
response = model.invoke(
    "Explain vector databases."
)

print("Text:", response.text)
print("Content:", response.content)
print("Blocks:", response.content_blocks)
print("Usage:", response.usage_metadata)
print("Metadata:", response.response_metadata)
```

### 24.1 content vs text vs content_blocks

| Attribute          | Meaning                                      |
| ------------------ | -------------------------------------------- |
| `content`        | Raw content representation                   |
| `text`           | Text-only convenience projection             |
| `content_blocks` | Standardized representation of content parts |

For simple text-only applications, `response.content` or `response.text` is usually sufficient.

For multimodal or structured responses, inspect `content_blocks`.

### 24.2 AIMessage Example

Conceptual representation:

```python
AIMessage(
    content="LangChain connects applications to language models.",
    response_metadata={
        "model_name": "provider-model"
    },
    usage_metadata={
        "input_tokens": 20,
        "output_tokens": 12,
        "total_tokens": 32
    }
)
```

The actual message fields and metadata depend on the provider.

---

# PART 9 — STREAMING AND MESSAGE CHUNKS

## 25. AIMessageChunk

`AIMessageChunk` represents a partial AI response during streaming.

Instead of waiting for a complete response, the application receives chunks incrementally.

```text
               Model Generation
                      |
             +--------+--------+
             |        |        |
             v        v        v
           Chunk 1  Chunk 2  Chunk 3
             |        |        |
             +--------+--------+
                      |
                      v
              Complete AIMessage
```

### 25.1 Basic Streaming

```python
for chunk in model.stream(
    "Explain LangChain in detail."
):
    print(chunk.text, end="", flush=True)
```

### 25.2 Accumulate Chunks

Chunks can be combined to reconstruct the complete message.

```python
full_message = None

for chunk in model.stream(
    "Explain model inference."
):
    full_message = (
        chunk
        if full_message is None
        else full_message + chunk
    )

print(full_message)
```

### 25.3 Chunk vs Complete Message

| Feature               | AIMessageChunk    | AIMessage                                |
| --------------------- | ----------------- | ---------------------------------------- |
| Purpose               | Partial output    | Complete output                          |
| Streaming             | Yes               | Final accumulated message                |
| Content               | Incremental       | Complete                                 |
| Tool-call information | May be partial    | Parsed complete calls                    |
| Usage metadata        | May be incomplete | Usually available if provider returns it |

Do not assume every chunk contains a complete word, sentence, or JSON object.

### 25.4 Streaming Use Cases

- Real-time chat interfaces.
- AI coding assistants.
- Streaming summaries.
- Interactive document analysis.
- Long-form content generation.
- Incremental user feedback.

### 25.5 Async Streaming

```python
import asyncio

async def main():
    async for chunk in model.astream(
        "Explain asynchronous Python."
    ):
        print(chunk.text, end="", flush=True)

asyncio.run(main())
```

### 25.6 Event Streaming

```python
async def main():
    async for event in model.astream_events(
        "Explain model streaming.",
        version="v2"
    ):
        if event["event"] == "on_chat_model_start":
            print("Model started")

        elif event["event"] == "on_chat_model_stream":
            print(
                event["data"]["chunk"].text,
                end="",
                flush=True
            )

        elif event["event"] == "on_chat_model_end":
            print("\nModel completed")

asyncio.run(main())
```

Event streaming provides lifecycle information in addition to generated chunks.

---

# PART 10 — ASYNC AND BATCH MODEL EXECUTION

## 26. ainvoke()

`ainvoke()` provides asynchronous model execution.

```python
import asyncio

async def main():
    response = await model.ainvoke(
        "Explain asynchronous programming."
    )

    print(response.content)

asyncio.run(main())
```

Use it in asynchronous applications and I/O-bound workflows.

Prefer native asynchronous provider implementations when available. Some integrations adapt synchronous calls through an executor.

## 27. batch()

`batch()` executes multiple model inputs.

```python
questions = [
    "What is Python?",
    "What is JavaScript?",
    "What is LangChain?"
]

responses = model.batch(questions)

for response in responses:
    print(response.content)
```

The standard Runnable batch implementation commonly performs client-side concurrent calls. It is not necessarily the provider's native batch API.

### 27.1 Limit Concurrency

```python
responses = model.batch(
    questions,
    config={
        "max_concurrency": 3
    }
)
```

### 27.2 batch_as_completed()

Some model Runnables expose `batch_as_completed()`, which yields completed results as they become available.

```python
for index, response in model.batch_as_completed(
    questions
):
    print(index, response.content)
```

Results can arrive out of input order. Use the returned index to associate each response with its original input.

### 27.3 Async Batch

```python
async def main():
    responses = await model.abatch(
        questions,
        config={
            "max_concurrency": 3
        }
    )

    for response in responses:
        print(response.content)

asyncio.run(main())
```

### 27.4 Choosing an Execution Method

| Requirement                     | Method               |
| ------------------------------- | -------------------- |
| One synchronous request         | `invoke()`         |
| One asynchronous request        | `ainvoke()`        |
| Multiple synchronous requests   | `batch()`          |
| Multiple asynchronous requests  | `abatch()`         |
| Incremental synchronous output  | `stream()`         |
| Incremental asynchronous output | `astream()`        |
| Execution lifecycle events      | `astream_events()` |

---

# PART 11 — CONTEXT WINDOWS AND TOKENS

## 28. What Is a Token?

A token is a unit used by a language model to represent text or other model input/output data.

A token may represent:

- A complete word.
- Part of a word.
- Punctuation.
- Whitespace.
- A special token.
- A unit of multimodal input or output.

Example:

```text
Text:
LangChain models are powerful.

Possible tokenization:
["Lang", "Chain", " models", " are", " powerful", "."]
```

This is illustrative only. Actual tokenization depends on the model tokenizer.

## 29. Context Window

A context window is the maximum amount of input and output context a model can process in a request.

Conceptually:

```text
              Model Context Window
                       |
          +------------+------------+
          |                         |
          v                         v
      Input Tokens             Output Tokens
          |                         |
          +------------+------------+
                       |
                       v
               Total Context Budget
```

The exact accounting rules and limits vary by provider and model.

### 29.1 Context Window Includes

Depending on the model and API, the context may include:

- System instructions.
- Conversation history.
- Current user message.
- Retrieved documents.
- Tool descriptions.
- Tool results.
- Multimodal input.
- Generated output.

### 29.2 Context Window vs max_tokens

| Feature  | Context Window                   | max_tokens                                      |
| -------- | -------------------------------- | ----------------------------------------------- |
| Meaning  | Total supported context capacity | Output generation limit                         |
| Controls | Input and output capacity        | Response length                                 |
| Scope    | Model capability                 | Request configuration                           |
| Example  | Model context capacity           | Limit response to a configured number of tokens |

### 29.3 Context Window Management

Production applications should:

- Limit unnecessary conversation history.
- Retrieve relevant documents instead of passing entire collections.
- Remove redundant prompt content.
- Summarize older conversation history when appropriate.
- Track input token usage.
- Respect provider context limits.
- Reserve output capacity.

---

# PART 12 — TOKEN USAGE AND COST MANAGEMENT

## 30. usage_metadata

Chat models may expose token usage through the returned `AIMessage`.

```python
response = model.invoke(
    "Explain embeddings."
)

print(response.usage_metadata)
```

A typical structure may look like:

```python
{
    "input_tokens": 25,
    "output_tokens": 100,
    "total_tokens": 125,
    "input_token_details": {
        "audio": 0,
        "cache_read": 0
    },
    "output_token_details": {
        "reasoning": 0
    }
}
```

Actual fields depend on provider capabilities.

### 30.1 Important Usage Fields

| Field                    | Meaning                    |
| ------------------------ | -------------------------- |
| `input_tokens`         | Tokens consumed by input   |
| `output_tokens`        | Tokens generated           |
| `total_tokens`         | Total reported token usage |
| `input_token_details`  | Input usage breakdown      |
| `output_token_details` | Output usage breakdown     |

### 30.2 Calculate Estimated Cost

A simplified cost calculation:

\[
C =
\frac{T_{in}}{10^6}P_{in}
+
\frac{T_{out}}{10^6}P_{out}
\]

Where:

- \(T_{in}\) = input tokens.
- \(T_{out}\) = output tokens.
- \(P_{in}\) = provider price per million input tokens.
- \(P_{out}\) = provider price per million output tokens.

Example:

```python
def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float
) -> float:

    input_cost = (
        input_tokens / 1_000_000
    ) * input_price_per_million

    output_cost = (
        output_tokens / 1_000_000
    ) * output_price_per_million

    return input_cost + output_cost
```

The prices must come from the provider's current pricing information.

This calculation may need adjustments for cached tokens, reasoning tokens, image/audio processing, and other separately priced usage.

### 30.3 Usage Tracking

```python
response = model.invoke(
    "Explain RAG architecture."
)

usage = response.usage_metadata or {}

input_tokens = usage.get("input_tokens", 0)
output_tokens = usage.get("output_tokens", 0)
total_tokens = usage.get("total_tokens", 0)

print("Input:", input_tokens)
print("Output:", output_tokens)
print("Total:", total_tokens)
```

Do not assume every integration returns complete usage information.

---

# PART 13 — MODEL BINDING AND CONFIGURATION

## 31. bind()

`bind()` creates a Runnable with additional keyword arguments attached.

```python
configured_model = model.bind(
    stop=["END"]
)
```

The bound parameters are supplied when the model executes.

Example:

```python
response = configured_model.invoke(
    "Generate a short explanation."
)
```

Supported arguments depend on the underlying integration.

## 32. with_config()

`with_config()` attaches Runnable execution configuration.

```python
configured_model = model.with_config(
    run_name="documentation-model",
    tags=["learning", "documentation"]
)
```

This is useful for tracing and execution organization.

## 33. with_retry()

`with_retry()` wraps a model Runnable with retry behavior.

```python
reliable_model = model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)
```

Retry only eligible transient failures.

Provider integrations may also have their own built-in retry configuration through `max_retries`.

Avoid blindly stacking multiple retry layers because this can multiply attempts and increase total latency.

## 34. with_fallbacks()

A model can use a fallback model when a handled exception occurs.

```python
from langchain.chat_models import init_chat_model

primary_model = init_chat_model(
    "openai:gpt-4.1-mini"
)

fallback_model = init_chat_model(
    "anthropic:claude-sonnet-4-6"
)

resilient_model = primary_model.with_fallbacks(
    [fallback_model]
)
```

Fallbacks require compatible input/output behavior and deliberate exception handling.

## 35. Model Copy and Reconfiguration

Some model implementations expose model-copy functionality for creating a modified instance without mutating the original.

```python
updated_model = model.model_copy(
    update={
        "temperature": 0.2
    }
)
```

Availability and supported updates depend on the concrete model implementation.

Do not assume arbitrary internal fields can be changed safely.

---

# PART 14 — MODEL PROFILES AND CAPABILITY DETECTION

## 36. What Is a Model Profile?

A model profile describes supported capabilities and characteristics of a model.

A profile may contain information such as:

- Maximum input tokens.
- Image input support.
- Audio input support.
- Video input support.
- Tool-calling support.
- Structured-output support.
- Reasoning output support.
- Supported reasoning effort levels.

Model profiles are a beta feature, so their fields and format may change.

## 37. Accessing Model Profiles

```python
model = init_chat_model(
    "openai:gpt-4.1-mini"
)

profile = model.profile

print(profile)
```

Some fields may be absent.

Use defensive access:

```python
profile = model.profile or {}

supports_tools = profile.get(
    "tool_calling",
    False
)

supports_images = profile.get(
    "image_inputs",
    False
)

max_input_tokens = profile.get(
    "max_input_tokens"
)
```

### 37.1 Capability-Based Routing

Instead of assuming every model supports the same features, inspect capabilities when available.

```python
def supports_tool_calling(model) -> bool:
    profile = model.profile or {}

    return profile.get(
        "tool_calling",
        False
    )
```

Example:

```python
if supports_tool_calling(model):
    print("Model profile reports tool-calling support.")
else:
    print("Choose another model for this workflow.")
```

A profile is useful metadata, not an absolute guarantee. Validate actual provider and model behavior.

### 37.2 Why Model Profiles Matter

They help applications:

- Select compatible models.
- Avoid unsupported modalities.
- Check context constraints.
- Choose structured-output strategies.
- Build model selection interfaces.
- Apply capability-aware routing.

---

# PART 15 — TOOL CALLING

## 38. What Is Tool Calling?

Tool calling allows a model to request that an application execute an external function.

Examples:

- Database queries.
- Weather lookups.
- Search operations.
- File operations.
- API requests.
- Calculations.
- Business operations.

The model generally does not execute your application function by itself. It generates a structured request that the application or agent runtime must handle.

## 39. Tool Calling Architecture

```text
                User Request
                      |
                      v
                   Chat Model
                      |
                      v
             Tool Call Decision
                      |
               +------+------+
               |             |
               v             v
          Normal Answer   Tool Request
                              |
                              v
                        Tool Execution
                              |
                              v
                          ToolMessage
                              |
                              v
                          Chat Model
                              |
                              v
                         Final Answer
```

## 40. bind_tools()

`bind_tools()` makes tool definitions available to a compatible chat model.

Example:

```python
from langchain.chat_models import init_chat_model
from langchain.tools import tool

model = init_chat_model(
    "openai:gpt-4.1-mini"
)

@tool
def get_weather(location: str) -> str:
    """Get the weather for a location."""
    return f"Weather information for {location}"

model_with_tools = model.bind_tools([
    get_weather
])

response = model_with_tools.invoke(
    "What is the weather in Mumbai?"
)

print(response.tool_calls)
```

The model may return a tool-call request.

### 40.1 Tool Call Structure

A parsed tool call can look like:

```python
{
    "name": "get_weather",
    "args": {
        "location": "Mumbai"
    },
    "id": "call_123"
}
```

Important fields:

| Field    | Meaning                     |
| -------- | --------------------------- |
| `name` | Requested tool name         |
| `args` | Generated arguments         |
| `id`   | Unique tool-call identifier |

### 40.2 Tool Calling Does Not Automatically Execute Tools

When a model is used standalone, your application must execute the requested tool and send its result back to the model.

An agent framework can manage this loop.

### 40.3 Manual Tool Execution

```python
from langchain.chat_models import init_chat_model
from langchain.tools import tool

model = init_chat_model(
    "openai:gpt-4.1-mini"
)

@tool
def get_weather(location: str) -> str:
    """Get weather for a location."""
    return f"It is sunny in {location}."

tools = [get_weather]

tools_by_name = {
    tool.name: tool
    for tool in tools
}

model_with_tools = model.bind_tools(tools)

messages = [
    {
        "role": "user",
        "content": "What is the weather in Delhi?"
    }
]

ai_message = model_with_tools.invoke(messages)

messages.append(ai_message)

for tool_call in ai_message.tool_calls:
    selected_tool = tools_by_name[
        tool_call["name"]
    ]

    tool_result = selected_tool.invoke(
        tool_call
    )

    messages.append(tool_result)

final_response = model_with_tools.invoke(
    messages
)

print(final_response.content)
```

This example demonstrates the manual tool loop for a simple workflow.

### 40.4 Tool Calling vs Agent

| Tool Calling                           | Agent                                   |
| -------------------------------------- | --------------------------------------- |
| Model generates tool requests          | Model participates in an execution loop |
| Application may execute tools manually | Agent runtime manages tool execution    |
| More direct control                    | Higher-level orchestration              |
| Useful for fixed workflows             | Useful for dynamic multi-step tasks     |

### 40.5 Tool Calling Security

Never trust generated arguments blindly.

Implement:

- Input validation.
- Authentication.
- Authorization.
- Permission checks.
- Rate limits.
- Execution timeouts.
- Audit logging.
- Human approval for sensitive actions.
- Strict allowlists for executable operations.

The model's tool call is a request, not authorization.

---

# PART 16 — STRUCTURED OUTPUT FROM MODELS

## 41. with_structured_output()

Compatible chat models can generate output matching a defined schema.

```python
from pydantic import BaseModel, Field

class Product(BaseModel):
    name: str = Field(
        description="Product name"
    )

    price: float = Field(
        description="Product price"
    )

    category: str = Field(
        description="Product category"
    )
```

Bind the schema:

```python
structured_model = model.with_structured_output(
    Product
)

result = structured_model.invoke(
    "Extract product details: Mechanical keyboard, price 2500, category electronics."
)

print(result)
```

The returned object is validated according to the selected schema and method, subject to provider and integration behavior.

### 41.1 Structured Output Methods

Common methods include:

| Method               | Concept                                                 |
| -------------------- | ------------------------------------------------------- |
| `json_schema`      | Provider-native structured output                       |
| `function_calling` | Uses a tool/function-call schema                        |
| `json_mode`        | Requests JSON output without the same schema guarantees |

Supported methods vary by provider.

### 41.2 include_raw

Use `include_raw=True` when you need both the raw model message and parsed output.

```python
structured_model = model.with_structured_output(
    Product,
    include_raw=True
)

result = structured_model.invoke(
    "Extract product information from the text."
)

raw_message = result["raw"]
parsed_result = result["parsed"]
parsing_error = result["parsing_error"]
```

This is useful for:

- Debugging.
- Usage tracking.
- Provider metadata inspection.
- Validation diagnostics.

### 41.3 Structured Output vs Output Parsers

| Feature                 | `with_structured_output()`            | Output Parser                                 |
| ----------------------- | --------------------------------------- | --------------------------------------------- |
| Purpose                 | Request schema-constrained model output | Transform model output                        |
| Provider-native support | Available when supported                | Not inherently required                       |
| Pydantic validation     | Supported                               | Depends on parser                             |
| Raw message access      | Available with `include_raw`          | Depends on pipeline                           |
| Provider dependence     | Method support varies                   | Parser interface is more provider-independent |

For more detail, see the previous documentation chapter: `06-output-parsers-and-structured-output.md`.

---

# PART 17 — MULTIMODAL MODELS

## 42. What Is Multimodality?

Multimodal models can process or generate more than one type of data.

Modalities include:

- Text.
- Images.
- Audio.
- Video.
- Documents.
- Other structured content.

```text
                 Multimodal Model
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
         Text         Images         Audio
          |             |             |
          +-------------+-------------+
                        |
                        v
                 Model Processing
                        |
                        v
                 Generated Output
```

Not every model supports every modality.

## 43. Standard Content Blocks

LangChain supports standardized content representations for compatible models.

A message may contain a list of content blocks rather than a single text string.

Conceptual example:

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Describe this image."
        },
        {
            "type": "image",
            "url": "https://example.com/image.jpg"
        }
    ]
)
```

The model must support image input, and the provider may impose URL, file, size, or MIME-type requirements.

## 44. Image Input

A multimodal model may receive an image together with text.

```python
from langchain.messages import HumanMessage

message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Describe the objects in this image."
        },
        {
            "type": "image",
            "url": "https://example.com/sample.jpg"
        }
    ]
)

response = model.invoke([message])

print(response.content)
```

The example requires a model integration that supports the standard image content format.

### Image Use Cases

- Image captioning.
- Visual question answering.
- Screenshot understanding.
- Document image analysis.
- Visual product inspection.
- Diagram interpretation.

## 45. Audio Input

Compatible models can process audio content.

Typical audio tasks:

- Speech recognition.
- Audio understanding.
- Transcription.
- Audio classification.
- Speech-based question answering.

The exact content-block structure depends on the standard message protocol and provider integration.

## 46. Audio Output

Some models can generate audio output.

Possible use cases:

- Text-to-speech.
- Voice assistants.
- Audio responses.
- Speech generation.

Applications should inspect returned content blocks and handle audio MIME types, binary data, and delivery appropriately.

## 47. Video Input

Some multimodal integrations support video input.

A video can be represented through a sequence of frames or provider-specific video content blocks.

Typical applications:

- Video summarization.
- Event understanding.
- Scene description.
- Temporal question answering.
- Video analysis.

Video support is especially provider-dependent. Check the model's integration documentation before implementing it.

## 48. Multimodal Output Inspection

```python
response = model.invoke(
    "Describe the image."
)

for block in response.content_blocks:
    block_type = block.get("type")

    if block_type == "text":
        print(block.get("text"))

    elif block_type == "image":
        print("Image output received")

    elif block_type == "audio":
        print("Audio output received")

    else:
        print("Other block:", block_type)
```

This example illustrates content-block inspection. Actual block types and fields depend on the provider and model.

---

# PART 18 — MODEL REASONING

## 49. Reasoning-Capable Models

Some models are optimized for tasks requiring more extensive reasoning.

Examples of suitable workloads:

- Complex coding problems.
- Mathematical problem solving.
- Multi-step analysis.
- Planning.
- Complex debugging.
- Scientific reasoning.

Reasoning-capable models may expose:

- Reasoning effort settings.
- Reasoning token usage.
- Reasoning content blocks.
- Additional model-specific parameters.

### 49.1 Reasoning Effort

```python
response = model.invoke(
    "Analyze the trade-offs between SQL and NoSQL.",
    reasoning_effort="high"
)
```

This works only when the selected model and integration support the parameter.

### 49.2 Reasoning vs Final Answer

Conceptually:

```text
                User Input
                    |
                    v
                Model
                    |
             Internal Processing
                    |
                    v
               Final Answer
```

Do not assume the model exposes all internal reasoning.

Some providers may return separate reasoning-related metadata or content blocks, while others expose only the final answer.

### 49.3 Reasoning Token Usage

When available:

```python
response = model.invoke(
    "Solve a complex mathematical problem."
)

usage = response.usage_metadata or {}

output_details = usage.get(
    "output_token_details",
    {}
)

reasoning_tokens = output_details.get(
    "reasoning",
    0
)

print(reasoning_tokens)
```

Reasoning token accounting is provider-dependent.

---

# PART 19 — MODEL SELECTION AND ROUTING

## 50. Why Model Selection Matters

Different models have different strengths and limitations.

Important selection dimensions:

- Accuracy.
- Reasoning capability.
- Latency.
- Context window.
- Tool calling.
- Structured output.
- Multimodal support.
- Reliability.
- Availability.
- Cost.
- Deployment requirements.

## 51. Model Selection Matrix

| Workload                | Important model capabilities               |
| ----------------------- | ------------------------------------------ |
| Classification          | Consistent structured responses            |
| Information extraction  | Structured output and validation           |
| RAG                     | Instruction following and context handling |
| Complex coding          | Reasoning and code generation              |
| Image analysis          | Image input                                |
| Speech assistant        | Audio input/output                         |
| Agent workflows         | Reliable tool calling                      |
| Large document analysis | Large context window                       |
| High-volume processing  | Throughput, latency, and cost efficiency   |

Do not select a model based only on benchmark scores.

Evaluate it on your actual application workload.

## 52. Model Routing

Model routing chooses a model based on request requirements.

```text
                User Request
                     |
                     v
               Task Classifier
                     |
           +---------+---------+
           |         |         |
           v         v         v
       Simple     Complex   Multimodal
           |         |         |
           v         v         v
       Small      Advanced   Vision
       Model       Model     Model
           |         |         |
           +---------+---------+
                     |
                     v
                 Response
```

### 52.1 Simple Routing Example

```python
from langchain_core.runnables import RunnableBranch

simple_model = init_chat_model(
    "openai:gpt-4.1-mini"
)

advanced_model = init_chat_model(
    "anthropic:claude-sonnet-4-6"
)

router = RunnableBranch(
    (
        lambda data: data["complexity"] == "simple",
        simple_model
    ),
    advanced_model
)

response = router.invoke({
    "complexity": "simple",
    "question": "Explain Python lists."
})
```

The model Runnables receive the mapping as input, so in a real application, add a mapping stage to extract the question before invoking them.

### 52.2 Cost-Aware Routing

A routing system may use:

- Task complexity.
- Estimated input tokens.
- Required capabilities.
- Latency target.
- Cost budget.
- Provider availability.

A robust router should have deterministic rules and an explicit fallback strategy.

---

# PART 20 — MODEL RELIABILITY

## 53. Common Model Failures

| Failure                   | Possible cause                        | Response                            |
| ------------------------- | ------------------------------------- | ----------------------------------- |
| Authentication error      | Invalid API key                       | Fix credentials                     |
| Rate limit                | Too many requests                     | Throttle and retry appropriately    |
| Timeout                   | Slow provider response                | Adjust deadline or fallback         |
| Context overflow          | Input exceeds model capacity          | Reduce or summarize context         |
| Invalid request           | Unsupported parameter                 | Correct configuration               |
| Model unavailable         | Provider outage                       | Use compatible fallback             |
| Empty response            | Provider or generation issue          | Inspect response metadata           |
| Incomplete stream         | Connection interruption               | Detect incomplete generation        |
| Structured output failure | Schema or generation mismatch         | Validate and handle parsing failure |
| Tool-call failure         | Invalid arguments or unavailable tool | Validate and handle tool errors     |

## 54. Retry and Fallback Architecture

```text
               Model Request
                     |
                     v
                Primary Model
                     |
             +-------+-------+
             |               |
          Success          Failure
             |               |
             v               v
          Response        Retry Policy
                              |
                       +------+------+
                       |             |
                    Success       Exhausted
                       |             |
                       v             v
                    Response     Fallback Model
                                     |
                              +------+------+
                              |             |
                           Success        Failure
                              |             |
                              v             v
                           Response       Error
```

### 54.1 Resilient Model Example

```python
primary_model = init_chat_model(
    "openai:gpt-4.1-mini",
    timeout=30,
    max_retries=2
)

fallback_model = init_chat_model(
    "anthropic:claude-sonnet-4-6",
    timeout=30,
    max_retries=2
)

resilient_model = (
    primary_model
    .with_fallbacks([
        fallback_model
    ])
)
```

This example assumes both integrations are installed and credentials are configured.

### 54.2 Reliability Best Practices

- Set request deadlines.
- Configure reasonable timeouts.
- Use bounded retries.
- Retry transient errors only.
- Handle incomplete streams.
- Validate structured outputs.
- Use compatible fallbacks.
- Track provider-specific failure rates.
- Apply rate limiting.
- Monitor latency and usage.

---

# PART 21 — MODEL CACHING

## 55. What Is Model Caching?

Caching avoids repeated model calls when an equivalent request can reuse a previous response.

Potential benefits:

- Reduced latency.
- Lower provider usage.
- Lower cost.
- Reduced repeated computation.

Caching behavior depends on the cache implementation and model integration.

### 55.1 In-Memory Cache

```python
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

set_llm_cache(
    InMemoryCache()
)
```

The cache is process-local and generally not durable across restarts.

### 55.2 Production Cache Considerations

Before enabling caching, define:

- Cache key construction.
- Model identity.
- Model parameters.
- Prompt version.
- User or tenant isolation.
- TTL.
- Cache invalidation.
- Privacy constraints.
- Whether the operation is deterministic enough to cache.

A cache key must account for all request fields that can change the response.

Never share cached private responses across users or tenants without explicit authorization and isolation.

---

# PART 22 — PRODUCTION MODEL ARCHITECTURE

## 56. Production Model Integration

A production application should not directly scatter provider calls across every route and service.

Prefer a centralized model layer.

```text
                 Application
                      |
                      v
                Model Service
                      |
                      v
               Model Router
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Provider A  Provider B  Local Model
          |           |           |
          +-----------+-----------+
                      |
                      v
                Model Response
                      |
                      v
               Output Validation
                      |
                      v
                Application
```

## 57. Suggested Project Structure

```text
app/
│
├── config/
│   ├── settings.py
│   └── model_config.py
│
├── models/
│   ├── factory.py
│   ├── providers.py
│   ├── router.py
│   ├── profiles.py
│   └── exceptions.py
│
├── services/
│   ├── model_service.py
│   ├── generation_service.py
│   └── usage_service.py
│
├── schemas/
│   ├── model_request.py
│   └── model_response.py
│
├── observability/
│   ├── tracing.py
│   └── metrics.py
│
└── main.py
```

## 58. Centralized Model Factory

`models/factory.py`

```python
from functools import lru_cache

from langchain.chat_models import init_chat_model


@lru_cache(maxsize=8)
def get_model(
    provider: str,
    model_name: str
):
    model_id = f"{provider}:{model_name}"

    return init_chat_model(
        model_id,
        timeout=30,
        max_retries=2
    )
```

Example:

```python
model = get_model(
    "openai",
    "gpt-4.1-mini"
)

response = model.invoke(
    "Explain backend architecture."
)
```

The cache here reuses initialized model objects within the process. It is not a response cache.

For production, validate provider/model identifiers against an allowlist instead of accepting arbitrary model names from users.

## 59. Model Service

`services/model_service.py`

```python
from app.models.factory import get_model


class ModelService:

    def __init__(
        self,
        provider: str,
        model_name: str
    ):
        self.model = get_model(
            provider,
            model_name
        )

    def generate(
        self,
        prompt: str
    ) -> str:

        response = self.model.invoke(
            prompt
        )

        return response.text

    async def generate_async(
        self,
        prompt: str
    ) -> str:

        response = await self.model.ainvoke(
            prompt
        )

        return response.text
```

This keeps provider initialization separate from business logic.

## 60. Production Configuration

Example `.env`:

```env
DEFAULT_MODEL_PROVIDER=openai
DEFAULT_MODEL_NAME=gpt-4.1-mini

MODEL_TIMEOUT=30
MODEL_MAX_RETRIES=2

OPENAI_API_KEY=your-api-key
ANTHROPIC_API_KEY=your-api-key
```

Example configuration:

```python
import os

MODEL_PROVIDER = os.getenv(
    "DEFAULT_MODEL_PROVIDER",
    "openai"
)

MODEL_NAME = os.getenv(
    "DEFAULT_MODEL_NAME",
    "gpt-4.1-mini"
)

MODEL_TIMEOUT = int(
    os.getenv("MODEL_TIMEOUT", "30")
)

MODEL_MAX_RETRIES = int(
    os.getenv("MODEL_MAX_RETRIES", "2")
)
```

Validate configuration during application startup.

## 61. Production Monitoring

Track the following:

| Metric              | Why it matters           |
| ------------------- | ------------------------ |
| Request count       | Model workload           |
| Input tokens        | Prompt and context usage |
| Output tokens       | Generation usage         |
| Total tokens        | Overall consumption      |
| Latency             | User experience          |
| Time to first token | Streaming responsiveness |
| Error rate          | Reliability              |
| Timeout rate        | Provider performance     |
| Retry count         | Instability              |
| Fallback count      | Primary provider health  |
| Estimated cost      | Budget management        |
| Cache hit rate      | Cache effectiveness      |

Do not log API keys, full confidential prompts, or sensitive user data unnecessarily.

---

# PART 23 — MODEL TESTING

## 62. Why Test Models?

Model behavior can vary across:

- Providers.
- Model versions.
- Prompt versions.
- Sampling settings.
- Context lengths.
- Data distributions.

A successful API response does not guarantee a correct application result.

## 63. Unit Testing with Fake Chat Models

LangChain provides fake chat models for testing.

Example:

```python
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel
)

model = FakeListChatModel(
    responses=[
        "LangChain is a framework for building LLM applications."
    ]
)

response = model.invoke(
    "What is LangChain?"
)

print(response.content)
```

This avoids a real provider request.

## 64. Testing Model Output

Test:

- Expected output type.
- Non-empty content.
- Required fields.
- Structured schema validity.
- Tool-call names.
- Tool-call arguments.
- Error handling.
- Timeout behavior.
- Fallback behavior.

## 65. Model Evaluation

For production systems, evaluate more than whether a response was generated.

Possible evaluation dimensions:

| Metric          | Description                                     |
| --------------- | ----------------------------------------------- |
| Accuracy        | Correctness of output                           |
| Relevance       | Relationship to user query                      |
| Faithfulness    | Grounding in provided context                   |
| Completeness    | Coverage of expected information                |
| Latency         | Response time                                   |
| Cost            | Resource consumption                            |
| Format validity | Compliance with output schema                   |
| Safety          | Compliance with application safety requirements |

Use representative datasets and repeatable evaluation criteria.

---

# PART 24 — COMMON MISTAKES

## 66. Mistakes to Avoid

### Mistake 1: Confusing LLMs and Chat Models

Traditional LLM interfaces generally use strings, while chat models use messages.

Use chat models for modern conversational workflows.

### Mistake 2: Assuming Every Provider Supports Every Parameter

Parameters such as temperature, top-p, stop sequences, and reasoning effort are provider-dependent.

Check the integration reference.

### Mistake 3: Hardcoding API Keys

Never commit provider credentials to GitHub.

Use environment variables or a secrets manager.

### Mistake 4: Confusing Context Window with Output Token Limit

The context window describes the model's overall capacity. `max_tokens` limits generation output when supported.

### Mistake 5: Assuming the Model Remembers Previous Requests

Independent model invocations do not automatically share durable conversation history.

Pass messages explicitly or use a suitable history/state mechanism.

### Mistake 6: Assuming Tool Calls Execute Automatically

A standalone model returns tool-call requests. Your application must execute them, or an agent runtime must manage execution.

### Mistake 7: Treating Model Output as Trusted Data

Validate model-generated arguments and structured output before using them in business logic.

### Mistake 8: Ignoring Token Usage

Large prompts, retrieved context, and long responses can increase cost and latency.

### Mistake 9: Assuming Every Model Supports Multimodality

Check image, audio, video, and document support for the exact provider/model combination.

### Mistake 10: Assuming Streaming Always Produces Text Chunks

Streaming may include tool-call fragments, reasoning blocks, multimodal content, and metadata.

### Mistake 11: Using Excessive Retries

Retries can increase latency, duplicate side effects, and amplify provider overload.

### Mistake 12: Selecting Models Only by Benchmark

Evaluate actual application quality, reliability, latency, and cost.

### Mistake 13: Logging Sensitive Data

Tracing should be designed with privacy, access control, retention, and data minimization in mind.

---

# PART 25 — MODEL SELECTION: PRACTICAL DECISION FRAMEWORK

## 67. How to Choose a Model

Use a systematic selection process.

### Step 1: Define the Task

Examples:

- RAG question answering.
- Code generation.
- Classification.
- Extraction.
- Agent tool calling.
- Image understanding.

### Step 2: Identify Required Capabilities

Examples:

- Tool calling.
- Structured output.
- Large context.
- Image input.
- Audio input.
- Streaming.

### Step 3: Define Constraints

Examples:

- Latency.
- Cost.
- Throughput.
- Data residency.
- Deployment environment.
- Provider availability.

### Step 4: Evaluate Candidate Models

Test each candidate using the same dataset and prompts.

### Step 5: Measure Performance

Compare:

- Quality.
- Token usage.
- Latency.
- Failure rate.
- Cost.
- Capability compatibility.

### Step 6: Deploy with Monitoring

Monitor production performance and periodically reevaluate model choices.

## 68. Model Selection Checklist

- [ ] Does the model support the required task?
- [ ] Does it support the required context size?
- [ ] Does it support tool calling if needed?
- [ ] Does it support structured output if needed?
- [ ] Does it support required modalities?
- [ ] Does it meet latency requirements?
- [ ] Is the pricing acceptable?
- [ ] Does it meet privacy and compliance requirements?
- [ ] Is a fallback available?
- [ ] Have representative tests been run?

---

# PART 26 — INTERVIEW QUESTIONS AND ANSWERS

## 69. Basic Questions

### Q1. What is a language model?

A language model is a machine learning model that processes language-related input and generates predictions or output, such as text, structured responses, or other supported modalities.

### Q2. What is a chat model in LangChain?

A chat model is a language model abstraction that accepts messages and returns an AI message.

### Q3. What is BaseChatModel?

It is the core abstract class used by LangChain chat model integrations.

### Q4. What is init_chat_model()?

It is a factory function used to initialize chat models from supported provider integrations.

### Q5. What is the difference between a provider and a model?

A provider exposes or hosts models. A model is a specific model implementation or identifier offered through that provider.

### Q6. What is AIMessage?

It is the standardized message object returned by a chat model. It can contain content, tool calls, metadata, and token usage.

### Q7. What is HumanMessage?

It represents user-provided content in a chat conversation.

### Q8. What is SystemMessage?

It represents instructions that define the model's behavior and context.

### Q9. What is ToolMessage?

It represents the result of executing a tool and is associated with a tool-call identifier.

### Q10. What is AIMessageChunk?

It represents a partial AI response received during streaming.

## 70. Intermediate Questions

### Q11. Difference between invoke() and stream()?

`invoke()` returns the completed response. `stream()` yields response chunks incrementally.

### Q12. Difference between chat models and traditional LLMs?

Chat models use message-based input and output. Traditional LLM interfaces generally use string input and output.

### Q13. What is a context window?

It is the maximum context capacity a model supports for processing input and generating output.

### Q14. What is temperature?

Temperature controls the randomness of token selection, subject to model and provider behavior.

### Q15. What is top-p?

Top-p is nucleus sampling, which limits sampling to a set of tokens whose cumulative probability reaches a configured threshold.

### Q16. What is max_tokens?

It limits the generated output length when supported by the model integration.

### Q17. What is usage_metadata?

It contains standardized token usage information returned by a model when available.

### Q18. What is bind_tools()?

It binds tool definitions to a compatible model so the model can generate structured tool-call requests.

### Q19. What is model fallback?

It is the use of an alternative model when the primary model fails with a configured exception.

### Q20. What is model caching?

It reuses compatible previous results to reduce repeated model execution.

## 71. Advanced Questions

### Q21. Does LangChain execute a tool automatically after bind_tools()?

No. A standalone model generates tool-call requests. The application or an agent runtime must execute them.

### Q22. How does LangChain standardize different providers?

It provides common model and message abstractions while provider integrations translate between LangChain's interface and provider-specific APIs.

### Q23. What is the difference between AIMessage and AIMessageChunk?

`AIMessage` represents a complete response. `AIMessageChunk` represents an incremental portion of a response.

### Q24. How do you estimate model cost?

Use input and output token usage together with the provider's applicable pricing rates, accounting for cached and modality-specific usage where relevant.

### Q25. How would you select between multiple models?

Evaluate capabilities, context requirements, accuracy, latency, cost, reliability, and deployment constraints.

### Q26. How do you implement model-level resilience?

Use timeouts, bounded retries, compatible fallbacks, error classification, monitoring, and request deadlines.

### Q27. Why is provider portability not complete?

Providers differ in parameters, model capabilities, tool-calling behavior, structured output, multimodal formats, and response metadata.

### Q28. What is a model profile?

It is capability metadata exposed by some LangChain model integrations, such as context limits and support for tools or modalities.

### Q29. How do you test model workflows without API calls?

Use fake chat models, mocks, deterministic transformations, and isolated integration tests.

### Q30. How do you prevent model context overflow?

Limit history, retrieve relevant documents, remove redundant instructions, summarize older content, and monitor input token usage.

## 72. Expert-Level Questions

### Q31. How would you design a multi-provider model gateway?

Create a centralized model factory, provider configuration layer, capability registry, routing policy, retry/fallback strategy, and unified observability.

### Q32. How would you implement cost-aware model routing?

Estimate request complexity and token requirements, select a compatible model based on quality and budget constraints, and monitor actual cost and quality.

### Q33. How would you design a multimodal RAG system?

Use modality-aware ingestion, appropriate preprocessing, modality-compatible embeddings or retrieval methods, multimodal model input, and source-grounded output validation.

### Q34. How would you handle partial streaming failures?

Track stream completion, detect incomplete responses when supported, preserve request context, apply bounded retries where safe, and avoid presenting truncated output as a complete answer.

### Q35. How do you secure model tool calling?

Use strict tool allowlists, schema validation, authentication, authorization, least privilege, audit logging, and approval for sensitive actions.

### Q36. How would you optimize high-volume model inference?

Use bounded concurrency, batching where appropriate, caching, prompt optimization, model routing, token budgets, and provider-aware rate limiting.

---

# PART 27 — PRACTICE EXERCISES

## 73. Beginner Exercises

- [ ] Initialize a model using `init_chat_model()`.
- [ ] Initialize a provider-specific chat model.
- [ ] Invoke a model using a string.
- [ ] Invoke a model using message objects.
- [ ] Create a SystemMessage and HumanMessage.
- [ ] Inspect an AIMessage.
- [ ] Configure temperature.
- [ ] Configure maximum output tokens.
- [ ] Execute a model asynchronously.
- [ ] Execute a batch of model requests.

## 74. Intermediate Exercises

- [ ] Implement synchronous streaming.
- [ ] Implement asynchronous streaming.
- [ ] Accumulate AIMessageChunk objects.
- [ ] Inspect token usage.
- [ ] Implement token-based cost estimation.
- [ ] Implement model fallback.
- [ ] Configure model retries.
- [ ] Bind a tool to a chat model.
- [ ] Implement a manual tool execution loop.
- [ ] Generate Pydantic structured output.
- [ ] Inspect model profile capabilities.

## 75. Advanced Exercises

- [ ] Build a multi-provider model factory.
- [ ] Implement cost-aware model routing.
- [ ] Build a multimodal image question-answering workflow.
- [ ] Build a model service for FastAPI.
- [ ] Add request deadlines and timeout handling.
- [ ] Add token and cost monitoring.
- [ ] Implement a response cache with tenant isolation.
- [ ] Evaluate multiple models against the same dataset.
- [ ] Build a streaming frontend integration.
- [ ] Implement a resilient model gateway.

## 76. Expert Challenges

### Challenge 1: Multi-Provider Gateway

Create a model gateway that supports multiple providers, centralized configuration, model allowlists, and fallback behavior.

### Challenge 2: Cost-Aware Routing

Build a router that chooses models based on estimated complexity, capability requirements, and cost limits.

### Challenge 3: Multimodal Assistant

Create an application that accepts text and images, routes requests to a compatible model, and handles multimodal output.

### Challenge 4: Production Model Observability

Track token usage, latency, model identity, retry count, fallback count, and error rate for every model request.

### Challenge 5: Model Evaluation Framework

Create a benchmark dataset and compare candidate models for quality, latency, cost, and reliability.

---

# PART 28 — REVISION CHECKLIST

## 77. Model Fundamentals

- [ ] Language models
- [ ] Chat models
- [ ] Traditional LLMs
- [ ] BaseLanguageModel
- [ ] BaseChatModel
- [ ] Provider integrations
- [ ] Model factory
- [ ] Model initialization

## 78. Model Execution

- [ ] `invoke()`
- [ ] `ainvoke()`
- [ ] `batch()`
- [ ] `abatch()`
- [ ] `batch_as_completed()`
- [ ] `stream()`
- [ ] `astream()`
- [ ] `astream_events()`

## 79. Messages

- [ ] SystemMessage
- [ ] HumanMessage
- [ ] AIMessage
- [ ] ToolMessage
- [ ] AIMessageChunk
- [ ] Message roles
- [ ] Message content
- [ ] Content blocks
- [ ] Response metadata
- [ ] Usage metadata

## 80. Model Parameters

- [ ] Temperature
- [ ] Top-p
- [ ] max_tokens
- [ ] Stop sequences
- [ ] Frequency penalty
- [ ] Presence penalty
- [ ] Timeout
- [ ] Maximum retries
- [ ] Reasoning effort

## 81. Advanced Model Capabilities

- [ ] Tool calling
- [ ] `bind_tools()`
- [ ] Structured output
- [ ] `with_structured_output()`
- [ ] Model profiles
- [ ] Capability detection
- [ ] Multimodal input
- [ ] Multimodal output
- [ ] Reasoning-capable models
- [ ] Model routing
- [ ] Model fallback
- [ ] Model caching

## 82. Production Engineering

- [ ] Centralized model factory
- [ ] Provider configuration
- [ ] Secret management
- [ ] Token monitoring
- [ ] Cost estimation
- [ ] Request deadlines
- [ ] Retry strategy
- [ ] Fallback strategy
- [ ] Rate limiting
- [ ] Testing
- [ ] Model evaluation
- [ ] Observability
- [ ] Security

---

# PART 29 — QUICK REFERENCE

## 83. Important Imports

```python
from langchain.chat_models import init_chat_model

from langchain.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langchain_core.language_models import (
    BaseLanguageModel
)

from langchain_core.language_models.chat_models import (
    BaseChatModel
)

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel
)
```

## 84. Important Model Methods

| Method                       | Purpose                         |
| ---------------------------- | ------------------------------- |
| `invoke()`                 | Synchronous model execution     |
| `ainvoke()`                | Asynchronous model execution    |
| `batch()`                  | Multiple synchronous requests   |
| `abatch()`                 | Multiple asynchronous requests  |
| `batch_as_completed()`     | Results as requests finish      |
| `stream()`                 | Incremental synchronous output  |
| `astream()`                | Incremental asynchronous output |
| `astream_events()`         | Asynchronous execution events   |
| `bind()`                   | Bind additional model arguments |
| `bind_tools()`             | Bind tool definitions           |
| `with_structured_output()` | Request schema-based output     |
| `with_retry()`             | Add retry behavior              |
| `with_fallbacks()`         | Add fallback models             |
| `with_config()`            | Attach Runnable configuration   |

## 85. Important Message Attributes

| Attribute              | Purpose                       |
| ---------------------- | ----------------------------- |
| `content`            | Message content               |
| `text`               | Text projection               |
| `content_blocks`     | Standardized content blocks   |
| `tool_calls`         | Parsed tool requests          |
| `invalid_tool_calls` | Invalid tool-call information |
| `usage_metadata`     | Token usage                   |
| `response_metadata`  | Provider response metadata    |
| `id`                 | Message identifier            |

---

# 86. Final Mental Model

```text
                  LANGCHAIN MODELS
                         |
             +-----------+-----------+
             |                       |
             v                       v
         Chat Models             Traditional LLMs
             |
             v
        BaseChatModel
             |
    +--------+---------+
    |        |         |
    v        v         v
  Models  Messages  Capabilities
    |        |         |
    |        |         +---- Tool Calling
    |        |         +---- Structured Output
    |        |         +---- Multimodal
    |        |         +---- Reasoning
    |        |
    |        +---- SystemMessage
    |        +---- HumanMessage
    |        +---- AIMessage
    |        +---- ToolMessage
    |        +---- AIMessageChunk
    |
    +---- invoke
    +---- ainvoke
    +---- batch
    +---- abatch
    +---- stream
    +---- astream
    +---- astream_events
    |
    v
 Model Configuration
    |
    +---- Temperature
    +---- max_tokens
    +---- top_p
    +---- Timeout
    +---- Retries
    +---- Reasoning Effort
    |
    v
 Production Engineering
    |
    +---- Model Routing
    +---- Fallbacks
    +---- Caching
    +---- Token Tracking
    +---- Cost Management
    +---- Observability
```

**Core concepts to remember:**

1. `BaseChatModel` is the primary abstraction for modern chat model integrations.
2. `init_chat_model()` provides a common model initialization interface.
3. Messages are the standard representation of conversational input and output.
4. `AIMessage` represents a complete response; `AIMessageChunk` represents streaming output.
5. `bind_tools()` exposes tools to compatible models but does not itself execute them.
6. `with_structured_output()` requests schema-based responses from compatible models.
7. Model capabilities and parameters vary across providers.
8. Production model systems require validation, observability, security, cost management, and resilience.

---

# 87. Official Documentation and References

### Core model documentation

1. [LangChain Models](https://docs.langchain.com/oss/python/langchain/models)
2. [LangChain Core — Language Models](https://reference.langchain.com/python/langchain-core/language_models)
3. [BaseChatModel API Reference](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel)
4. [Chat Model Integrations](https://docs.langchain.com/oss/python/integrations/chat)

### Messages and model capabilities

5. [Messages](https://docs.langchain.com/oss/python/langchain/messages)
6. [AIMessage API Reference](https://reference.langchain.com/python/langchain-core/messages/AIMessage)
7. [AIMessageChunk API Reference](https://reference.langchain.com/python/langchain-core/messages/AIMessageChunk)
8. [Model Profiles](https://reference.langchain.com/python/langchain-core/language_models/model_profile)

### Advanced model integration

9. [Tool Calling](https://docs.langchain.com/oss/python/langchain/models#tool-calling)
10. [Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
11. [Multimodal Messages](https://docs.langchain.com/oss/python/langchain/messages)
12. [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)

**Version note:** These notes use modern LangChain Python model interfaces. Provider packages evolve independently, so verify model identifiers, parameter names, supported capabilities, and package versions against the current provider integration documentation before deployment.

---
