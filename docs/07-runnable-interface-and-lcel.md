
# 07. Runnables and LangChain Expression Language (LCEL)

## 1. Learning Objectives

After completing this chapter, you should be able to:

- Understand the Runnable abstraction and its role in LangChain.
- Explain LangChain Expression Language (LCEL).
- Compose complex workflows using the `|` operator.
- Understand `RunnableSequence` and `RunnableParallel`.
- Use `RunnableLambda`, `RunnablePassthrough`, and `RunnableBranch`.
- Transform, assign, and select data between pipeline stages.
- Execute pipelines synchronously, asynchronously, in batches, and as streams.
- Configure execution using `RunnableConfig`.
- Implement retries, fallbacks, and error handling.
- Understand streaming behavior and identify streaming blockers.
- Inspect, test, trace, and optimize Runnable pipelines.
- Build production-oriented LCEL workflows.

---

# PART 1 — RUNNABLE FUNDAMENTALS

## 2. What Is a Runnable?

A **Runnable** is a standardized unit of computation in LangChain.

It represents a component that accepts an input, performs an operation, and produces an output.

A Runnable may represent:

- A prompt template.
- A chat model.
- An output parser.
- A retriever.
- A Python function.
- A data transformation.
- A complete multi-step pipeline.
- A parallel execution workflow.

The Runnable interface gives these components a common execution model.

### 2.1 Basic Concept

```text
             Input
               |
               v
        +--------------+
        |   Runnable   |
        +--------------+
               |
               v
            Output
```

Example:

```python
from langchain_core.runnables import RunnableLambda

def add_ten(number: int) -> int:
    return number + 10

runnable = RunnableLambda(add_ten)

result = runnable.invoke(5)

print(result)
```

Output:

```text
15
```

The Python function becomes a Runnable and can now participate in LangChain composition, configuration, and tracing.

### 2.2 Why Does LangChain Use Runnables?

Without a common interface, every component could require a different execution method.

For example:

```python
prompt.format(...)
model.invoke(...)
parser.parse(...)
```

A Runnable-based workflow standardizes how components are executed and composed.

| Without Runnable composition      | With Runnable composition   |
| --------------------------------- | --------------------------- |
| Manually connect components       | Declarative pipelines       |
| Different execution conventions   | Common execution interface  |
| Custom batching logic             | Standard batch methods      |
| Custom asynchronous orchestration | Standard async methods      |
| Manual component tracing          | Runnable-compatible tracing |
| Difficult pipeline composition    | Reusable Runnable sequences |

### 2.3 Runnable Input and Output

A Runnable can conceptually be represented as:

```text
Runnable[InputType, OutputType]
```

For example:

```text
Runnable[str, int]
```

means a Runnable that accepts a string and returns an integer.

Another example:

```text
Runnable[dict, AIMessage]
```

means a Runnable that accepts a dictionary and returns an AI message.

Python type annotations and Runnable schemas can describe these contracts, although runtime validation depends on the component and configuration.

### 2.4 Core Runnable Characteristics

A Runnable can expose:

1. Invocation.
2. Asynchronous invocation.
3. Batch execution.
4. Asynchronous batch execution.
5. Streaming.
6. Asynchronous streaming.
7. Event streaming.
8. Configuration.
9. Composition.
10. Schema inspection.

Not every custom Runnable implements every capability with equally efficient native behavior. The default implementation may adapt one execution mode to another.

---

# PART 2 — RUNNABLE EXECUTION METHODS

## 3. Core Execution Methods

The Runnable interface provides a common set of execution methods.

| Method               | Purpose                                          |
| -------------------- | ------------------------------------------------ |
| `invoke()`         | Execute one input synchronously                  |
| `ainvoke()`        | Execute one input asynchronously                 |
| `batch()`          | Execute multiple inputs                          |
| `abatch()`         | Execute multiple inputs asynchronously           |
| `stream()`         | Stream output chunks synchronously               |
| `astream()`        | Stream output chunks asynchronously              |
| `astream_events()` | Receive execution lifecycle and streaming events |
| `transform()`      | Transform an iterator of input chunks            |
| `atransform()`     | Asynchronously transform input chunks            |

## 3.1 invoke()

`invoke()` executes a Runnable with one input and returns its final output.

```python
from langchain_core.runnables import RunnableLambda

def square(number: int) -> int:
    return number ** 2

runnable = RunnableLambda(square)

result = runnable.invoke(5)

print(result)
```

Output:

```text
25
```

Use `invoke()` when:

- Processing a single request.
- Running a synchronous application.
- Executing a simple pipeline.
- Testing a Runnable.

## 3.2 ainvoke()

`ainvoke()` is the asynchronous execution method.

```python
import asyncio

from langchain_core.runnables import RunnableLambda

async def square(number: int) -> int:
    return number ** 2

runnable = RunnableLambda(square)

async def main():
    result = await runnable.ainvoke(5)
    print(result)

asyncio.run(main())
```

Output:

```text
25
```

Use `ainvoke()` when:

- Building asynchronous APIs.
- Working with FastAPI.
- Handling concurrent user requests.
- Integrating asynchronous services.

Important:

- `ainvoke()` does not automatically make every underlying operation natively asynchronous.
- A Runnable may use a thread pool to adapt synchronous execution.
- Prefer native asynchronous functions and integrations when available.

## 3.3 batch()

`batch()` processes multiple inputs.

```python
from langchain_core.runnables import RunnableLambda

def square(number: int) -> int:
    return number ** 2

runnable = RunnableLambda(square)

results = runnable.batch([1, 2, 3, 4, 5])

print(results)
```

Output:

```python
[1, 4, 9, 16, 25]
```

Conceptually:

```text
Input list
    |
    v
+------------------+
| Runnable.batch() |
+------------------+
    |
    +----> Input 1 ----> Output 1
    +----> Input 2 ----> Output 2
    +----> Input 3 ----> Output 3
    +----> Input 4 ----> Output 4
    |
    v
Ordered result list
```

Batching is useful for:

- Embedding generation.
- Document processing.
- Bulk classification.
- Multiple independent LLM requests.
- Offline data processing.

### Batch configuration

```python
results = runnable.batch(
    [1, 2, 3, 4, 5],
    config={
        "max_concurrency": 2
    }
)
```

`max_concurrency` limits concurrent work where the Runnable's execution strategy supports it.

Batching does not necessarily mean one provider-side batch API request. The default implementation may invoke individual inputs concurrently.

## 3.4 abatch()

Asynchronous batch execution:

```python
import asyncio

from langchain_core.runnables import RunnableLambda

async def process(number: int) -> int:
    await asyncio.sleep(0.1)
    return number * 10

runnable = RunnableLambda(process)

async def main():
    results = await runnable.abatch(
        [1, 2, 3, 4, 5],
        config={"max_concurrency": 3}
    )

    print(results)

asyncio.run(main())
```

Output:

```python
[10, 20, 30, 40, 50]
```

Use `abatch()` for asynchronous bulk workloads.

## 3.5 stream()

`stream()` yields output chunks as they become available.

```python
from langchain_core.runnables import RunnableLambda

def generate_text(text: str):
    for word in text.split():
        yield word + " "

runnable = RunnableLambda(generate_text)

for chunk in runnable.stream("LangChain supports streaming output"):
    print(chunk, end="")
```

The actual streaming behavior depends on the Runnable's implementation.

A model can stream generated tokens, while a normal Python function may simply return one complete result.

## 3.6 astream()

Asynchronous streaming:

```python
import asyncio

from langchain_core.runnables import RunnableLambda

async def generate_text(text: str):
    for word in text.split():
        yield word + " "

runnable = RunnableLambda(generate_text)

async def main():
    async for chunk in runnable.astream(
        "LangChain supports asynchronous streaming"
    ):
        print(chunk, end="")

asyncio.run(main())
```

Use asynchronous streaming for:

- Real-time AI chat interfaces.
- Streaming API responses.
- Long-running generation.
- Incremental processing.

## 3.7 astream_events()

`astream_events()` exposes execution events rather than only the final output.

Events can help inspect:

- Runnable starts.
- Runnable ends.
- Runnable errors.
- Model execution.
- Prompt execution.
- Token or chunk streaming.
- Nested Runnable activity.

Example:

```python
async for event in chain.astream_events(
    {"question": "What is RAG?"},
    version="v2"
):
    print(event["event"])
    print(event["name"])
    print(event["data"])
```

Typical event names include:

```text
on_chain_start
on_chain_end
on_chain_stream

on_prompt_start
on_prompt_end

on_chat_model_start
on_chat_model_stream
on_chat_model_end

on_retriever_start
on_retriever_end
```

Exact events depend on the components involved.

### Event structure

An event commonly contains:

| Field          | Description                            |
| -------------- | -------------------------------------- |
| `event`      | Lifecycle event name                   |
| `name`       | Runnable or component name             |
| `run_id`     | Unique execution identifier            |
| `parent_ids` | Parent execution identifiers           |
| `tags`       | Associated tags                        |
| `metadata`   | Execution metadata                     |
| `data`       | Event-specific input, output, or chunk |

### Why event streaming matters

Suppose a RAG pipeline contains:

```text
Question
   |
Retriever
   |
Document formatting
   |
Prompt
   |
LLM
   |
Parser
   |
Answer
```

A final answer alone does not show which stage caused a delay.

Event streaming helps identify the stage responsible for latency, failures, or unexpected output.

---

# PART 3 — LANGCHAIN EXPRESSION LANGUAGE

## 4. What Is LCEL?

**LangChain Expression Language (LCEL)** is a declarative way to compose Runnables into larger workflows.

It uses the pipe operator:

```python
|
```

The output of one Runnable becomes the input of the next Runnable.

### 4.1 Basic LCEL Pipeline

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({
    "topic": "Retrieval Augmented Generation"
})

print(result)
```

Pipeline:

```text
Input Dictionary
       |
       v
ChatPromptTemplate
       |
       v
Chat Model
       |
       v
StrOutputParser
       |
       v
String Output
```

### 4.2 LCEL Composition Rules

A typical LCEL pipeline follows these rules:

1. Each stage receives the previous stage's output.
2. Each stage produces an output for the next stage.
3. The pipe operator composes compatible Runnable components.
4. A compatible dictionary can be converted into a parallel Runnable.
5. A compatible callable can be wrapped as a Runnable.
6. The final pipeline can use Runnable execution methods.

### 4.3 Why Use LCEL?

| Feature            | Benefit                                             |
| ------------------ | --------------------------------------------------- |
| Declarative syntax | Readable pipeline definitions                       |
| Composition        | Reusable components                                 |
| Streaming          | Supports chunk propagation when components allow it |
| Async              | Supports asynchronous execution                     |
| Batching           | Supports multiple inputs                            |
| Parallelism        | Runs independent branches concurrently              |
| Tracing            | Integrates with Runnable callbacks and tracing      |
| Configuration      | Applies execution settings to pipelines             |

LCEL is particularly useful when a workflow consists of connected components with clear input/output contracts.

---

# PART 4 — RUNNABLE SEQUENCE

## 5. RunnableSequence

`RunnableSequence` executes Runnables sequentially.

The output of one step becomes the input of the next.

### 5.1 Architecture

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

### 5.2 Example

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSequence
)

def add_five(number: int) -> int:
    return number + 5

def multiply_two(number: int) -> int:
    return number * 2

def subtract_three(number: int) -> int:
    return number - 3

pipeline = RunnableSequence(
    RunnableLambda(add_five),
    RunnableLambda(multiply_two),
    RunnableLambda(subtract_three)
)

result = pipeline.invoke(10)

print(result)
```

Execution:

```text
10
 |
 + 5 = 15
 |
 x 2 = 30
 |
 - 3 = 27
```

Output:

```text
27
```

### 5.3 Equivalent LCEL Syntax

```python
pipeline = (
    RunnableLambda(add_five)
    | RunnableLambda(multiply_two)
    | RunnableLambda(subtract_three)
)
```

Both approaches construct a sequential Runnable pipeline.

### 5.4 When to Use RunnableSequence

Use it when:

- Each step depends on the previous step.
- A prompt must be passed to a model.
- A model response must be parsed.
- Retrieved documents must be formatted before generation.
- A multi-step transformation must execute in a fixed order.

### 5.5 Streaming Behavior

A sequence can preserve streaming when its components support the required streaming transformations.

Important distinction:

- `invoke()` returns a final result.
- `stream()` can return incremental chunks.
- A sequence can stream through compatible components.
- A blocking component can delay downstream streaming.

For example:

```text
Streaming Model
      |
      v
Streaming Parser
      |
      v
Incremental Output
```

But:

```text
Streaming Model
      |
      v
Blocking Transformation
      |
      v
Streaming begins after transformation finishes
```

`RunnableLambda` does not implement streaming transformation by default. If a custom stage must transform chunks incrementally, consider `RunnableGenerator` or a custom Runnable implementing `transform()`.

---

# PART 5 — RUNNABLE PARALLEL

## 6. RunnableParallel

`RunnableParallel` executes multiple Runnable branches concurrently using the same input.

It returns a dictionary containing each branch's output.

### 6.1 Architecture

```text
                   Input
                     |
                     v
              RunnableParallel
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Branch A   Branch B   Branch C
          |          |          |
          v          v          v
       Output A   Output B   Output C
          |          |          |
          +----------+----------+
                     |
                     v
              Output Dictionary
```

### 6.2 Basic Example

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel
)

def word_count(text: str) -> int:
    return len(text.split())

def character_count(text: str) -> int:
    return len(text)

def uppercase(text: str) -> str:
    return text.upper()

parallel = RunnableParallel(
    words=RunnableLambda(word_count),
    characters=RunnableLambda(character_count),
    uppercase=RunnableLambda(uppercase)
)

result = parallel.invoke("LangChain supports parallel execution")

print(result)
```

Output:

```python
{
    "words": 4,
    "characters": 38,
    "uppercase": "LANGCHAIN SUPPORTS PARALLEL EXECUTION"
}
```

### 6.3 Dictionary-Based Parallel Composition

LCEL automatically coerces compatible dictionaries into parallel Runnables.

```python
parallel = {
    "word_count": RunnableLambda(word_count),
    "uppercase": RunnableLambda(uppercase)
}

result = parallel["word_count"].invoke("Hello world")
```

For a composed pipeline, use the dictionary as a stage:

```python
chain = (
    RunnableLambda(lambda text: text.strip())
    | {
        "words": RunnableLambda(word_count),
        "uppercase": RunnableLambda(uppercase)
    }
)
```

### 6.4 Parallel LLM Processing

Suppose an application needs:

- A summary.
- A sentiment classification.
- A list of keywords.

These tasks can run independently.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

parser = StrOutputParser()

summary_chain = (
    ChatPromptTemplate.from_template(
        "Summarize this text: {text}"
    )
    | model
    | parser
)

sentiment_chain = (
    ChatPromptTemplate.from_template(
        "Classify the sentiment of this text: {text}"
    )
    | model
    | parser
)

keyword_chain = (
    ChatPromptTemplate.from_template(
        "Extract important keywords from this text: {text}"
    )
    | model
    | parser
)

analysis_chain = RunnableParallel(
    summary=summary_chain,
    sentiment=sentiment_chain,
    keywords=keyword_chain
)

result = analysis_chain.invoke({
    "text": "LangChain helps developers build applications powered by language models."
})

print(result)
```

### 6.5 RunnableParallel vs RunnableSequence

| Feature    | RunnableSequence                    | RunnableParallel               |
| ---------- | ----------------------------------- | ------------------------------ |
| Execution  | Sequential                          | Concurrent branches            |
| Input      | Previous stage output               | Same input for each branch     |
| Output     | Final stage output                  | Dictionary of branch outputs   |
| Dependency | Later steps depend on earlier steps | Branches are independent       |
| Use case   | Prompt → model → parser           | Summary + sentiment + keywords |

### 6.6 Important Parallelism Considerations

Parallel execution does not automatically mean distributed execution.

It may use local concurrency mechanisms depending on the execution mode and Runnable implementation.

Production considerations:

- Provider rate limits.
- Maximum concurrency.
- API connection pools.
- Token consumption.
- Timeouts.
- Memory usage.
- Branch failure behavior.
- Cancellation and partial results.

Do not create hundreds of concurrent LLM calls without explicit concurrency control.

---

# PART 6 — RUNNABLE LAMBDA

## 7. RunnableLambda

`RunnableLambda` converts a Python callable into a Runnable.

It is useful when standard Runnable components are not sufficient for a custom transformation.

### 7.1 Basic Syntax

```python
from langchain_core.runnables import RunnableLambda

def process_text(text: str) -> str:
    return text.strip().lower()

runnable = RunnableLambda(process_text)

result = runnable.invoke("  HELLO LANGCHAIN  ")

print(result)
```

Output:

```text
hello langchain
```

### 7.2 Use in LCEL

```python
chain = (
    RunnableLambda(lambda x: x.strip())
    | RunnableLambda(lambda x: x.lower())
    | RunnableLambda(lambda x: x.replace(" ", "_"))
)

print(chain.invoke("LangChain Expression Language"))
```

Output:

```text
langchain_expression_language
```

### 7.3 Transforming Structured Data

```python
from langchain_core.runnables import RunnableLambda

def normalize_user(data: dict) -> dict:
    return {
        "name": data["name"].strip().title(),
        "email": data["email"].strip().lower()
    }

normalize_chain = RunnableLambda(normalize_user)

result = normalize_chain.invoke({
    "name": "  himanshu satpute ",
    "email": " HIMANSHU@EXAMPLE.COM "
})

print(result)
```

### 7.4 Asynchronous RunnableLambda

```python
import asyncio

from langchain_core.runnables import RunnableLambda

async def fetch_data(user_id: int) -> dict:
    await asyncio.sleep(0.1)

    return {
        "user_id": user_id,
        "status": "active"
    }

runnable = RunnableLambda(fetch_data)

async def main():
    result = await runnable.ainvoke(101)
    print(result)

asyncio.run(main())
```

### 7.5 RunnableLambda Limitations

`RunnableLambda` is best suited for normal function execution.

It is not the default choice for custom incremental streaming transformations.

Use:

| Requirement                        | Recommended abstraction                |
| ---------------------------------- | -------------------------------------- |
| Normal Python function             | `RunnableLambda`                     |
| Asynchronous function              | `RunnableLambda` with async callable |
| Chunk-by-chunk transformation      | `RunnableGenerator`                  |
| Advanced custom lifecycle behavior | Custom Runnable                        |

### 7.6 Returning a Runnable from RunnableLambda

A `RunnableLambda` can return another Runnable. The returned Runnable is then invoked or streamed as part of execution.

This enables dynamic routing, although `RunnableBranch` is usually clearer for simple condition-based routing.

---

# PART 7 — RUNNABLE PASSTHROUGH

## 8. RunnablePassthrough

`RunnablePassthrough` passes input through unchanged.

It is useful when a pipeline needs to preserve original data while adding or computing additional fields.

### 8.1 Basic Example

```python
from langchain_core.runnables import RunnablePassthrough

runnable = RunnablePassthrough()

result = runnable.invoke({
    "question": "What is LCEL?"
})

print(result)
```

Output:

```python
{
    "question": "What is LCEL?"
}
```

### 8.2 RunnablePassthrough.assign()

`.assign()` adds computed fields to an input dictionary while preserving its existing fields.

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)

chain = RunnablePassthrough.assign(
    word_count=RunnableLambda(
        lambda data: len(data["text"].split())
    )
)

result = chain.invoke({
    "text": "LangChain provides Runnable abstractions"
})

print(result)
```

Output:

```python
{
    "text": "LangChain provides Runnable abstractions",
    "word_count": 4
}
```

### 8.3 Multiple Assignments

```python
chain = RunnablePassthrough.assign(
    word_count=RunnableLambda(
        lambda data: len(data["text"].split())
    ),
    uppercase=RunnableLambda(
        lambda data: data["text"].upper()
    )
)

result = chain.invoke({
    "text": "Runnable composition"
})

print(result)
```

Output:

```python
{
    "text": "Runnable composition",
    "word_count": 2,
    "uppercase": "RUNNABLE COMPOSITION"
}
```

### 8.4 Important: Assignment Input

The functions passed to `assign()` receive the current mapping, not just an individual field.

For example:

```python
lambda data: data["text"]
```

is different from:

```python
lambda text: text.upper()
```

The second example expects a string, but the assignment receives a dictionary.

### 8.5 Practical Use Case: RAG Pipeline

A RAG pipeline may need to preserve the original question while adding retrieved context.

```python
from langchain_core.runnables import RunnablePassthrough

# retriever is an existing Runnable retriever.

rag_input = RunnablePassthrough.assign(
    context=lambda data: retriever.invoke(data["question"])
)
```

Conceptually:

```text
Original Input
     |
     v
RunnablePassthrough.assign()
     |
     +------ question
     |
     +------ context from retriever
     |
     v
Enriched Dictionary
```

This is useful when downstream prompt templates need both original input and derived data.

---

# PART 8 — PICK AND ASSIGN

## 9. Selecting and Adding Dictionary Fields

Runnables provide methods for working with dictionary outputs.

Two useful operations are:

- `assign()`: Add computed fields.
- `pick()`: Select existing fields.

### 9.1 pick()

```python
from langchain_core.runnables import RunnableLambda

chain = (
    RunnableLambda(
        lambda text: {
            "text": text,
            "length": len(text),
            "uppercase": text.upper()
        }
    )
    .pick(["text", "length"])
)

result = chain.invoke("LangChain")

print(result)
```

Output:

```python
{
    "text": "LangChain",
    "length": 9
}
```

### 9.2 assign() and pick() Together

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)

chain = (
    RunnablePassthrough.assign(
        length=lambda data: len(data["text"]),
        uppercase=lambda data: data["text"].upper()
    )
    .pick(["length", "uppercase"])
)

result = chain.invoke({
    "text": "LangChain"
})

print(result)
```

Output:

```python
{
    "length": 9,
    "uppercase": "LANGCHAIN"
}
```

### 9.3 Difference

| Operation               | Purpose               |
| ----------------------- | --------------------- |
| `RunnablePassthrough` | Preserve input        |
| `assign()`            | Add fields            |
| `pick()`              | Select fields         |
| `RunnableLambda`      | Custom transformation |

---

# PART 9 — RUNNABLE BRANCH

## 10. RunnableBranch

`RunnableBranch` provides conditional routing.

It evaluates conditions in order and executes the first matching branch. The final branch acts as the default fallback.

### 10.1 Architecture

```text
                Input
                  |
                  v
           Condition 1?
             /     \
           Yes      No
            |        |
            v        v
        Branch A  Condition 2?
                    /     \
                  Yes      No
                   |        |
                   v        v
               Branch B  Default
                   |        |
                   +---+----+
                       |
                       v
                     Output
```

### 10.2 Basic Example

```python
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda
)

def short_response(data: dict) -> str:
    return "Short answer requested."

def detailed_response(data: dict) -> str:
    return "Detailed explanation requested."

def default_response(data: dict) -> str:
    return "Standard response requested."

branch = RunnableBranch(
    (
        lambda data: data["length"] == "short",
        RunnableLambda(short_response)
    ),
    (
        lambda data: data["length"] == "detailed",
        RunnableLambda(detailed_response)
    ),
    RunnableLambda(default_response)
)

result = branch.invoke({
    "length": "detailed"
})

print(result)
```

Output:

```text
Detailed explanation requested.
```

### 10.3 Conditional Model Routing

A production application might select a model based on task complexity.

```python
from langchain_core.runnables import RunnableBranch

# Assume simple_chain and advanced_chain are existing Runnables.

router = RunnableBranch(
    (
        lambda data: data["complexity"] == "simple",
        simple_chain
    ),
    advanced_chain
)
```

This is useful for:

- Cost-aware model routing.
- Different prompt strategies.
- Different retrieval workflows.
- Task-specific processing.
- Conditional validation.

### 10.4 Branch vs Parallel

| Feature     | RunnableBranch         | RunnableParallel              |
| ----------- | ---------------------- | ----------------------------- |
| Purpose     | Conditional routing    | Concurrent execution          |
| Execution   | Selected branch        | Multiple branches             |
| Conditions  | Required               | Not required                  |
| Output      | Selected branch output | Dictionary of outputs         |
| Typical use | Model selection        | Multiple independent analyses |

---

# PART 10 — DATA MAPPING IN LCEL

## 11. Input Mapping and Data Flow

One of the most important LCEL skills is understanding how input data moves between stages.

Consider:

```python
chain = prompt | model | parser
```

The prompt receives a dictionary, the model receives prompt messages, and the parser receives a model response.

Each component has its own input and output contract.

### 11.1 Using itemgetter

Python's `operator.itemgetter` is useful for selecting values from dictionaries.

```python
from operator import itemgetter

from langchain_core.runnables import RunnableLambda

question_chain = RunnableLambda(
    itemgetter("question")
)

result = question_chain.invoke({
    "question": "What is LCEL?",
    "user_id": 101
})

print(result)
```

Output:

```text
What is LCEL?
```

### 11.2 Mapping Different Inputs

```python
from operator import itemgetter

from langchain_core.runnables import RunnableParallel

input_mapper = RunnableParallel(
    question=itemgetter("question"),
    user_id=itemgetter("user_id"),
    language=itemgetter("language")
)

result = input_mapper.invoke({
    "question": "Explain Runnables",
    "user_id": 101,
    "language": "English",
    "unused": True
})
```

Output:

```python
{
    "question": "Explain Runnables",
    "user_id": 101,
    "language": "English"
}
```

### 11.3 Combining Mapping and Prompting

```python
from operator import itemgetter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    """
    Question: {question}
    Language: {language}

    Answer the question in the requested language.
    """
)

chain = (
    RunnableParallel(
        question=itemgetter("question"),
        language=itemgetter("language")
    )
    | prompt
    | model
    | StrOutputParser()
)

result = chain.invoke({
    "question": "What is a Runnable?",
    "language": "English",
    "user_id": 101
})
```

The mapper selects only the required input fields before prompt execution.

---

# PART 11 — RUNNABLE CONFIGURATION

## 12. RunnableConfig

`RunnableConfig` controls how a Runnable executes.

Configuration can include:

- Tags.
- Metadata.
- Maximum concurrency.
- Recursion limits.
- Run names.
- Configurable fields.
- Callbacks.

### 12.1 Basic Configuration

```python
result = chain.invoke(
    {"question": "What is LCEL?"},
    config={
        "run_name": "lcel-explanation",
        "tags": ["documentation", "learning"],
        "metadata": {
            "user_id": "user-101",
            "environment": "development"
        }
    }
)
```

### 12.2 Configuration Fields

| Field               | Purpose                                     |
| ------------------- | ------------------------------------------- |
| `tags`            | Labels for tracing and filtering            |
| `metadata`        | Additional execution context                |
| `run_name`        | Human-readable execution name               |
| `max_concurrency` | Limits concurrent execution where supported |
| `recursion_limit` | Limits nested Runnable execution            |
| `callbacks`       | Registers callback handlers                 |
| `configurable`    | Supplies configurable Runnable values       |

### 12.3 Tags

Tags help organize and filter execution traces.

```python
config = {
    "tags": [
        "rag",
        "production",
        "question-answering"
    ]
}

result = chain.invoke(
    {"question": "Explain vector databases"},
    config=config
)
```

### 12.4 Metadata

Metadata provides contextual information for observability.

```python
config = {
    "metadata": {
        "request_id": "req-1001",
        "tenant_id": "tenant-01",
        "environment": "production"
    }
}
```

Do not place passwords, API keys, access tokens, or unnecessary personal data in metadata.

### 12.5 with_config()

`with_config()` binds configuration to a Runnable.

```python
configured_chain = chain.with_config(
    run_name="customer-support-chain",
    tags=["support", "production"]
)

result = configured_chain.invoke({
    "question": "How do I reset my password?"
})
```

### 12.6 Configuration Propagation

Composed Runnables generally propagate configuration to nested components.

```text
Parent Runnable
      |
      | config
      v
RunnableSequence
      |
      +---- Prompt
      |
      +---- Model
      |
      +---- Parser
```

Custom wrappers should preserve and forward the supplied configuration when they invoke nested Runnables. Dropping configuration can break tracing, callbacks, and concurrency settings.

---

# PART 12 — RETRIES AND FALLBACKS

## 13. with_retry()

`with_retry()` adds retry behavior to a Runnable.

It is useful when a temporary failure may succeed on another attempt.

Examples:

- Temporary network errors.
- Transient provider errors.
- Rate-limit responses, when retrying is appropriate.
- Temporary upstream service failures.

### 13.1 Basic Example

```python
from langchain_core.runnables import RunnableLambda

def unstable_operation(value: int) -> int:
    # Replace with an operation that can fail temporarily.
    return value * 2

runnable = RunnableLambda(unstable_operation)

retry_chain = runnable.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)

result = retry_chain.invoke(10)
```

### 13.2 Select Exceptions

```python
retry_chain = runnable.with_retry(
    retry_if_exception_type=(ConnectionError, TimeoutError),
    stop_after_attempt=3,
    wait_exponential_jitter=True
)
```

The exact exception classes should match the integration and operation being retried.

### 13.3 Retry Strategy

```text
Request
   |
   v
Operation
   |
   +---- Success ----> Return
   |
   +---- Temporary Failure
                 |
                 v
             Retry Policy
                 |
          +------+------+
          |             |
       Attempts      Attempts
       Remaining     Exhausted
          |             |
          v             v
       Retry         Raise Error
```

### 13.4 Retry Best Practices

- Retry only transient errors.
- Set a maximum number of attempts.
- Use exponential backoff with jitter where appropriate.
- Respect provider retry-after instructions.
- Avoid retrying permanent validation failures.
- Avoid retrying unauthorized requests without correcting credentials.
- Consider total request deadlines.
- Use idempotency controls for operations with side effects.

A retry can duplicate side effects if an operation partially succeeds before failing.

## 14. with_fallbacks()

`with_fallbacks()` allows another Runnable to execute when the primary Runnable fails with a configured exception.

### 14.1 Basic Example

```python
from langchain_core.runnables import RunnableLambda

def primary_operation(value: str) -> str:
    raise ConnectionError("Primary service unavailable")

def fallback_operation(value: str) -> str:
    return f"Fallback result for: {value}"

primary = RunnableLambda(primary_operation)
fallback = RunnableLambda(fallback_operation)

chain = primary.with_fallbacks(
    [fallback],
    exceptions_to_handle=(ConnectionError,)
)

result = chain.invoke("Hello")
print(result)
```

Output:

```text
Fallback result for: Hello
```

### 14.2 Model Fallback

A production application may use a primary model and a secondary model.

```python
# Assume primary_model and fallback_model are compatible model Runnables.

model_with_fallback = primary_model.with_fallbacks(
    [fallback_model]
)
```

### 14.3 Retry vs Fallback

| Feature           | Retry                     | Fallback                    |
| ----------------- | ------------------------- | --------------------------- |
| Main purpose      | Repeat failed operation   | Switch to another operation |
| Primary component | Same component            | Different component         |
| Typical use       | Temporary network failure | Provider outage             |
| Cost              | May increase attempts     | May invoke another service  |
| Main risk         | Duplicate side effects    | Different output behavior   |

### 14.4 Combined Retry and Fallback

```python
resilient_model = (
    primary_model
    .with_retry(
        stop_after_attempt=2,
        wait_exponential_jitter=True
    )
    .with_fallbacks(
        [fallback_model]
    )
)
```

The primary Runnable is retried according to its retry policy before the fallback is used for handled failures.

---

# PART 13 — MODEL BINDING AND TYPE INFORMATION

## 15. bind()

`bind()` attaches additional keyword arguments to a Runnable.

This is useful for binding model parameters.

```python
model_with_settings = model.bind(
    stop=["END"],
    temperature=0
)
```

The supported parameters depend on the underlying model integration.

Example:

```python
chain = prompt | model.bind(
    temperature=0
) | parser
```

Do not assume every provider supports identical model parameters.

## 16. with_types()

`with_types()` attaches input and output type information to a Runnable.

```python
from langchain_core.runnables import RunnableLambda

def uppercase(text: str) -> str:
    return text.upper()

chain = RunnableLambda(uppercase).with_types(
    input_type=str,
    output_type=str
)
```

Type information helps describe a Runnable's expected input and output.

It should not be confused with comprehensive runtime validation. Use Pydantic or explicit validation when actual input enforcement is required.

## 17. Schema Inspection

Runnables expose schema-related information.

Useful interfaces include:

```python
chain.input_schema
chain.output_schema
chain.get_input_schema()
chain.get_output_schema()
chain.config_schema()
```

Example:

```python
print(
    chain.input_schema.model_json_schema()
)

print(
    chain.output_schema.model_json_schema()
)
```

The exact schema depends on the Runnable and its inferred or explicitly declared types.

Use schema inspection to understand pipeline contracts and support tooling.

---

# PART 14 — GRAPH INSPECTION

## 18. get_graph()

`get_graph()` provides a graph representation of a Runnable pipeline.

```python
graph = chain.get_graph()

print(graph)
```

For visualization, the graph can be rendered using supported graph output methods.

```python
image = chain.get_graph().draw_mermaid_png()
```

This requires the relevant graph-rendering dependencies and environment support.

### 18.1 Why Graph Inspection Matters

For a complex pipeline:

```text
Question
   |
Input Mapping
   |
   +-------------------+
   |                   |
Retriever          Query Analyzer
   |                   |
   +---------+---------+
             |
       Context Builder
             |
           Prompt
             |
           Model
             |
           Parser
             |
           Answer
```

Graph inspection helps with:

- Understanding component dependencies.
- Debugging composition.
- Reviewing pipeline structure.
- Communicating architecture.
- Identifying unexpected stages.

A graph representation is an inspection aid; it does not prove that the workflow is correct or production-ready.

---

# PART 15 — STREAMING ARCHITECTURE

## 19. Understanding Runnable Streaming

Streaming means delivering output incrementally instead of waiting for the entire result.

For an LLM, streaming commonly means receiving generated message chunks or tokens as generation progresses.

### 19.1 Non-Streaming Execution

```text
User Request
     |
     v
LLM Generation
     |
     | Wait for complete response
     |
     v
Complete Answer
```

### 19.2 Streaming Execution

```text
User Request
     |
     v
LLM Generation
     |
     +---- Chunk 1
     |
     +---- Chunk 2
     |
     +---- Chunk 3
     |
     +---- Chunk 4
     |
     v
Incremental Response
```

### 19.3 Streaming a Chat Model

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

for chunk in model.stream(
    "Explain LangChain Runnables"
):
    print(chunk.content, end="", flush=True)
```

### 19.4 Streaming an LCEL Chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail."
)

chain = prompt | model | StrOutputParser()

for chunk in chain.stream({
    "topic": "Runnable streaming"
}):
    print(chunk, end="", flush=True)
```

### 19.5 Streaming and RunnableSequence

A sequence preserves streaming when its stages support chunk transformation.

A blocking component can prevent output from reaching the caller until that component finishes.

Example:

```text
Prompt
  |
  v
Streaming Model
  |
  v
Streaming Parser
  |
  v
User Receives Chunks
```

Compare:

```text
Streaming Model
  |
  v
RunnableLambda that waits for complete input
  |
  v
Output becomes available after completion
```

### 19.6 RunnableLambda and Streaming

`RunnableLambda` is designed for normal function execution and does not implement streaming transformation by default.

For custom streaming transformations, use `RunnableGenerator`.

Example:

```python
from typing import Iterator

from langchain_core.runnables import RunnableGenerator

def uppercase_stream(
    chunks: Iterator[str]
) -> Iterator[str]:
    for chunk in chunks:
        yield chunk.upper()

stream_transform = RunnableGenerator(
    uppercase_stream
)
```

This generator processes incoming chunks incrementally.

### 19.7 RunnableGenerator vs RunnableLambda

| Feature                      | RunnableLambda      | RunnableGenerator        |
| ---------------------------- | ------------------- | ------------------------ |
| Normal function              | Yes                 | Generator-oriented       |
| Custom transformation        | Yes                 | Yes                      |
| Incremental chunk processing | Not by default      | Yes                      |
| Typical use                  | Data transformation | Streaming transformation |
| Complexity                   | Lower               | Higher                   |

### 19.8 Streaming Message Chunks

Chat models commonly stream message chunks rather than plain strings.

For example, a chunk may contain:

- Text content.
- Tool-call fragments.
- Usage information, depending on provider and configuration.
- Additional message metadata.

Use the appropriate parser or inspect the chunk structure rather than assuming every chunk is a string.

---

# PART 16 — ASYNCHRONOUS PIPELINES

## 20. Async Execution Architecture

Asynchronous execution is especially useful for I/O-bound applications.

Example:

```text
FastAPI Request
      |
      v
Async Runnable Pipeline
      |
      +------ Async Retriever
      |
      +------ Async Model
      |
      +------ Async Parser
      |
      v
Response
```

### 20.1 Async LCEL Example

```python
import asyncio

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in three points."
)

chain = prompt | model | StrOutputParser()

async def main():
    result = await chain.ainvoke({
        "topic": "Asynchronous programming"
    })

    print(result)

asyncio.run(main())
```

### 20.2 Async Batch

```python
async def main():
    topics = [
        {"topic": "Runnables"},
        {"topic": "LCEL"},
        {"topic": "RunnableParallel"}
    ]

    results = await chain.abatch(
        topics,
        config={"max_concurrency": 3}
    )

    for result in results:
        print(result)

asyncio.run(main())
```

### 20.3 Async Streaming

```python
async def main():
    async for chunk in chain.astream({
        "topic": "LangChain architecture"
    }):
        print(chunk, end="", flush=True)

asyncio.run(main())
```

### 20.4 Async Best Practices

- Use `ainvoke()` inside asynchronous request handlers.
- Avoid blocking the event loop with heavy synchronous work.
- Use native asynchronous integrations where available.
- Set concurrency limits.
- Use timeouts and cancellation policies.
- Avoid creating unbounded tasks.
- Monitor provider connection and rate limits.

Async execution improves I/O concurrency. It does not automatically make CPU-intensive Python code faster.

---

# PART 17 — MESSAGE HISTORY AND RUNNABLES

## 21. RunnableWithMessageHistory

`RunnableWithMessageHistory` is a Runnable wrapper that manages message history for a Runnable-based chat workflow.

It can load historical messages before execution and update history after execution using a configured history provider.

It is useful when building conversational chains that need prior messages.

### 21.1 Conceptual Architecture

```text
User Input
    |
    v
RunnableWithMessageHistory
    |
    +---- Load Conversation History
    |
    v
Prompt with History
    |
    v
Chat Model
    |
    v
Response
    |
    +---- Update Conversation History
    |
    v
Return Response
```

### 21.2 Example

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant."
    ),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "{question}"
    )
])

chain = prompt | model | StrOutputParser()

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]

conversation = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

config = {
    "configurable": {
        "session_id": "session-101"
    }
}

first_response = conversation.invoke(
    {"question": "My name is Himanshu."},
    config=config
)

second_response = conversation.invoke(
    {"question": "What is my name?"},
    config=config
)
```

The second invocation can use the history stored for the same session.

### 21.3 Important Production Considerations

`InMemoryChatMessageHistory` is suitable for examples and local experiments, not durable multi-instance production storage.

For production:

- Use a persistent history backend.
- Separate session identity from user identity.
- Enforce tenant isolation.
- Apply retention policies.
- Protect stored conversation data.
- Handle concurrent updates.
- Avoid trusting user-provided session IDs without authorization.

### 21.4 RunnableWithMessageHistory vs Agent Memory

Do not confuse Runnable-based message history with the state and persistence architecture used by modern LangChain agents and LangGraph.

Use the abstraction appropriate to the workflow.

---

# PART 18 — ADVANCED RUNNABLE COMPOSITION

## 22. Nested Runnable Pipelines

Complex applications can combine sequences, parallel branches, transformations, and conditional routing.

Example:

```text
                     User Query
                         |
                         v
                   Input Processing
                         |
                         v
                    RunnableParallel
                    /              \
                   /                \
            Query Analysis       Context Retrieval
                   \                /
                    \              /
                     v            v
                      Context Merge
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
                         Answer
```

### 22.1 Example: Combined Analysis Pipeline

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough
)

def analyze_query(data: dict) -> str:
    return f"Analyzed: {data['question']}"

def classify_query(data: dict) -> str:
    question = data["question"].lower()

    if "price" in question:
        return "pricing"

    if "error" in question:
        return "technical"

    return "general"

analysis = RunnableParallel(
    query_analysis=RunnableLambda(analyze_query),
    category=RunnableLambda(classify_query),
    original=RunnablePassthrough()
)

result = analysis.invoke({
    "question": "How do I fix this error?"
})

print(result)
```

The branches execute independently and return a combined dictionary.

### 22.2 Reusable Runnable Components

A Runnable can be reused across multiple pipelines.

```python
from langchain_core.runnables import RunnableLambda

normalize_text = RunnableLambda(
    lambda text: text.strip().lower()
)

remove_extra_spaces = RunnableLambda(
    lambda text: " ".join(text.split())
)

preprocessing = (
    normalize_text
    | remove_extra_spaces
)
```

Reusability helps keep pipelines modular and testable.

### 22.3 Dynamic Routing

For more complex routing, use:

- `RunnableBranch` for conditional Runnable selection.
- `RunnableLambda` when routing requires custom logic.
- LangGraph when the workflow needs stateful cycles, checkpoints, human approval, or complex control flow.

LCEL is excellent for compositional pipelines, but it is not a replacement for every workflow orchestration system.

---

# PART 19 — ERROR HANDLING AND PRODUCTION RESILIENCE

## 23. Error Handling Strategy

Production pipelines should distinguish between failure categories.

| Failure          | Example                   | Typical response                    |
| ---------------- | ------------------------- | ----------------------------------- |
| Input validation | Missing question          | Reject request                      |
| Authentication   | Invalid credentials       | Return authorization error          |
| Rate limit       | Provider throttling       | Backoff and retry where appropriate |
| Timeout          | Provider too slow         | Enforce deadline or fallback        |
| Network          | Temporary connection loss | Retry transient failure             |
| Parsing          | Invalid structured output | Controlled repair or retry          |
| Business rule    | Unsupported operation     | Return domain-specific error        |
| Internal bug     | Unexpected exception      | Log and alert                       |

### 23.1 Validate Before Model Execution

```python
from langchain_core.runnables import RunnableLambda

def validate_input(data: dict) -> dict:
    question = data.get("question")

    if not isinstance(question, str):
        raise ValueError("question must be a string")

    if not question.strip():
        raise ValueError("question cannot be empty")

    return data

validation = RunnableLambda(validate_input)
```

### 23.2 Compose Validation with a Chain

```python
chain = (
    validation
    | prompt
    | model
    | parser
)
```

### 23.3 Do Not Hide Errors

Avoid broad exception handling that converts every failure into a successful-looking response.

Bad:

```python
def unsafe_process(data):
    try:
        return run_model(data)
    except Exception:
        return "Everything is fine."
```

Better:

```python
def process(data):
    try:
        return run_model(data)

    except TimeoutError:
        raise

    except ValueError:
        raise

    except Exception:
        # Log the exception with a request identifier.
        raise
```

Handle errors at the appropriate application boundary and preserve enough context for debugging.

---

# PART 20 — PRODUCTION DESIGN PATTERNS

## 24. Pattern 1: Input Validation Pipeline

```text
Request
   |
   v
Input Validation
   |
   v
Normalization
   |
   v
Business Rules
   |
   v
LLM Processing
   |
   v
Output Validation
   |
   v
Response
```

Recommended components:

- `RunnableLambda` for validation and transformations.
- `RunnableSequence` for ordered execution.
- Pydantic for strict data validation.
- Output parsers for structured model results.

## 25. Pattern 2: Parallel Analysis

```text
              User Input
                  |
                  v
           RunnableParallel
           /       |       \
          v        v        v
       Summary  Sentiment  Keywords
          \        |        /
           \       |       /
            v      v      v
              Merge
                |
                v
             Response
```

Use this when independent tasks can execute concurrently.

## 26. Pattern 3: Resilient Model Execution

```text
           User Request
                 |
                 v
           Primary Model
                 |
          +------+------+
          |             |
        Success       Failure
          |             |
          v             v
       Response      Retry Policy
                         |
                  +------+------+
                  |             |
                Success       Exhausted
                  |             |
                  v             v
               Response    Fallback Model
                                |
                         +------+------+
                         |             |
                       Success       Failure
                         |             |
                         v             v
                      Response      Error
```

Design considerations:

- Retry only eligible errors.
- Use bounded attempts.
- Apply a total deadline.
- Monitor primary and fallback usage separately.
- Ensure output contracts remain compatible.
- Avoid duplicate side effects.

## 27. Pattern 4: Cost-Aware Routing

A system can select a model based on request complexity.

```text
              User Query
                  |
                  v
             Classifier
                  |
          +-------+-------+
          |               |
       Simple          Complex
          |               |
          v               v
      Small Model      Strong Model
          |               |
          +-------+-------+
                  |
                  v
               Output
```

Possible routing signals:

- Query complexity.
- Required context length.
- Latency requirements.
- Tool requirements.
- Accuracy requirements.
- Cost constraints.

Do not rely exclusively on an LLM classifier for high-impact routing decisions without validation and fallback behavior.

## 28. Pattern 5: Retrieval-Augmented Generation

A typical LCEL RAG pipeline:

```text
             User Question
                   |
                   v
             Input Mapping
                   |
                   v
                Retriever
                   |
                   v
            Document Formatting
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

Example:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using only the provided context.

    Context:
    {context}

    Question:
    {question}

    If the context does not contain the answer,
    clearly state that you do not know.
    """
)

def format_docs(documents):
    return "\n\n".join(
        document.page_content
        for document in documents
    )

# Assume retriever is an existing retriever Runnable.

rag_chain = (
    RunnablePassthrough.assign(
        context=lambda data: format_docs(
            retriever.invoke(data["question"])
        )
    )
    | prompt
    | model
    | StrOutputParser()
)

result = rag_chain.invoke({
    "question": "What is vector similarity search?"
})

print(result)
```

This example demonstrates composition. For a fully asynchronous application, use an asynchronous retrieval path where supported rather than calling a synchronous retriever inside an async request.

---

# PART 21 — RUNNABLE TESTING

## 29. Unit Testing Individual Runnables

Test transformations independently.

```python
from langchain_core.runnables import RunnableLambda

def normalize(text: str) -> str:
    return text.strip().lower()

runnable = RunnableLambda(normalize)

def test_normalize():
    assert runnable.invoke(" HELLO ") == "hello"
```

## 30. Testing a Pipeline

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSequence
)

pipeline = RunnableSequence(
    RunnableLambda(lambda x: x + 2),
    RunnableLambda(lambda x: x * 3)
)

def test_pipeline():
    assert pipeline.invoke(5) == 21
```

## 31. Test Different Execution Modes

Test the execution modes required by your application:

- `invoke()`
- `ainvoke()`
- `batch()`
- `abatch()`
- `stream()`
- `astream()`

A custom Runnable may behave differently across execution modes, so test the actual interfaces you intend to use.

## 32. Test Failure Behavior

Verify:

- Invalid input is rejected.
- Transient failures are retried.
- Permanent failures are not retried unnecessarily.
- Fallbacks execute only for configured exceptions.
- Timeouts are handled.
- Output schemas remain valid.
- Parallel branches return expected keys.
- Conversation history is isolated by session.

## 33. Mocking External Models

Avoid unnecessary provider API calls in unit tests.

Test deterministic transformations independently and use fake or mocked model components for orchestration tests.

A useful testing strategy:

| Test level  | What to test                     |
| ----------- | -------------------------------- |
| Unit        | Individual transformations       |
| Component   | Prompt/model/parser integration  |
| Pipeline    | Complete Runnable composition    |
| Integration | External providers and databases |
| Load        | Concurrency, throughput, latency |
| Resilience  | Retries, fallbacks, timeouts     |

---

# PART 22 — PERFORMANCE AND OPTIMIZATION

## 34. Runnable Performance Considerations

Important performance dimensions:

1. Latency.
2. Throughput.
3. Concurrency.
4. Token consumption.
5. Memory usage.
6. Provider limits.
7. Retry overhead.
8. Streaming time-to-first-token.

### 34.1 Sequential vs Parallel Execution

Suppose three independent operations take:

```text
Operation A = 2 seconds
Operation B = 3 seconds
Operation C = 4 seconds
```

Sequential execution takes approximately:

```text
2 + 3 + 4 = 9 seconds
```

Parallel execution may take approximately:

```text
max(2, 3, 4) = 4 seconds
```

This is an idealized comparison. Real execution also includes scheduling, network, provider, and coordination overhead.

### 34.2 Control Concurrency

```python
results = chain.batch(
    inputs,
    config={
        "max_concurrency": 5
    }
)
```

Choose concurrency based on:

- Provider rate limits.
- API quotas.
- Connection limits.
- Available memory.
- Request deadlines.
- Workload characteristics.

### 34.3 Avoid Unnecessary Model Calls

A pipeline should not call an LLM for deterministic operations.

Use ordinary Python for:

- String normalization.
- Field extraction when deterministic.
- Simple validation.
- Formatting.
- Arithmetic.
- Known business rules.

Use models when language understanding or generation is genuinely required.

### 34.4 Streaming Optimization

Measure:

- Time to first token.
- Token generation rate.
- Total generation time.
- Time spent in non-streaming stages.
- Network buffering.
- Client rendering latency.

A pipeline that calls `.stream()` is not necessarily end-to-end streaming. Every component between the model and consumer must preserve or correctly handle chunks.

---

# PART 23 — OBSERVABILITY AND DEBUGGING

## 35. Runnable Observability

Runnable configuration supports tracing and callback integration.

Important observability dimensions:

| Metric            | Purpose                          |
| ----------------- | -------------------------------- |
| Run duration      | Identify slow stages             |
| Token usage       | Track model consumption          |
| Model latency     | Measure provider performance     |
| Error rate        | Identify reliability issues      |
| Retry count       | Detect unstable dependencies     |
| Fallback count    | Measure primary service failures |
| Input/output size | Detect oversized requests        |
| Branch duration   | Identify parallel bottlenecks    |

### 35.1 Name Important Components

Use meaningful run names:

```python
chain = chain.with_config(
    run_name="document-question-answering",
    tags=["rag", "production"]
)
```

### 35.2 Inspect Events

```python
async for event in chain.astream_events(
    {"question": "Explain LCEL"},
    version="v2"
):
    print({
        "event": event["event"],
        "name": event["name"],
        "run_id": event["run_id"]
    })
```

### 35.3 Debugging Checklist

When a Runnable pipeline fails:

1. Check the input shape.
2. Inspect the failing Runnable's expected input.
3. Inspect the previous stage's output.
4. Verify dictionary keys.
5. Verify prompt variables.
6. Check model configuration.
7. Check parser expectations.
8. Inspect exception details.
9. Inspect execution events.
10. Verify provider availability and rate limits.

---

# PART 24 — COMMON MISTAKES

## 36. Mistakes to Avoid

### Mistake 1: Incorrect Input Shape

Incorrect:

```python
prompt = ChatPromptTemplate.from_template(
    "Explain {topic}"
)

chain = prompt | model

chain.invoke("Runnables")
```

The prompt expects a mapping containing `topic`.

Correct:

```python
chain.invoke({
    "topic": "Runnables"
})
```

### Mistake 2: Assuming Every Stage Receives the Original Input

In a sequence, each stage normally receives the previous stage's output.

If the original input must be preserved, use a mapping or `RunnablePassthrough`.

### Mistake 3: Confusing Parallel and Sequential Execution

`RunnableParallel` sends the same input to multiple branches.

`RunnableSequence` sends one stage's output into the next stage.

### Mistake 4: Treating RunnableLambda as a Streaming Transformer

`RunnableLambda` does not implement streaming transformation by default.

Use `RunnableGenerator` or a custom Runnable with `transform()` when incremental transformation is required.

### Mistake 5: Unbounded Concurrency

Launching too many concurrent provider calls can cause rate limits, timeouts, and excessive cost.

Set appropriate concurrency limits.

### Mistake 6: Retrying Every Exception

Permanent failures should not be retried indefinitely.

Use exception filtering and bounded attempts.

### Mistake 7: Using Fallbacks Without Compatible Outputs

A fallback should preserve the output contract expected by downstream stages.

### Mistake 8: Losing RunnableConfig

Custom wrappers should forward configuration when invoking nested Runnables.

### Mistake 9: Assuming Async Means Faster

Async improves concurrency for I/O-bound work. It does not automatically speed up CPU-bound Python functions.

### Mistake 10: Assuming Streaming Is End-to-End

A blocking stage can prevent downstream consumers from receiving chunks until that stage finishes.

### Mistake 11: Putting Secrets in Metadata

Do not place credentials, access tokens, or sensitive user data in tracing metadata.

### Mistake 12: Using LCEL for Every Workflow

Stateful, cyclic, checkpointed, or human-in-the-loop workflows may need LangGraph rather than a simple Runnable sequence.

---

# PART 25 — LCEL VS LANGGRAPH

## 37. When to Use LCEL and When to Use LangGraph

LCEL and LangGraph solve related but different orchestration problems.

| Dimension                | LCEL / Runnables                    | LangGraph                    |
| ------------------------ | ----------------------------------- | ---------------------------- |
| Core abstraction         | Composable Runnables                | Stateful graph               |
| Main structure           | Sequences and parallel branches     | Nodes and edges              |
| Control flow             | Composition and conditional routing | Conditional edges and cycles |
| State management         | Usually explicit input/output flow  | Shared graph state           |
| Cycles                   | Not its primary design              | First-class support          |
| Checkpointing            | Not the primary responsibility      | Supported                    |
| Human approval workflows | Can be composed, but limited        | Strong fit                   |
| Simple LLM pipelines     | Excellent fit                       | Also possible                |
| Complex agents           | Limited for complex control flow    | Strong fit                   |

### Choose LCEL when:

- Building prompt → model → parser pipelines.
- Building straightforward RAG chains.
- Running parallel independent tasks.
- Creating reusable transformations.
- Implementing simple conditional routing.

### Choose LangGraph when:

- Workflows need cycles.
- Agents need iterative tool use.
- State must persist across steps.
- Human approval is required.
- Execution needs checkpoints.
- Recovery and resumability are important.

---

# PART 26 — COMPLETE PRACTICAL PROJECT

## 38. Build a Multi-Stage Text Intelligence Pipeline

### Objective

Build a pipeline that:

1. Accepts user text.
2. Validates input.
3. Calculates text statistics.
4. Performs parallel analysis.
5. Generates a summary.
6. Produces a structured result.

### Architecture

```text
                 User Input
                     |
                     v
               Input Validation
                     |
                     v
               Text Normalization
                     |
                     v
              RunnableParallel
              /       |       \
             /        |        \
            v         v         v
        Word Count  Sentiment  Keywords
            \         |         /
             \        |        /
              v       v       v
                  Merge
                    |
                    v
               Summary Model
                    |
                    v
              Output Formatting
                    |
                    v
                Final Result
```

### Implementation

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model


# 1. Initialize model

model = init_chat_model("openai:gpt-4.1-mini")


# 2. Validate input

def validate_input(data: dict) -> dict:
    text = data.get("text")

    if not isinstance(text, str):
        raise ValueError("text must be a string")

    if not text.strip():
        raise ValueError("text cannot be empty")

    return data


validation = RunnableLambda(validate_input)


# 3. Normalize input

def normalize_input(data: dict) -> dict:
    return {
        **data,
        "text": " ".join(data["text"].split())
    }


normalization = RunnableLambda(normalize_input)


# 4. Parallel analysis

def count_words(data: dict) -> int:
    return len(data["text"].split())


def count_characters(data: dict) -> int:
    return len(data["text"])


def classify_length(data: dict) -> str:
    count = len(data["text"].split())

    if count < 20:
        return "short"

    if count < 100:
        return "medium"

    return "long"


analysis = RunnableParallel(
    original=RunnablePassthrough(),
    word_count=RunnableLambda(count_words),
    character_count=RunnableLambda(count_characters),
    length_category=RunnableLambda(classify_length)
)


# 5. Summary prompt

summary_prompt = ChatPromptTemplate.from_template(
    """
    Summarize the following text.

    Text:
    {text}

    Provide a concise and accurate summary.
    """
)


summary_chain = (
    summary_prompt
    | model
    | StrOutputParser()
)


# 6. Combine analysis and summary

def prepare_summary_input(data: dict) -> dict:
    return {
        "text": data["original"]["text"],
        "word_count": data["word_count"],
        "character_count": data["character_count"],
        "length_category": data["length_category"]
    }


summary_input = RunnableLambda(
    prepare_summary_input
)


# 7. Final pipeline

pipeline = (
    validation
    | normalization
    | analysis
    | RunnablePassthrough.assign(
        summary=(
            summary_input
            | summary_chain
        )
    )
)


# 8. Execute

result = pipeline.invoke({
    "text": """
    LangChain provides reusable abstractions for building
    applications powered by language models.
    """
})


print(result)
```

### Expected Result Structure

```python
{
    "original": {
        "text": "LangChain provides reusable abstractions..."
    },
    "word_count": 10,
    "character_count": 75,
    "length_category": "short",
    "summary": "LangChain provides reusable components..."
}
```

The exact generated summary will vary.

### Project Improvements

To make this production-ready:

- Add Pydantic validation.
- Add sentiment and keyword model branches.
- Add model fallback.
- Add bounded concurrency.
- Add request timeouts.
- Add structured output validation.
- Add tracing.
- Add token usage and cost monitoring.
- Add integration tests.
- Add persistent storage if results must be retained.

---

# PART 27 — INTERVIEW QUESTIONS AND ANSWERS

## 39. Basic Questions

### Q1. What is a Runnable in LangChain?

A Runnable is a standardized unit of computation that accepts an input and returns an output. It provides common interfaces for invocation, batching, streaming, asynchronous execution, configuration, and composition.

### Q2. What is LCEL?

LangChain Expression Language is a declarative composition syntax for connecting Runnables, primarily using the pipe operator (`|`).

### Q3. What does the pipe operator do?

It connects compatible Runnables so the output of one becomes the input of the next.

### Q4. What is RunnableSequence?

It executes multiple Runnables in a defined sequence, passing each stage's output to the next stage.

### Q5. What is RunnableParallel?

It executes multiple Runnable branches concurrently with the same input and returns a dictionary of their results.

### Q6. What is RunnableLambda?

It wraps a Python callable as a Runnable so it can participate in LCEL pipelines.

### Q7. What is RunnablePassthrough?

It passes input through unchanged. Its `assign()` method can preserve an input mapping while adding computed fields.

### Q8. What is RunnableBranch?

It evaluates conditions in order and executes the first matching branch. Its final branch is the default.

## 40. Intermediate Questions

### Q9. Difference between invoke() and ainvoke()?

`invoke()` executes synchronously, while `ainvoke()` provides an asynchronous execution interface.

### Q10. Difference between batch() and abatch()?

`batch()` processes multiple inputs using the synchronous interface. `abatch()` provides asynchronous batch execution.

### Q11. Does batch() always call a provider's batch API?

No. Its default implementation may execute individual invocations concurrently. Provider-specific integrations may optimize batching.

### Q12. How does RunnableParallel improve performance?

Independent tasks can execute concurrently instead of waiting for one another sequentially. Actual performance depends on scheduling, network latency, and provider limits.

### Q13. What is RunnableConfig?

It is the execution configuration used to pass settings such as tags, metadata, callbacks, concurrency limits, and run names.

### Q14. What is the difference between assign() and pick()?

`assign()` adds computed fields to a dictionary. `pick()` selects specified fields from a dictionary output.

### Q15. What is with_retry()?

It wraps a Runnable with a retry policy that can repeat execution after configured exceptions.

### Q16. What is with_fallbacks()?

It provides alternative Runnables that can execute when the primary Runnable raises a handled exception.

## 41. Advanced Questions

### Q17. How does LCEL support streaming?

Composed Runnables can propagate chunks through their streaming transformation interfaces. Streaming behavior depends on the components in the pipeline.

### Q18. Why can RunnableLambda block streaming?

RunnableLambda does not implement streaming transformation by default. A sequence containing such a component may wait for it to complete before downstream streaming begins.

### Q19. How can custom streaming transformations be implemented?

Use `RunnableGenerator` or a custom Runnable that implements the appropriate transformation interface.

### Q20. What is astream_events()?

It provides an asynchronous stream of execution lifecycle events and component data, useful for tracing and debugging.

### Q21. What is configuration propagation?

It is the passing of execution configuration through composed Runnables to nested components. Custom wrappers should preserve this behavior.

### Q22. How do you prevent excessive parallel model calls?

Use concurrency limits, provider-aware throttling, bounded queues, and application-level rate limiting.

### Q23. When should you use LangGraph instead of LCEL?

Use LangGraph when the workflow needs stateful cycles, checkpointing, resumability, or complex agent control flow.

### Q24. What is the difference between a Runnable and a chain?

A Runnable is the standardized abstraction. A chain is commonly a composition of Runnables into a larger workflow.

### Q25. How do you debug a complex LCEL pipeline?

Inspect input/output schemas, use meaningful run names and tags, inspect execution events, test components independently, and trace the failing stage.

## 42. Expert-Level Questions

### Q26. How would you design a fault-tolerant LCEL pipeline?

Use input validation, bounded retries for transient errors, compatible fallbacks, deadlines, concurrency controls, observability, and explicit error handling.

### Q27. How do you avoid duplicate side effects during retries?

Use idempotency keys, transactional boundaries, deduplication, and retry only operations that are safe to repeat.

### Q28. How would you optimize a RAG pipeline?

Measure retrieval and generation latency independently, parallelize independent preprocessing tasks, reduce unnecessary model calls, control concurrency, and stream the final response where supported.

### Q29. How do you identify a streaming bottleneck?

Inspect component-level event timings and test streaming behavior at each pipeline stage. Look for transformations that wait for complete input.

### Q30. How would you make an LCEL pipeline multi-tenant?

Use authenticated tenant identity, tenant-scoped retrieval, isolated session history, explicit metadata boundaries, and authorization checks before accessing tenant resources.

---

# PART 28 — PRACTICE EXERCISES

## 43. Beginner Exercises

- [ ] Create a RunnableLambda that converts text to uppercase.
- [ ] Create a RunnableSequence with three transformations.
- [ ] Execute a Runnable using `invoke()`.
- [ ] Execute a Runnable using `batch()`.
- [ ] Build a prompt → model → parser pipeline.
- [ ] Use `RunnablePassthrough` to preserve input.

## 44. Intermediate Exercises

- [ ] Build a parallel text-analysis pipeline.
- [ ] Use `RunnableBranch` for conditional routing.
- [ ] Use `assign()` to add computed fields.
- [ ] Use `pick()` to select output fields.
- [ ] Build an asynchronous pipeline.
- [ ] Stream model output.
- [ ] Inspect events using `astream_events()`.
- [ ] Add a retry policy.
- [ ] Add a fallback Runnable.

## 45. Advanced Exercises

- [ ] Build a multi-stage RAG pipeline using LCEL.
- [ ] Implement a custom streaming transformation.
- [ ] Build a cost-aware model routing pipeline.
- [ ] Add structured output validation.
- [ ] Add bounded concurrency to parallel model execution.
- [ ] Implement persistent conversation history.
- [ ] Build a fault-tolerant pipeline with retries and fallbacks.
- [ ] Write unit and integration tests for the entire workflow.

## 46. Expert Challenges

### Challenge 1: Multi-Model Routing

Build a system that selects between multiple models based on query complexity, latency requirements, and cost constraints.

### Challenge 2: Parallel RAG

Build a RAG system that retrieves from multiple independent sources concurrently, merges the results, and generates a grounded answer.

### Challenge 3: Production Observability

Build a pipeline that records:

- Request ID.
- Tenant ID.
- Run duration.
- Model latency.
- Token usage.
- Retry count.
- Fallback usage.
- Final status.

### Challenge 4: Streaming API

Build a FastAPI endpoint that streams LCEL output to a frontend using an appropriate streaming response format.

### Challenge 5: Reliability Engineering

Simulate provider timeouts, rate limits, and transient network failures. Implement retry policies, fallback behavior, and request deadlines.

---

# PART 29 — REVISION CHECKLIST

## 47. Runnable Fundamentals

- [ ] Runnable abstraction
- [ ] Input/output contracts
- [ ] Runnable execution interface
- [ ] `invoke()`
- [ ] `ainvoke()`
- [ ] `batch()`
- [ ] `abatch()`
- [ ] `stream()`
- [ ] `astream()`
- [ ] `astream_events()`
- [ ] `transform()` and `atransform()`

## 48. LCEL Composition

- [ ] LCEL fundamentals
- [ ] Pipe operator
- [ ] RunnableSequence
- [ ] RunnableParallel
- [ ] RunnableLambda
- [ ] RunnableGenerator
- [ ] RunnablePassthrough
- [ ] `assign()`
- [ ] `pick()`
- [ ] RunnableBranch
- [ ] Input mapping
- [ ] Nested pipelines

## 49. Advanced Execution

- [ ] RunnableConfig
- [ ] Configuration propagation
- [ ] Tags and metadata
- [ ] `max_concurrency`
- [ ] `with_config()`
- [ ] `with_retry()`
- [ ] `with_fallbacks()`
- [ ] `bind()`
- [ ] `with_types()`
- [ ] Schema inspection
- [ ] `get_graph()`

## 50. Production Engineering

- [ ] Streaming architecture
- [ ] Async execution
- [ ] Batch processing
- [ ] Concurrency management
- [ ] Retry strategy
- [ ] Fallback strategy
- [ ] Error classification
- [ ] Message history
- [ ] Testing
- [ ] Observability
- [ ] Performance optimization
- [ ] Security and multi-tenancy

---

# PART 30 — QUICK REFERENCE

## 51. Important Imports

```python
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableGenerator,
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch,
    RunnableConfig
)

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)
```

## 52. Important Methods

| Method               | Purpose                                  |
| -------------------- | ---------------------------------------- |
| `invoke()`         | Single synchronous execution             |
| `ainvoke()`        | Single asynchronous execution            |
| `batch()`          | Synchronous batch                        |
| `abatch()`         | Asynchronous batch                       |
| `stream()`         | Synchronous streaming                    |
| `astream()`        | Asynchronous streaming                   |
| `astream_events()` | Asynchronous execution events            |
| `with_config()`    | Bind execution configuration             |
| `with_retry()`     | Add retry behavior                       |
| `with_fallbacks()` | Add fallback Runnables                   |
| `bind()`           | Bind keyword arguments                   |
| `with_types()`     | Attach input/output types                |
| `assign()`         | Add dictionary fields                    |
| `pick()`           | Select dictionary fields                 |
| `get_graph()`      | Inspect pipeline graph                   |
| `as_tool()`        | Convert a Runnable into a tool interface |

## 53. Runnable Selection Guide

| Requirement              | Runnable                       |
| ------------------------ | ------------------------------ |
| Sequential execution     | `RunnableSequence`           |
| Parallel execution       | `RunnableParallel`           |
| Python function          | `RunnableLambda`             |
| Streaming transformation | `RunnableGenerator`          |
| Preserve input           | `RunnablePassthrough`        |
| Add fields               | `assign()`                   |
| Select fields            | `pick()`                     |
| Conditional routing      | `RunnableBranch`             |
| Retry failed operation   | `with_retry()`               |
| Alternative execution    | `with_fallbacks()`           |
| Bind configuration       | `with_config()`              |
| Bind model parameters    | `bind()`                     |
| Add type information     | `with_types()`               |
| Inspect pipeline         | `get_graph()`                |
| Chat history             | `RunnableWithMessageHistory` |

---

# 54. Final Mental Model

Remember these relationships:

```text
RUNNABLE
   |
   +---- Execution
   |       |
   |       +---- invoke
   |       +---- ainvoke
   |       +---- batch
   |       +---- abatch
   |       +---- stream
   |       +---- astream
   |       +---- astream_events
   |
   +---- Composition
   |       |
   |       +---- RunnableSequence
   |       +---- RunnableParallel
   |       +---- RunnableBranch
   |
   +---- Transformation
   |       |
   |       +---- RunnableLambda
   |       +---- RunnableGenerator
   |       +---- RunnablePassthrough
   |       +---- assign
   |       +---- pick
   |
   +---- Reliability
   |       |
   |       +---- with_retry
   |       +---- with_fallbacks
   |
   +---- Configuration
   |       |
   |       +---- RunnableConfig
   |       +---- with_config
   |       +---- bind
   |       +---- with_types
   |
   +---- Inspection
           |
           +---- input_schema
           +---- output_schema
           +---- config_schema
           +---- get_graph
```

The central concept:

**Runnable is the execution abstraction. LCEL is the composition language.**

Runnables allow individual components to share a common execution interface, while LCEL connects those components into reusable, configurable, testable workflows.

---

# 55. Official Documentation and References

Use the current LangChain documentation and API reference when checking exact signatures and integration-specific behavior.

1. [LangChain Python Documentation](https://docs.langchain.com/oss/python/langchain/overview)
2. [LangChain Core API Reference — Runnables](https://reference.langchain.com/python/langchain-core/runnables)
3. [Runnable Base Reference](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)
4. [RunnableSequence Reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence)
5. [RunnableParallel Reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)
6. [RunnableLambda Reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda)
7. [Runnable History Reference](https://reference.langchain.com/python/langchain-core/runnables/history)
8. [LangChain Expression Language](https://docs.langchain.com/oss/python/langchain/runnables)

**Version note:** This chapter uses the modern `langchain-core` Runnable APIs. Check the installed package versions and the current reference before relying on provider-specific parameters or integration behavior. Avoid treating legacy chain classes as the default architecture for new projects.

---
