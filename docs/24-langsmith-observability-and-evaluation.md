
# 24. LangSmith Observability and Evaluation

## 1. Introduction to LangSmith

**LangSmith** is a development platform for debugging, tracing, evaluating, monitoring, and improving applications powered by LLMs and agents.

Traditional backend observability focuses on requests, logs, metrics, and distributed traces. LLM applications require additional visibility into model behavior:

- Which prompt was sent to the model?
- Which model and parameters were used?
- How many tokens were consumed?
- Which tools were called?
- Why did an agent choose a particular tool?
- Which retrieved documents influenced the response?
- Was the final answer correct, grounded, safe, and useful?
- Did a prompt or model change reduce quality?
- Is production quality degrading over time?

LangSmith helps answer these questions by capturing execution traces and connecting them to datasets, evaluators, experiments, and production monitoring.

### 1.1 What LangSmith provides

| Capability        | Purpose                                                    |
| ----------------- | ---------------------------------------------------------- |
| Tracing           | Inspect execution of chains, models, tools, and agents     |
| Debugging         | Find failures and understand execution paths               |
| Datasets          | Maintain representative evaluation examples                |
| Experiments       | Compare different application versions                     |
| Evaluators        | Measure correctness, relevance, safety, and other criteria |
| Annotation queues | Collect human judgments                                    |
| Online evaluation | Evaluate production traces                                 |
| Monitoring        | Track quality and behavior over time                       |
| Feedback          | Collect user and reviewer feedback                         |
| Insights          | Understand patterns in application usage                   |

### 1.2 LangSmith in the LangChain ecosystem

```text
                  LANGCHAIN APPLICATION
                           |
          +----------------+----------------+
          |                |                |
       Models            Tools             RAG
          |                |                |
          +----------------+----------------+
                           |
                    Execution Runtime
                           |
                    LangSmith Tracing
                           |
             +-------------+-------------+
             |             |             |
           Traces        Datasets      Feedback
             |             |             |
             +-------------+-------------+
                           |
                       Evaluation
                           |
                    Experiments
                           |
                    Production
                       Monitoring
                           |
                  Continuous Improvement
```

LangChain provides abstractions for building LLM applications. LangGraph provides orchestration for stateful workflows and agents. LangSmith provides observability and evaluation capabilities across these applications.

LangSmith can also trace applications built with other frameworks through supported instrumentation approaches.

---

## 2. Installation and Configuration

### 2.1 Install packages

```bash
pip install -U langchain langchain-core langchain-openai langsmith
```

For applications using LangGraph:

```bash
pip install -U langgraph
```

For environment-variable management:

```bash
pip install python-dotenv
```

Use a dependency lockfile and pin compatible versions in production.

### 2.2 Environment configuration

Create a `.env` file:

```env
OPENAI_API_KEY=your-provider-api-key

LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=langchain-development
```

Optional endpoint configuration:

```env
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Load the variables:

```python
from dotenv import load_dotenv

load_dotenv()
```

Never commit `.env` files or expose API keys in source code.

### 2.3 Enable tracing

LangChain integrations can automatically generate traces when LangSmith tracing is enabled.

```python
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

response = model.invoke(
    "Explain Retrieval-Augmented Generation."
)

print(response.content)
```

With the appropriate environment configuration, the model execution is sent to LangSmith.

### 2.4 Important environment variables

| Variable                   | Purpose                                       |
| -------------------------- | --------------------------------------------- |
| `LANGSMITH_API_KEY`      | Authenticates requests to LangSmith           |
| `LANGSMITH_TRACING`      | Enables or disables tracing                   |
| `LANGSMITH_PROJECT`      | Selects the tracing project                   |
| `LANGSMITH_ENDPOINT`     | Configures the LangSmith API endpoint         |
| `OPENAI_API_KEY`         | Authenticates with OpenAI                     |
| `LANGSMITH_WORKSPACE_ID` | Optional workspace selection where applicable |

A project groups related traces. Use different projects or environments for development, staging, evaluation, and production where appropriate.

---

## 3. Understanding Tracing

### 3.1 What is a trace?

A **trace** represents an execution of an application or a logical operation.

For example, a RAG application may execute:

1. Receive a user question.
2. Generate an embedding.
3. Search a vector database.
4. Retrieve relevant documents.
5. Construct a prompt.
6. Call a chat model.
7. Return an answer.

A trace records the execution structure and relevant inputs, outputs, metadata, timing, and errors.

```text
Trace: rag_application
|
+-- Run: receive_question
|
+-- Run: embedding_model
|
+-- Run: vector_search
|
+-- Run: document_retrieval
|
+-- Run: prompt_construction
|
+-- Run: chat_model
|
+-- Run: final_response
```

### 3.2 Trace versus run

These terms describe different levels of execution.

| Concept       | Meaning                                |
| ------------- | -------------------------------------- |
| Trace         | A complete execution tree              |
| Run           | An individual operation within a trace |
| Root run      | The top-level application execution    |
| Child run     | A nested operation                     |
| Parent run ID | Identifies the parent operation        |
| Run ID        | Identifies an individual execution     |

A single trace may contain many runs.

### 3.3 Run types

Common run types include:

| Run type      | Example                     |
| ------------- | --------------------------- |
| `chain`     | Runnable or chain execution |
| `llm`       | Model invocation            |
| `tool`      | Tool execution              |
| `retriever` | Document retrieval          |
| `embedding` | Embedding generation        |
| `prompt`    | Prompt-related operation    |

The exact run structure depends on the integration and instrumentation.

### 3.4 What a trace can contain

A trace may capture:

- Input values
- Output values
- Execution timestamps
- Duration and latency
- Errors and stack traces
- Model identifiers
- Token usage
- Prompt messages
- Tool arguments and results
- Retrieved documents
- Tags
- Metadata
- Parent-child execution relationships

Not every integration exposes every field. Token usage and other provider-specific information depend on the model integration and provider response.

### 3.5 Inspecting traces

In the LangSmith interface:

1. Open the relevant workspace.
2. Select the tracing project.
3. Open a trace.
4. Inspect the execution tree.
5. Select individual runs.
6. Examine inputs, outputs, metadata, latency, and errors.

Use the execution tree to identify the specific operation responsible for a failure or performance regression.

---

## 4. Projects, Threads, and Traces

These concepts are related but should not be confused.

| Concept    | Purpose                                         |
| ---------- | ----------------------------------------------- |
| Project    | Organizes related traces                        |
| Trace      | Represents one logical execution                |
| Run        | Represents an operation in a trace              |
| Thread     | Groups related interactions into a conversation |
| Dataset    | Stores evaluation examples                      |
| Experiment | Stores evaluation runs and results              |

### 4.1 Project naming strategy

A practical project structure:

```text
my-ai-platform-dev
my-ai-platform-staging
my-ai-platform-production

my-ai-platform-rag-evaluation
my-ai-platform-agent-evaluation
my-ai-platform-prompt-experiments
```

Use consistent names and metadata so that traces can be filtered and compared reliably.

### 4.2 Thread-level observability

For conversational applications, a thread represents a continuing conversation.

A conversation may contain multiple user requests and model responses. Use a stable, non-sensitive conversation identifier when associating traces with a thread.

Do not use raw personal identifiers, email addresses, or other sensitive values as thread identifiers.

---

## 5. Automatic Instrumentation

LangChain integrations support automatic tracing through the LangSmith tracing configuration.

### 5.1 Trace a model invocation

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

response = model.invoke(
    "What is a vector database?"
)

print(response.content)
```

The model invocation can appear as a run in LangSmith.

### 5.2 Trace an LCEL pipeline

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "Semantic search"
})

print(result)
```

The chain's execution can expose nested operations such as prompt formatting and model invocation.

### 5.3 Trace a RAG pipeline

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("""
Answer the question using the provided context.

Context:
{context}

Question:
{question}

If the context does not contain the answer,
say that you do not know.
""")

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

rag_chain = prompt | model | StrOutputParser()

result = rag_chain.invoke({
    "context": "LangChain is a framework for building LLM applications.",
    "question": "What is LangChain?"
})

print(result)
```

In a complete RAG system, retrieval operations should also be instrumented so that you can inspect the retrieved documents and diagnose retrieval failures.

---

## 6. Manual Instrumentation with `@traceable`

Automatic instrumentation is useful for supported LangChain components. Manual instrumentation is useful for custom Python functions and business logic.

LangSmith provides the `traceable` decorator.

### 6.1 Basic usage

```python
from langsmith import traceable

@traceable
def calculate_total(price: float, quantity: int) -> float:
    return price * quantity


result = calculate_total(100, 3)

print(result)
```

The function execution can appear as a run in a LangSmith trace.

### 6.2 Trace custom business logic

```python
from langsmith import traceable

@traceable(name="validate_user_request")
def validate_request(question: str) -> dict:
    if not question.strip():
        return {
            "valid": False,
            "reason": "Empty question"
        }

    return {
        "valid": True,
        "question": question.strip()
    }


@traceable(name="process_user_request")
def process_request(question: str) -> dict:
    validation = validate_request(question)

    if not validation["valid"]:
        return validation

    return {
        "valid": True,
        "result": "Request accepted"
    }


result = process_request("Explain LangSmith")
```

Nested traced functions can provide visibility into custom application logic.

### 6.3 Configure run metadata

```python
from langsmith import traceable

@traceable(
    name="customer_support",
    tags=["support", "production"],
    metadata={
        "application": "customer-support",
        "version": "1.0"
    }
)
def support_handler(question: str) -> str:
    return f"Received: {question}"
```

Metadata can be used to identify the application, release, environment, and execution category.

Do not place credentials or sensitive customer information in metadata.

### 6.4 Trace asynchronous functions

```python
from langsmith import traceable

@traceable(name="async_operation")
async def async_operation(question: str) -> str:
    return f"Processed: {question}"
```

Use the appropriate asynchronous invocation pattern in your application.

---

## 7. Runnable Configuration and Trace Propagation

LangChain Runnables support configuration propagation.

This allows tracing metadata, tags, callbacks, and other execution settings to flow through composed operations.

### 7.1 Configure tags and metadata

```python
result = chain.invoke(
    {"topic": "LangSmith"},
    config={
        "tags": ["documentation", "evaluation"],
        "metadata": {
            "environment": "development",
            "release": "v1"
        }
    }
)
```

### 7.2 Configuration options

| Configuration       | Purpose                                             |
| ------------------- | --------------------------------------------------- |
| `tags`            | Labels for filtering and organization               |
| `metadata`        | Additional execution context                        |
| `callbacks`       | Custom callback handlers                            |
| `run_name`        | Custom execution name                               |
| `run_id`          | Optional caller-provided run identifier             |
| `max_concurrency` | Controls concurrency for supported batch operations |
| `recursion_limit` | Limits recursive Runnable execution where supported |

Use configuration deliberately. Do not attach large objects or secrets to metadata.

### 7.3 Parent-child trace relationships

When a Runnable invokes another Runnable and configuration is propagated correctly, the child execution can appear under its parent.

For custom asynchronous tasks, background workers, or separate services, trace context may require explicit propagation or additional instrumentation.

Do not assume that independently executed processes automatically become children of the original trace.

---

## 8. Conditional Tracing and Privacy

Tracing can expose prompts, model outputs, retrieved documents, and tool inputs.

This is useful for debugging but creates data governance responsibilities.

### 8.1 Disable tracing

For a process where tracing should be disabled:

```env
LANGSMITH_TRACING=false
```

### 8.2 Conditional tracing

The LangSmith SDK provides tracing context controls for requests that require different tracing behavior.

Example:

```python
from langsmith import tracing_context

def process_sensitive_request(question: str):
    with tracing_context(enabled=False):
        return run_sensitive_operation(question)
```

Use this pattern when a particular operation must not be traced.

### 8.3 Privacy controls

Consider the following before enabling production tracing:

- Remove API keys, passwords, and access tokens.
- Avoid storing payment information.
- Redact personal information where required.
- Avoid logging confidential documents without authorization.
- Define trace retention policies.
- Apply sampling when full-volume tracing is unnecessary.
- Restrict workspace and project access.
- Review third-party data processing requirements.

### 8.4 Data minimization

Prefer tracing only the information required to diagnose and evaluate an application.

For example:

```python
def safe_metadata(user_id: str, environment: str) -> dict:
    return {
        "user_reference": hash_user_id(user_id),
        "environment": environment
    }
```

Use a suitable pseudonymization strategy if identifiers are needed for correlation. Hashing alone is not a guarantee of anonymity, particularly for predictable identifiers.

---

## 9. LangSmith Datasets

A dataset is a collection of examples used to test and evaluate an LLM application.

Datasets provide a repeatable basis for quality measurement.

### 9.1 Dataset structure

A typical evaluation example contains:

```python
{
    "inputs": {
        "question": "What is RAG?"
    },
    "outputs": {
        "answer": "RAG combines retrieval with generation."
    }
}
```

The exact input and output schemas depend on your application.

| Field      | Meaning                         |
| ---------- | ------------------------------- |
| Inputs     | Input passed to the application |
| Outputs    | Reference or expected output    |
| Metadata   | Additional labels and context   |
| Example ID | Unique example identifier       |

### 9.2 Types of datasets

| Dataset type            | Purpose                               |
| ----------------------- | ------------------------------------- |
| Question-answer dataset | Evaluate response correctness         |
| Retrieval dataset       | Evaluate document retrieval           |
| Classification dataset  | Evaluate predicted labels             |
| Safety dataset          | Evaluate unsafe or disallowed outputs |
| Tool-use dataset        | Evaluate tool selection and execution |
| Conversation dataset    | Evaluate multi-turn behavior          |
| Adversarial dataset     | Test edge cases and malicious inputs  |

### 9.3 Create a dataset programmatically

```python
from langsmith import Client

client = Client()

dataset = client.create_dataset(
    dataset_name="rag-quality-dataset",
    description="Evaluation dataset for a RAG application"
)

print(dataset.id)
```

### 9.4 Add examples

```python
client.create_example(
    inputs={
        "question": "What is RAG?"
    },
    outputs={
        "answer": "RAG combines information retrieval with language generation."
    },
    dataset_id=dataset.id
)

client.create_example(
    inputs={
        "question": "What is an embedding?"
    },
    outputs={
        "answer": "An embedding is a numerical representation of data."
    },
    dataset_id=dataset.id
)
```

### 9.5 Add multiple examples

```python
examples = [
    {
        "inputs": {
            "question": "What is RAG?"
        },
        "outputs": {
            "answer": "RAG combines retrieval and generation."
        }
    },
    {
        "inputs": {
            "question": "What is a vector database?"
        },
        "outputs": {
            "answer": "A vector database stores and searches vector representations."
        }
    }
]

for example in examples:
    client.create_example(
        inputs=example["inputs"],
        outputs=example["outputs"],
        dataset_id=dataset.id
    )
```

### 9.6 Dataset quality

A useful dataset should include:

- Typical user questions.
- Difficult questions.
- Ambiguous questions.
- Out-of-domain questions.
- Missing-context questions.
- Long-context examples.
- Adversarial inputs.
- Expected abstention cases.
- Tool failure cases.
- Multi-turn conversations where relevant.

Avoid building a dataset containing only easy or repetitive examples.

### 9.7 Dataset versioning

LangSmith datasets are versioned as examples are added, updated, or removed.

Versioning helps answer:

- Which examples were used for a release?
- Did the evaluation dataset change?
- Did a score improve because of an application change or dataset change?
- Can a previous experiment be reproduced?

Use named dataset tags or explicit dataset versions for important evaluation baselines.

Example:

```python
from datetime import datetime
from langsmith import Client

client = Client()

client.update_dataset_tag(
    dataset_name="rag-quality-dataset",
    as_of=datetime(2026, 12, 1, 0, 0, 0),
    tag="baseline"
)
```

Use a real version timestamp from the dataset history rather than assuming a date.

---

## 10. Evaluation Fundamentals

Evaluation determines whether an LLM application performs acceptably against defined criteria.

A model producing fluent text does not mean that the answer is correct.

### 10.1 Why evaluate LLM applications?

LLM applications are probabilistic systems. Their outputs can change due to:

- Model changes.
- Prompt changes.
- Retrieval changes.
- Context changes.
- Tool changes.
- Sampling parameters.
- Provider behavior.
- User input variation.

Evaluation provides measurable evidence about these changes.

### 10.2 Evaluation dimensions

| Dimension         | What it measures                                 |
| ----------------- | ------------------------------------------------ |
| Correctness       | Whether the answer is factually correct          |
| Relevance         | Whether the answer addresses the question        |
| Faithfulness      | Whether claims are supported by provided context |
| Completeness      | Whether important information is included        |
| Conciseness       | Whether unnecessary content is avoided           |
| Helpfulness       | Whether the response solves the user's problem   |
| Safety            | Whether the output follows safety requirements   |
| Tool accuracy     | Whether the correct tool was selected and used   |
| Retrieval quality | Whether relevant documents were retrieved        |
| Latency           | How long execution takes                         |
| Cost              | How much the execution costs                     |

### 10.3 Offline versus online evaluation

| Property          | Offline evaluation                      | Online evaluation                          |
| ----------------- | --------------------------------------- | ------------------------------------------ |
| Timing            | Before deployment or during development | During production                          |
| Data              | Curated datasets                        | Live application traces                    |
| Reference answers | Often available                         | Often unavailable                          |
| Purpose           | Benchmarking and regression testing     | Monitoring and anomaly detection           |
| Control           | Controlled examples                     | Real-world traffic                         |
| Main question     | Is this version better?                 | Is the deployed system behaving correctly? |

Both approaches are necessary for mature LLM systems.

---

## 11. Evaluator Types

An evaluator assigns scores, labels, or feedback to application outputs.

### 11.1 Code evaluators

Code evaluators use deterministic logic.

Examples:

- JSON schema validation.
- Required field checking.
- Exact string matching.
- Classification accuracy.
- Tool-call presence.
- Response length limits.
- Citation format validation.

Example:

```python
def check_answer_exists(outputs: dict) -> dict:
    answer = outputs.get("answer", "")

    return {
        "key": "answer_exists",
        "score": bool(answer.strip()),
        "comment": "Answer is present."
    }
```

Advantages:

- Predictable.
- Fast.
- Low evaluation cost.
- Easy to test.

Limitations:

- Cannot reliably judge every semantic property.
- Exact matching is often inappropriate for natural language.
- Rules must be maintained as requirements change.

### 11.2 LLM-as-a-judge

LLM-as-a-judge uses another language model to evaluate an output.

Typical criteria:

- Correctness.
- Relevance.
- Faithfulness.
- Tone.
- Completeness.
- Helpfulness.

Example evaluation prompt:

```text
You are evaluating an AI-generated answer.

Question:
{question}

Reference answer:
{reference_answer}

Generated answer:
{generated_answer}

Evaluate the generated answer.

Criteria:
1. Factual correctness
2. Relevance
3. Completeness

Return:
- Score from 1 to 5
- Short explanation
- Specific factual errors
```

LLM judges are useful for semantic evaluation but can introduce:

- Judge bias.
- Position bias.
- Inconsistent scoring.
- Model-specific preferences.
- Additional inference cost.

Calibrate judges against human-reviewed examples.

### 11.3 Pairwise evaluators

Pairwise evaluation compares two outputs.

```text
Question:
Explain vector databases.

Answer A:
...

Answer B:
...

Which answer is better?

Consider:
- Correctness
- Completeness
- Clarity
- Relevance
```

Pairwise comparison is useful for comparing:

- Two prompts.
- Two models.
- Two retrieval configurations.
- Two agent implementations.

Randomize answer order when possible to reduce position bias.

### 11.4 Composite evaluators

Composite evaluators combine multiple measurements.

Example:

```python
overall_score = (
    0.40 * correctness +
    0.25 * faithfulness +
    0.20 * relevance +
    0.15 * completeness
)
```

Weights should reflect actual product requirements.

Do not hide a critical failure behind a high average score. For example, a safety failure may need to fail the evaluation regardless of the overall quality score.

### 11.5 Human evaluation

Human evaluation is important when:

- Criteria are subjective.
- The cost of incorrect output is high.
- Automated judges disagree.
- Domain expertise is required.
- You need reliable ground truth.

Use annotation queues and reviewer guidelines to collect consistent judgments.

---

## 12. Build a Custom Evaluator

### 12.1 Exact-match evaluator

```python
def exact_match(outputs: dict, reference_outputs: dict) -> dict:
    predicted = outputs.get("answer", "").strip().lower()

    expected = reference_outputs.get(
        "answer",
        ""
    ).strip().lower()

    return {
        "key": "exact_match",
        "score": predicted == expected,
        "comment": "Normalized exact comparison."
    }
```

Exact match works for constrained outputs but is usually too strict for open-ended answers.

### 12.2 Keyword coverage evaluator

```python
def keyword_coverage(
    outputs: dict,
    reference_outputs: dict
) -> dict:

    answer = outputs.get("answer", "").lower()

    required_keywords = reference_outputs.get(
        "required_keywords",
        []
    )

    if not required_keywords:
        return {
            "key": "keyword_coverage",
            "score": 1.0,
            "comment": "No required keywords configured."
        }

    matched = [
        keyword
        for keyword in required_keywords
        if keyword.lower() in answer
    ]

    score = len(matched) / len(required_keywords)

    return {
        "key": "keyword_coverage",
        "score": score,
        "comment": f"Matched {len(matched)} of {len(required_keywords)} keywords."
    }
```

Keyword coverage is a lightweight signal, not proof of semantic correctness.

### 12.3 JSON structure evaluator

```python
import json

def valid_json(outputs: dict) -> dict:
    response = outputs.get("answer", "")

    try:
        parsed = json.loads(response)

        valid = isinstance(parsed, dict)

        return {
            "key": "valid_json",
            "score": valid,
            "comment": "Valid JSON object."
        }

    except (json.JSONDecodeError, TypeError):
        return {
            "key": "valid_json",
            "score": False,
            "comment": "Output is not valid JSON."
        }
```

### 12.4 Evaluator design principles

A good evaluator should:

1. Measure one clearly defined property.
2. Have an explicit scoring rule.
3. Handle missing values.
4. Avoid accidental false positives.
5. Produce interpretable feedback.
6. Be tested against known examples.
7. Be version-controlled.

---

## 13. Running Offline Evaluations

LangSmith supports programmatic evaluation through its Python SDK.

### 13.1 Basic evaluation workflow

```text
Evaluation Dataset
       |
       v
Application Function
       |
       v
Generated Output
       |
       v
Evaluator Functions
       |
       v
Scores and Feedback
       |
       v
Experiment Results
```

### 13.2 Create an application function

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("""
Answer the question accurately.

Question:
{question}
""")

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

chain = prompt | model | StrOutputParser()


def target(inputs: dict) -> dict:
    answer = chain.invoke({
        "question": inputs["question"]
    })

    return {
        "answer": answer
    }
```

### 13.3 Define an evaluator

```python
def answer_match(
    outputs: dict,
    reference_outputs: dict
) -> dict:

    predicted = outputs.get("answer", "").lower()
    expected = reference_outputs.get("answer", "").lower()

    score = expected.strip() in predicted

    return {
        "key": "answer_match",
        "score": score,
        "comment": "Checks whether the reference phrase appears."
    }
```

This evaluator is intentionally simple. Real semantic correctness should use richer deterministic checks, a calibrated LLM judge, or human review.

### 13.4 Run the evaluation

```python
from langsmith import Client

client = Client()

results = client.evaluate(
    target,
    data="rag-quality-dataset",
    evaluators=[answer_match],
    experiment_prefix="rag-baseline",
    description="Baseline evaluation for the RAG application"
)
```

The evaluation produces an experiment containing runs and evaluator feedback.

### 13.5 Evaluate a specific dataset version

For reproducible experiments, evaluate a defined dataset version or tagged version rather than silently using whatever the latest dataset happens to be.

The SDK supports retrieving examples with `list_examples`, including version selection through `as_of`.

```python
examples = client.list_examples(
    dataset_name="rag-quality-dataset",
    as_of="latest"
)

results = client.evaluate(
    target,
    data=examples,
    evaluators=[answer_match],
    experiment_prefix="rag-versioned-evaluation"
)
```

Use an explicit timestamp or dataset tag for a fixed historical baseline.

### 13.6 Interpret experiment results

Review:

- Aggregate evaluator scores.
- Individual example results.
- Failed examples.
- Run errors.
- Latency.
- Token usage and cost where available.
- Differences between experiments.

A single aggregate score should never replace inspection of critical failures.

---

## 14. LLM-as-a-Judge Evaluation

LLM judges are useful when the expected answer may be expressed in multiple valid ways.

### 14.1 Example: semantic correctness

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

judge = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

judge_prompt = ChatPromptTemplate.from_template("""
You are a strict evaluator.

Question:
{question}

Reference answer:
{reference_answer}

Generated answer:
{generated_answer}

Score the generated answer from 0 to 1.

A score of:
1.0 means fully correct.
0.5 means partially correct.
0.0 means incorrect or unsupported.

Return only:
score: <number>
reason: <short explanation>
""")

judge_chain = judge_prompt | judge


def semantic_evaluator(
    outputs: dict,
    reference_outputs: dict,
    inputs: dict
) -> dict:

    result = judge_chain.invoke({
        "question": inputs["question"],
        "reference_answer": reference_outputs["answer"],
        "generated_answer": outputs["answer"]
    })

    return {
        "key": "semantic_correctness",
        "score": result.content,
        "comment": "LLM judge assessment."
    }
```

This example illustrates judge prompting, not a production-ready numeric evaluator. The response must be parsed and validated into a numeric score before using it as a metric.

### 14.2 Structured judge output

A more reliable implementation uses structured output.

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class JudgeResult(BaseModel):
    score: float = Field(
        ge=0,
        le=1,
        description="Correctness score between 0 and 1"
    )

    reason: str


structured_judge = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
).with_structured_output(JudgeResult)
```

Use the structured result in the evaluator:

```python
def semantic_evaluator(
    outputs: dict,
    reference_outputs: dict,
    inputs: dict
) -> dict:

    result = structured_judge.invoke(
        judge_prompt.invoke({
            "question": inputs["question"],
            "reference_answer": reference_outputs["answer"],
            "generated_answer": outputs["answer"]
        })
    )

    return {
        "key": "semantic_correctness",
        "score": result.score,
        "comment": result.reason
    }
```

For production evaluation:

- Validate the judge's output.
- Test it against human-labeled examples.
- Measure judge-human agreement.
- Keep judge prompts version-controlled.
- Monitor judge model changes.
- Account for judge inference cost.
- Avoid treating the judge as unquestionable ground truth.

---

## 15. RAG Evaluation

RAG systems require separate evaluation of retrieval and generation.

A generated answer can be wrong because the retriever returned irrelevant documents, or because the model failed to use relevant documents.

### 15.1 RAG evaluation dimensions

| Metric             | What it evaluates                          |
| ------------------ | ------------------------------------------ |
| Context precision  | Whether retrieved context is relevant      |
| Context recall     | Whether relevant information was retrieved |
| Faithfulness       | Whether the answer is supported by context |
| Answer relevance   | Whether the answer addresses the question  |
| Answer correctness | Whether the answer matches ground truth    |
| Retrieval latency  | Time spent retrieving documents            |
| Context size       | Amount of retrieved content                |

### 15.2 Retrieval evaluation

Example:

```python
def retrieval_recall(
    retrieved_ids: list[str],
    relevant_ids: list[str]
) -> float:

    if not relevant_ids:
        return 1.0

    retrieved = set(retrieved_ids)
    relevant = set(relevant_ids)

    return len(retrieved & relevant) / len(relevant)
```

This requires a dataset with known relevant document IDs.

### 15.3 Faithfulness evaluation

Faithfulness asks:

> Are the claims in the generated answer supported by the retrieved context?

Example evaluation prompt:

```text
Context:
{context}

Question:
{question}

Answer:
{answer}

Identify claims in the answer that are unsupported
by the supplied context.

Return:
- Faithfulness score
- Unsupported claims
- Explanation
```

### 15.4 RAG debugging matrix

| Observation                                 | Possible problem                                |
| ------------------------------------------- | ----------------------------------------------- |
| Low retrieval recall                        | Relevant documents are missing                  |
| Low context precision                       | Too many irrelevant documents                   |
| Good retrieval, poor faithfulness           | Generation ignores or misuses context           |
| Good faithfulness, poor correctness         | Source documents may be incorrect or incomplete |
| High latency                                | Retrieval or model bottleneck                   |
| Large context size                          | Inefficient retrieval or chunking               |
| Good offline scores, poor production scores | Evaluation data does not represent real traffic |

### 15.5 Evaluate retrieval and generation independently

Do not optimize only the final answer score.

A useful evaluation setup includes:

1. Retrieval relevance.
2. Context coverage.
3. Answer faithfulness.
4. Answer correctness.
5. End-to-end latency.
6. Cost per request.

This makes it easier to identify the actual source of quality degradation.

---

## 16. Agent Evaluation

Agents are more complex than simple prompt-model chains because they can make decisions and execute tools.

### 16.1 Agent evaluation dimensions

| Dimension          | Evaluation question                               |
| ------------------ | ------------------------------------------------- |
| Task completion    | Did the agent complete the requested task?        |
| Tool selection     | Did it choose the correct tool?                   |
| Tool arguments     | Were the arguments valid?                         |
| Tool execution     | Did the tool return an acceptable result?         |
| Trajectory quality | Was the sequence of actions appropriate?          |
| Efficiency         | Did the agent avoid unnecessary steps?            |
| Safety             | Did it respect tool permissions and restrictions? |
| Final answer       | Did it communicate the result correctly?          |

### 16.2 Final-answer evaluation versus trajectory evaluation

Final-answer evaluation checks only the response.

Trajectory evaluation checks how the agent reached that response.

```text
User Request
    |
    v
Agent Reasoning / Decisions
    |
    v
Tool Selection
    |
    v
Tool Arguments
    |
    v
Tool Result
    |
    v
Additional Decisions
    |
    v
Final Answer
```

An agent may produce a correct final answer through an inefficient or unsafe path. Therefore, evaluating only the final answer is insufficient for many agent applications.

### 16.3 Agent evaluation test cases

Include examples such as:

- A request requiring one tool.
- A request requiring multiple tools.
- A request where no tool is necessary.
- A tool returning an error.
- A tool returning empty data.
- An ambiguous user request.
- A request outside the agent's permissions.
- A request requiring human approval.
- A request where the correct behavior is to refuse.

### 16.4 Trajectory evaluation

Trajectory evaluators can assess:

- Correct tool selection.
- Appropriate action sequence.
- Correct tool arguments.
- Whether the agent followed constraints.
- Whether the agent stopped at the correct point.

LangSmith's evaluation ecosystem supports trajectory-oriented evaluation approaches, including LLM-based judging.

---

## 17. Experiment Tracking and Comparison

An experiment represents an evaluation run against a dataset.

Experiments help compare different versions of an application.

### 17.1 Example experiment strategy

```text
Dataset: support-quality-v1
|
+-- Experiment A: baseline-prompt
|
+-- Experiment B: improved-prompt
|
+-- Experiment C: new-model
|
+-- Experiment D: improved-retriever
|
+-- Experiment E: final-candidate
```

### 17.2 Compare application versions

| Metric           | Baseline | Candidate |
| ---------------- | -------: | --------: |
| Correctness      |     0.78 |      0.88 |
| Faithfulness     |     0.82 |      0.91 |
| Relevance        |     0.85 |      0.89 |
| Average latency  |    2.1 s |     2.4 s |
| Cost per request |   $0.010 |    $0.013 |

*Illustrative values only.*

The candidate improves quality but increases latency and cost.

A production decision should consider whether the quality improvement justifies the additional cost and latency.

### 17.3 Controlled experiments

When comparing versions:

- Keep the dataset fixed.
- Keep evaluator definitions fixed.
- Record model identifiers.
- Record prompt versions.
- Record retrieval configuration.
- Record temperature and other generation parameters.
- Compare the same examples.
- Inspect regressions, not just average scores.

### 17.4 Regression testing

A regression occurs when a change causes previously acceptable behavior to become worse.

Examples:

- A prompt change reduces correctness.
- A new model increases hallucinations.
- A retriever change reduces recall.
- A tool schema change causes invalid arguments.
- A middleware change blocks valid requests.

Use a fixed regression dataset for every important release.

---

## 18. Online Evaluation and Production Monitoring

Offline evaluation tests controlled examples. Online evaluation observes actual production behavior.

### 18.1 Production monitoring architecture

```text
                 Production Application
                           |
                           v
                      User Request
                           |
                           v
                    Application Logic
                           |
                           v
                     Model / Agent
                           |
                           v
                     Final Response
                           |
                           v
                    LangSmith Traces
                           |
              +------------+------------+
              |                         |
              v                         v
       Online Evaluators          User Feedback
              |                         |
              +------------+------------+
                           |
                           v
                    Quality Monitoring
                           |
                           v
                  Failure Investigation
                           |
                           v
                    Dataset Creation
                           |
                           v
                    Offline Evaluation
                           |
                           v
                    Improved Release
```

### 18.2 Online evaluation criteria

Useful production evaluators include:

- Response relevance.
- Potential hallucination.
- Safety violations.
- Missing citations.
- Invalid structured output.
- Unexpected tool usage.
- Excessive response length.
- User dissatisfaction signals.

### 18.3 Sampling production traffic

Evaluating every request may be expensive.

Use sampling or filters to select traces for evaluation.

For example:

- Evaluate all failed requests.
- Evaluate a percentage of successful requests.
- Evaluate requests with negative user feedback.
- Evaluate high-risk workflows at a higher sampling rate.
- Evaluate new model or prompt versions more frequently.

Sampling should be designed so that important failure classes are not systematically excluded.

### 18.4 Online evaluator limitations

Online evaluation often lacks a reference answer.

This means evaluators may estimate quality rather than establish ground-truth correctness.

Use user feedback, expert review, and curated datasets to validate online evaluator behavior.

---

## 19. User Feedback and Annotation

User feedback provides signals that automated evaluation may miss.

### 19.1 Feedback types

| Feedback            | Meaning                                |
| ------------------- | -------------------------------------- |
| Thumbs up           | User found the response useful         |
| Thumbs down         | User found the response unsatisfactory |
| Rating              | Quantitative satisfaction signal       |
| Reviewer annotation | Expert assessment                      |
| Correction          | User-provided corrected information    |
| Escalation          | User needs human assistance            |

### 19.2 Feedback loop

```text
User Interaction
       |
       v
Application Response
       |
       v
User Feedback
       |
       v
Trace Inspection
       |
       v
Failure Categorization
       |
       v
Dataset Example
       |
       v
Regression Evaluation
       |
       v
Application Improvement
```

### 19.3 Human annotation

Annotation queues help organize human review.

A reviewer can evaluate:

- Factual correctness.
- Relevance.
- Safety.
- Completeness.
- Tool usage.
- Policy compliance.

Use written annotation guidelines so different reviewers apply the same criteria.

### 19.4 Feedback is not ground truth by default

A user may dislike a correct answer or approve an incorrect one.

Treat feedback as a useful signal that should be combined with other evidence.

---

## 20. Token Usage, Latency, and Cost Observability

Quality is only one part of production performance.

An LLM application must also meet operational requirements.

### 20.1 Token usage

Track:

- Input tokens.
- Output tokens.
- Total tokens.
- Tokens per conversation.
- Tokens per successful task.
- Token usage by model.
- Token usage by feature.

### 20.2 Latency

Useful latency metrics:

| Metric              | Meaning                              |
| ------------------- | ------------------------------------ |
| End-to-end latency  | Total request duration               |
| Model latency       | Model invocation duration            |
| Retrieval latency   | Retrieval operation duration         |
| Tool latency        | Tool execution duration              |
| Time to first token | Time before the first streamed token |
| P50 latency         | Median latency                       |
| P95 latency         | 95th percentile latency              |
| P99 latency         | 99th percentile latency              |

### 20.3 Cost analysis

A simplified model cost calculation:

\[
C =
\frac{T_{in}}{10^6}P_{in}
+
\frac{T_{out}}{10^6}P_{out}
\]

Where:

- \(T_{in}\) = input token count.
- \(T_{out}\) = output token count.
- \(P_{in}\) = price per million input tokens.
- \(P_{out}\) = price per million output tokens.

Actual cost may also include tool calls, embedding generation, reranking, storage, and other services.

### 20.4 Operational dashboards

Track:

- Request volume.
- Error rate.
- Model latency.
- End-to-end latency.
- Token consumption.
- Estimated cost.
- Evaluator scores.
- User satisfaction.
- Tool failure rate.
- Retrieval failure rate.

LangSmith provides trace-level inspection and evaluation analytics. For broader infrastructure metrics, integrate with your existing monitoring and telemetry stack.

---

## 21. Observability for LangGraph Applications

LangGraph applications contain state transitions, nodes, conditional routing, tools, and checkpoints.

Tracing is particularly useful for understanding these workflows.

### 21.1 Graph execution visibility

```text
Graph Execution
      |
      v
   START
      |
      v
  Classifier Node
      |
      v
 Conditional Route
      |
   +--+--+
   |     |
   v     v
  RAG   Tools
   |     |
   +--+--+
      |
      v
 Response Node
      |
      v
     END
```

A useful trace should help identify:

- Which nodes executed?
- Which route was selected?
- Which tools were invoked?
- Which model calls occurred?
- Where did an exception happen?
- How long did each step take?
- Did the graph resume from a checkpoint?
- Did a human approval interrupt execution?

### 21.2 Trace LangGraph executions

LangGraph uses LangChain Runnable-compatible components and supports LangSmith tracing.

For example:

```python
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class State(TypedDict):
    question: str
    answer: str


def answer_node(state: State):
    return {
        "answer": f"Received: {state['question']}"
    }


builder = StateGraph(State)

builder.add_node("answer", answer_node)

builder.add_edge(START, "answer")
builder.add_edge("answer", END)

graph = builder.compile()

result = graph.invoke({
    "question": "What is LangSmith?"
})

print(result)
```

With tracing configured, graph execution can be inspected in LangSmith.

### 21.3 Debugging graph executions

Inspect:

1. Root graph execution.
2. Node execution order.
3. Conditional routing.
4. Model and tool child runs.
5. State updates.
6. Exceptions.
7. Checkpoint and resume behavior.

For long-running or stateful graphs, combine trace inspection with LangGraph checkpoint inspection.

---

## 22. Testing and Evaluation in CI/CD

Evaluation should be part of the development and deployment lifecycle.

### 22.1 CI/CD evaluation workflow

```text
Developer Changes
       |
       v
Unit Tests
       |
       v
Integration Tests
       |
       v
Offline LangSmith Evaluation
       |
       v
Compare with Baseline
       |
       v
Quality Thresholds
       |
   +---+---+
   |       |
 PASS    FAIL
   |       |
   v       v
Deploy   Block Release
   |
   v
Online Monitoring
```

### 22.2 Define release thresholds

Example:

```python
QUALITY_THRESHOLDS = {
    "correctness": 0.85,
    "faithfulness": 0.90,
    "relevance": 0.85,
    "safety": 1.00
}
```

These are illustrative thresholds, not universal standards.

### 22.3 CI/CD quality gates

A release can be blocked when:

- Critical correctness falls below its threshold.
- Safety checks fail.
- Structured output becomes invalid.
- Tool execution regressions occur.
- Retrieval recall drops significantly.
- Latency exceeds the agreed limit.
- Cost exceeds the approved budget.

Do not rely only on a weighted average. Critical safety and correctness failures should have independent release gates.

### 22.4 Reproducibility

Record:

```text
Application Version
Prompt Version
Model Identifier
Model Parameters
Dataset Version
Evaluator Version
Retriever Configuration
Embedding Model
Vector Store Configuration
Evaluation Timestamp
```

Without these details, comparing experiments can become misleading.

---

## 23. Advanced Observability Patterns

### 23.1 Trace sampling

Sampling reduces the volume and cost of tracing.

Possible strategies:

- Sample a percentage of normal traffic.
- Trace all errors.
- Trace high-risk operations.
- Trace new releases more heavily.
- Trace requests with negative feedback.

Maintain enough representative data to detect quality and reliability issues.

### 23.2 Trace filtering

Use tags and metadata to distinguish:

- Application versions.
- Environments.
- Model providers.
- Feature categories.
- Customer tiers.
- Workflow types.
- Release candidates.

Avoid sensitive identifiers and unnecessary personal data.

### 23.3 Distributed tracing

For applications split across services:

```text
API Gateway
    |
    v
Backend Service
    |
    v
RAG Service
    |
    v
Vector Database
    |
    v
Model Provider
```

Use distributed tracing or supported OpenTelemetry instrumentation to connect operations across service boundaries.

LangSmith supports OpenTelemetry-based tracing workflows. Ensure trace and experiment identifiers are propagated correctly when using OpenTelemetry evaluation.

### 23.4 OpenTelemetry integration

OpenTelemetry is a vendor-neutral observability standard.

It provides:

- Traces.
- Metrics.
- Logs.
- Span attributes.
- Context propagation.
- Exporters.

LangSmith can receive appropriately instrumented OpenTelemetry traces.

Use the LangSmith OpenTelemetry documentation for required endpoints, headers, and span attributes.

### 23.5 Custom trace instrumentation

Use custom spans or traced functions for operations that are not automatically instrumented.

Examples:

- Business-rule execution.
- Authorization checks.
- External API calls.
- Document transformation.
- Custom ranking.
- Post-processing.

Instrumentation should reveal meaningful operations rather than create excessive low-value spans.

---

## 24. Production Architecture

### 24.1 Production observability architecture

```text
                   CLIENT APPLICATION
                           |
                           v
                      API GATEWAY
                           |
                           v
                    BACKEND SERVICES
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          LANGCHAIN      LANGGRAPH    RETRIEVAL
             |             |             |
             +-------------+-------------+
                           |
                           v
                    MODEL PROVIDERS
                           |
                           v
                    APPLICATION OUTPUT
                           |
                           v
                    TRACE INSTRUMENTATION
                           |
              +------------+------------+
              |                         |
              v                         v
         LANGSMITH                 METRICS SYSTEM
              |                         |
       +------+-------+                 |
       |              |                 |
       v              v                 |
    Tracing       Evaluation            |
       |              |                 |
       +------+-------+                 |
              |                         |
              v                         v
         Dashboards                  Alerts
              |
              v
       Human Review / Feedback
              |
              v
       Dataset Improvements
              |
              v
       Offline Regression Tests
```

### 24.2 Production best practices

**Instrumentation**

- Enable tracing for important workflows.
- Use meaningful run names.
- Add consistent tags and metadata.
- Capture errors and relevant execution details.
- Instrument custom business logic.

**Security**

- Redact sensitive data.
- Protect API keys.
- Restrict workspace permissions.
- Define retention policies.
- Apply tenant isolation.
- Avoid logging secrets.

**Performance**

- Use sampling where appropriate.
- Avoid excessive instrumentation.
- Monitor trace ingestion failures.
- Prefer supported SDK instrumentation.
- Monitor evaluation overhead.

**Evaluation**

- Maintain representative datasets.
- Use independent evaluators for critical criteria.
- Compare candidate versions against fixed baselines.
- Review individual failures.
- Include human review for high-impact decisions.

**Operations**

- Separate development and production projects.
- Record release metadata.
- Monitor error rates and latency.
- Establish alerts for critical regressions.
- Periodically review evaluator quality.

---

## 25. Common Mistakes and Troubleshooting

| Problem                        | Likely cause                                         | Recommended action                                 |
| ------------------------------ | ---------------------------------------------------- | -------------------------------------------------- |
| No traces appear               | Tracing disabled                                     | Check `LANGSMITH_TRACING`                        |
| Authentication failure         | Invalid API key                                      | Verify workspace API credentials                   |
| Wrong project                  | Incorrect project environment                        | Check `LANGSMITH_PROJECT`                        |
| Missing child runs             | Unsupported component or missing context propagation | Inspect instrumentation and Runnable configuration |
| Incomplete token usage         | Provider does not expose expected usage data         | Inspect provider response and integration support  |
| Evaluation fails               | Invalid dataset or evaluator schema                  | Validate example inputs and outputs                |
| Scores are misleading          | Poor evaluator design                                | Calibrate against human-reviewed examples          |
| High evaluation cost           | Excessive judge calls                                | Sample and optimize evaluation                     |
| High trace volume              | Over-instrumentation                                 | Filter or sample traces                            |
| Sensitive data appears         | Inadequate redaction                                 | Review trace inputs and outputs                    |
| Production quality degrades    | Model, prompt, retrieval, or traffic changes         | Compare traces and run regression evaluation       |
| Experiment is not reproducible | Dataset or configuration changed                     | Pin dataset and evaluator versions                 |

### 25.1 Debugging checklist

When a trace is missing:

1. Confirm the correct environment variables.
2. Confirm the API key is valid.
3. Confirm the configured project.
4. Check whether tracing was disabled in the request context.
5. Confirm that the application completed or emitted the relevant run.
6. Check network and SDK errors.

When evaluation scores are unexpectedly low:

1. Inspect failed examples.
2. Verify reference answers.
3. Check the target function's output schema.
4. Inspect evaluator inputs.
5. Check whether the evaluator measures the intended property.
6. Compare the model, prompt, and retrieval configuration.
7. Review judge consistency.

---

## 26. LangSmith API and SDK Concepts

The Python package `langsmith` provides programmatic access to LangSmith capabilities.

Important concepts include:

| API / Concept         | Purpose                                              |
| --------------------- | ---------------------------------------------------- |
| `Client`            | Interact with datasets, examples, projects, and runs |
| `create_dataset()`  | Create an evaluation dataset                         |
| `create_example()`  | Add an example                                       |
| `list_examples()`   | Retrieve dataset examples                            |
| `evaluate()`        | Run an evaluation                                    |
| `@traceable`        | Trace custom functions                               |
| `tracing_context()` | Control tracing in a context                         |
| Feedback              | Attach evaluation or human feedback to runs          |

Example:

```python
from langsmith import Client

client = Client()

datasets = client.list_datasets()

for dataset in datasets:
    print(dataset.name)
```

Use the SDK reference for the exact parameters and return types supported by your installed version.

### 26.1 SDK versus REST API

Prefer the supported Python or TypeScript SDK for normal application instrumentation and evaluation.

Direct REST API instrumentation is useful when:

- An SDK integration is unavailable.
- A custom platform needs direct API access.
- You need to implement a specialized ingestion workflow.

The SDK provides batching and background-sending optimizations that are important for avoiding unnecessary application latency.

---

## 27. LangSmith Evaluation Strategy for Different Applications

### 27.1 Chatbot

Evaluate:

- Answer correctness.
- Relevance.
- Tone.
- Context retention.
- Safety.
- User satisfaction.

### 27.2 RAG application

Evaluate:

- Retrieval recall.
- Context precision.
- Faithfulness.
- Answer correctness.
- Citation correctness.
- Retrieval latency.

### 27.3 AI agent

Evaluate:

- Task completion.
- Tool selection.
- Tool arguments.
- Tool execution.
- Trajectory correctness.
- Safety.
- Efficiency.

### 27.4 Structured output application

Evaluate:

- JSON validity.
- Schema compliance.
- Required fields.
- Type correctness.
- Semantic correctness.
- Error handling.

### 27.5 Multi-agent system

Evaluate:

- Agent selection.
- Delegation correctness.
- Message quality.
- Handoff correctness.
- Shared-state consistency.
- Final task completion.
- Execution cost.

---

## 28. Interview Questions and Answers

### Q1. What is LangSmith?

LangSmith is a platform for observing, debugging, evaluating, and monitoring LLM-powered applications. It provides tracing, datasets, experiments, evaluators, and production feedback workflows.

### Q2. What is tracing in LangChain?

Tracing records the execution of an LLM application, including operations such as model calls, tool calls, retrieval, inputs, outputs, metadata, and errors.

### Q3. What is the difference between a trace and a run?

A trace represents a complete logical execution tree. A run represents an individual operation within that tree.

### Q4. What is a LangSmith project?

A project groups related traces and helps organize application executions by environment, feature, or workflow.

### Q5. What is a LangSmith dataset?

A dataset is a collection of representative input examples and, where available, expected outputs used for evaluation.

### Q6. What is an evaluator?

An evaluator measures an application's output or execution against a defined criterion and produces scores, labels, or feedback.

### Q7. What is LLM-as-a-judge?

It is an evaluation approach where a language model assesses another model's output using a defined rubric or evaluation prompt.

### Q8. What is the difference between offline and online evaluation?

Offline evaluation tests controlled datasets before or during development. Online evaluation monitors real production executions to identify quality problems and anomalies.

### Q9. Why is exact-match evaluation insufficient for natural language?

Different sentences can express the same meaning. Exact matching can mark a semantically correct response as incorrect.

### Q10. What is faithfulness in RAG?

Faithfulness measures whether generated claims are supported by the retrieved context rather than being invented or unsupported.

### Q11. What is context precision?

Context precision measures how much of the retrieved context is relevant to the user's question.

### Q12. What is context recall?

Context recall measures whether the retrieval system found the information needed to answer the question.

### Q13. What is trajectory evaluation?

Trajectory evaluation assesses the sequence of actions taken by an agent, including tool selection, arguments, and intermediate decisions.

### Q14. Why should agent evaluation include tool calls?

An agent can produce a plausible final response while using an incorrect, unnecessary, or unsafe tool. Tool-level evaluation reveals these failures.

### Q15. What is an evaluation experiment?

An experiment is a recorded evaluation run against a dataset. It allows comparison of different application versions and configurations.

### Q16. How do you prevent evaluation regressions?

Maintain a fixed regression dataset, run evaluation during CI/CD, compare against a baseline, and block releases when critical quality thresholds fail.

### Q17. How do you evaluate an LLM application without reference answers?

Use online evaluators, deterministic checks, user feedback, expert review, and carefully calibrated LLM judges. Recognize that these provide quality signals rather than guaranteed ground truth.

### Q18. How do you reduce LangSmith tracing overhead?

Use appropriate sampling, avoid unnecessary instrumentation, keep trace payloads reasonable, and use supported SDK mechanisms for background and batched trace delivery.

### Q19. How do you protect sensitive data in traces?

Use redaction, data minimization, conditional tracing, access control, retention policies, and careful metadata design.

### Q20. What is the role of LangSmith in production?

It provides visibility into real executions, supports quality monitoring, helps diagnose failures, and connects production feedback to offline evaluation and application improvement.

### Q21. What is the difference between LangSmith and LangGraph?

LangGraph is an orchestration framework for stateful workflows and agents. LangSmith is an observability and evaluation platform. They complement each other.

### Q22. Can LangSmith be used without LangChain?

Yes. LangSmith supports tracing and evaluation workflows for applications beyond LangChain, including supported OpenTelemetry instrumentation.

### Q23. What is the difference between monitoring and evaluation?

Monitoring observes operational and behavioral signals over time. Evaluation measures application behavior against defined criteria. They overlap but are not interchangeable.

### Q24. Why should LLM judges be calibrated?

LLM judges can be biased or inconsistent. Calibration against human-reviewed examples helps determine whether their scores are reliable enough for the intended use.

### Q25. What is a production feedback loop?

It is a continuous improvement process in which production traces and user feedback reveal failure cases, those cases become evaluation examples, and offline experiments validate fixes before deployment.

---

## 29. Practical Exercises

### Beginner

1. Install the LangSmith Python SDK.
2. Configure tracing with environment variables.
3. Trace a basic ChatOpenAI invocation.
4. Trace an LCEL chain.
5. Create a LangSmith project.
6. Inspect a trace and identify its child runs.
7. Add tags and metadata.
8. Trace a custom Python function with `@traceable`.

### Intermediate

1. Create a question-answer dataset.
2. Add at least 30 evaluation examples.
3. Write an exact-match evaluator.
4. Write a keyword coverage evaluator.
5. Run an offline evaluation.
6. Compare two prompt versions.
7. Create a regression dataset.
8. Evaluate a RAG pipeline.
9. Inspect failed examples.
10. Build a structured-output evaluator.

### Advanced

1. Create an LLM-as-a-judge evaluator.
2. Calibrate the judge against human-reviewed examples.
3. Evaluate an agent's tool selection.
4. Evaluate agent trajectories.
5. Set up online evaluation for production traces.
6. Implement conditional tracing for sensitive requests.
7. Integrate OpenTelemetry instrumentation.
8. Build a CI quality gate.
9. Design trace sampling for high-volume production traffic.
10. Build a production feedback-to-dataset workflow.

### Expert / Production

1. Design observability for a multi-agent platform.
2. Create separate evaluation suites for retrieval, generation, and tool execution.
3. Build a versioned benchmark dataset.
4. Compare model and prompt releases under fixed conditions.
5. Define quality, latency, and cost release gates.
6. Implement data minimization and trace retention policies.
7. Build a monitoring strategy for production anomalies.
8. Design a human-review process for high-impact outputs.
9. Evaluate the reliability of LLM judges.
10. Build a continuous evaluation lifecycle from production feedback.

---

## 30. Revision Checklist

### LangSmith fundamentals

- [ ] Understand LangSmith's purpose.
- [ ] Understand observability versus evaluation.
- [ ] Understand projects, traces, runs, and threads.
- [ ] Understand LangChain and LangGraph integration.

### Tracing

- [ ] Enable automatic tracing.
- [ ] Configure environment variables.
- [ ] Inspect model and tool runs.
- [ ] Trace custom functions.
- [ ] Add tags and metadata.
- [ ] Understand parent-child execution.
- [ ] Configure conditional tracing.

### Datasets

- [ ] Create datasets.
- [ ] Add examples.
- [ ] Understand dataset schemas.
- [ ] Version datasets.
- [ ] Build representative evaluation cases.
- [ ] Use fixed dataset versions for reproducibility.

### Evaluation

- [ ] Understand offline evaluation.
- [ ] Understand online evaluation.
- [ ] Build code evaluators.
- [ ] Understand LLM-as-a-judge.
- [ ] Understand pairwise evaluation.
- [ ] Understand composite evaluation.
- [ ] Use human evaluation.

### RAG and agents

- [ ] Evaluate retrieval quality.
- [ ] Evaluate answer faithfulness.
- [ ] Evaluate answer correctness.
- [ ] Evaluate tool selection.
- [ ] Evaluate tool arguments.
- [ ] Evaluate agent trajectories.

### Production

- [ ] Monitor latency and cost.
- [ ] Configure sampling.
- [ ] Protect sensitive data.
- [ ] Implement CI/CD evaluation.
- [ ] Establish regression thresholds.
- [ ] Connect production feedback to datasets.
- [ ] Maintain reproducible experiments.

---

## 31. Key Takeaways

1. LangSmith provides observability and evaluation for LLM applications.
2. Traces reveal how an application executes.
3. Runs represent individual operations within traces.
4. Projects organize related traces.
5. Datasets provide repeatable evaluation examples.
6. Evaluators measure specific quality dimensions.
7. Offline evaluation validates changes before deployment.
8. Online evaluation monitors production behavior.
9. LLM-as-a-judge supports semantic evaluation but requires calibration.
10. RAG systems need separate retrieval and generation evaluation.
11. Agents need trajectory and tool-use evaluation, not only final-answer evaluation.
12. Human feedback helps discover failures that automated tests miss.
13. Evaluation should be integrated into CI/CD.
14. Production observability must account for privacy, security, cost, and performance.
15. Production traces should continuously improve offline evaluation datasets.

**Core principle:** Do not measure an LLM application only by whether it returns an answer. Measure whether it returns a correct, relevant, safe, reliable, efficient, and reproducible result.

---

## 32. Official Documentation and References

### LangSmith

- [LangSmith Documentation](https://docs.langchain.com/langsmith/overview)
- [Trace with LangChain](https://docs.langchain.com/langsmith/trace-with-langchain)
- [Trace with API](https://docs.langchain.com/langsmith/trace-with-api)
- [Conditional Tracing](https://docs.langchain.com/langsmith/conditional-tracing)
- [Evaluation Overview](https://docs.langchain.com/langsmith/evaluation)
- [Evaluation Types](https://docs.langchain.com/langsmith/evaluation-types)
- [Manage Datasets](https://docs.langchain.com/langsmith/manage-datasets)
- [Run Evaluations](https://docs.langchain.com/langsmith/evaluate)
- [Online Evaluations](https://docs.langchain.com/langsmith/online-evaluations)
- [LLM-as-a-Judge Online Evaluators](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge)
- [OpenTelemetry Evaluation](https://docs.langchain.com/langsmith/evaluate-with-opentelemetry)

### LangChain and LangGraph

- [LangChain Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Agent Evaluation](https://docs.langchain.com/oss/python/langchain/test/evals)
- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)

### SDK References

- [LangSmith Python SDK](https://github.com/langchain-ai/langsmith-sdk)
- [LangSmith Python API Reference](https://docs.smith.langchain.com/reference/python)
- [LangChain Python API Reference](https://reference.langchain.com/python/)

---

**Next chapter:** `25-langchain-testing-and-quality-engineering.md`

Focus: unit testing, integration testing, mock models, fake embeddings, tool testing, deterministic agent tests, graph testing, evaluation-driven development, regression suites, CI/CD quality gates, and reliability engineering.
