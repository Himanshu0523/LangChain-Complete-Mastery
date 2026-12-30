
# LangChain Performance and Cost Optimization

> A comprehensive guide to optimizing latency, throughput, token consumption, model inference, retrieval, agent execution, caching, concurrency, and operational costs in LangChain applications — from basic optimization techniques to production-grade performance engineering.

---

## Table of Contents

1. [Introduction to Performance Engineering](#1-introduction-to-performance-engineering)
2. [Performance Fundamentals](#2-performance-fundamentals)
3. [Performance Metrics and SLOs](#3-performance-metrics-and-slos)
4. [Understanding LangChain Execution Overhead](#4-understanding-langchain-execution-overhead)
5. [LLM Latency Optimization](#5-llm-latency-optimization)
6. [Token Consumption Optimization](#6-token-consumption-optimization)
7. [Model Selection and Routing](#7-model-selection-and-routing)
8. [Prompt Optimization](#8-prompt-optimization)
9. [Conversation Context Optimization](#9-conversation-context-optimization)
10. [Caching Strategies](#10-caching-strategies)
11. [Batch Processing and Concurrency](#11-batch-processing-and-concurrency)
12. [Asynchronous Execution](#12-asynchronous-execution)
13. [Streaming Performance](#13-streaming-performance)
14. [RAG Performance Optimization](#14-rag-performance-optimization)
15. [Vector Search Optimization](#15-vector-search-optimization)
16. [Agent Performance Optimization](#16-agent-performance-optimization)
17. [Tool Execution Optimization](#17-tool-execution-optimization)
18. [Memory and State Optimization](#18-memory-and-state-optimization)
19. [Embedding Performance Optimization](#19-embedding-performance-optimization)
20. [Database and Infrastructure Optimization](#20-database-and-infrastructure-optimization)
21. [Cost Engineering](#21-cost-engineering)
22. [Observability and Performance Profiling](#22-observability-and-performance-profiling)
23. [Benchmarking and Load Testing](#23-benchmarking-and-load-testing)
24. [Production Optimization Patterns](#24-production-optimization-patterns)
25. [Common Performance Anti-Patterns](#25-common-performance-anti-patterns)
26. [Enterprise Performance Architecture](#26-enterprise-performance-architecture)
27. [Optimization Workflow](#27-optimization-workflow)
28. [Practical Implementation](#28-practical-implementation)
29. [Interview Questions and Answers](#29-interview-questions-and-answers)
30. [Advanced Exercises](#30-advanced-exercises)
31. [Performance Optimization Checklist](#31-performance-optimization-checklist)
32. [Quick Revision](#32-quick-revision)
33. [Official References](#33-official-references)

---

# 1. Introduction to Performance Engineering

## 1.1 What is performance optimization?

Performance optimization is the systematic process of improving an application's execution characteristics while preserving its functional correctness, reliability, and output quality.

For LangChain applications, performance optimization focuses on:

- Reducing LLM inference latency.
- Minimizing input and output tokens.
- Reducing unnecessary model calls.
- Improving retrieval speed.
- Increasing concurrent request capacity.
- Avoiding redundant tool execution.
- Optimizing agent execution paths.
- Reducing infrastructure and API costs.
- Maintaining answer quality while optimizing resources.

Performance is not simply about making a model respond faster.

A system that returns an incorrect answer in 200 milliseconds is not better than one that returns a correct answer in 800 milliseconds.

The objective is to optimize the complete quality-performance-cost relationship.

## 1.2 Three dimensions of optimization

| Dimension   | Objective                   | Important metrics                         |
| ----------- | --------------------------- | ----------------------------------------- |
| Performance | Execute faster              | Latency, throughput, concurrency          |
| Cost        | Consume fewer resources     | Token cost, API cost, infrastructure cost |
| Quality     | Preserve or improve results | Accuracy, relevance, groundedness         |

These dimensions can conflict.

For example:

- A larger model may improve answer quality but increase cost.
- More retrieval documents may improve recall but increase prompt size.
- Parallel execution may improve latency but increase simultaneous provider usage.
- Aggressive caching may reduce cost but return stale results.

Optimization must consider all three dimensions.

## 1.3 Performance versus cost versus quality

Consider a RAG application.

| Architecture                          |            Latency |     Cost | Quality           |
| ------------------------------------- | -----------------: | -------: | ----------------- |
| Large model, large context            |               High |     High | Potentially high  |
| Small model, limited context          |                Low |      Low | May decrease      |
| Hybrid retrieval and model routing    |           Moderate | Moderate | Potentially high  |
| Cached, evaluated, optimized pipeline | Low for cache hits |    Lower | Must be validated |

The best architecture depends on workload requirements and measured results.

## 1.4 Optimization principles

1. Measure before optimizing.
2. Identify the actual bottleneck.
3. Optimize expensive operations first.
4. Avoid unnecessary model calls.
5. Prefer deterministic operations when appropriate.
6. Parallelize independent operations.
7. Reduce unnecessary context.
8. Cache reusable results.
9. Apply explicit resource limits.
10. Measure quality after every optimization.

---

# 2. Performance Fundamentals

## 2.1 Latency

Latency is the time required to complete an operation.

For a complete LangChain request:

\[
T_{total} =
T_{network} +
T_{retrieval} +
T_{embedding} +
T_{LLM} +
T_{tools} +
T_{processing}
\]

The actual execution path varies depending on the application.

Example:

```text
User Request
    |
    v
API Gateway              20 ms
    |
    v
Query Embedding          40 ms
    |
    v
Vector Retrieval         80 ms
    |
    v
Prompt Construction      10 ms
    |
    v
LLM Inference           900 ms
    |
    v
Post-processing          20 ms
    |
    v
Response
```

Total:

\[
T_{total}=20+40+80+10+900+20
\]

\[
T_{total}=1070\text{ ms}
\]

The LLM consumes most of the latency budget.

Optimizing prompt construction by 5 milliseconds will have little impact compared with improving the model call.

## 2.2 Throughput

Throughput measures how many requests a system processes within a unit of time.

\[
Throughput = \frac{CompletedRequests}{Time}
\]

Example:

If an application processes 600 requests in 60 seconds:

\[
Throughput = \frac{600}{60}=10
\]

The throughput is 10 requests per second.

## 2.3 Concurrency

Concurrency represents the number of operations executing or in progress simultaneously.

A system can have:

- High concurrency but low throughput.
- High throughput but high latency.
- Low concurrency and low resource utilization.

For I/O-heavy LangChain applications, asynchronous execution can improve concurrency.

## 2.4 Little's Law

Little's Law describes the relationship between average concurrency, throughput, and latency.

\[
L=\lambda W
\]

Where:

- \(L\): Average number of requests in the system.
- \(\lambda\): Average arrival or completion rate.
- \(W\): Average time spent in the system.

Example:

If an application receives 20 requests per second and average latency is 2 seconds:

\[
L=20 \times 2=40
\]

Approximately 40 requests are in the system on average.

This relationship is useful when sizing worker pools and estimating concurrency requirements.

## 2.5 Tail latency

Average latency does not describe the complete user experience.

Important percentiles:

| Metric | Meaning                                   |
| ------ | ----------------------------------------- |
| P50    | Median latency                            |
| P90    | 90% of requests complete within this time |
| P95    | 95% complete within this time             |
| P99    | 99% complete within this time             |
| P99.9  | 99.9% complete within this time           |

Example:

```text
P50 = 400 ms
P90 = 900 ms
P95 = 1.4 s
P99 = 4.5 s
```

The P99 value indicates that a small percentage of requests experience substantially higher latency.

Tail latency often increases because of:

- Provider congestion.
- Network instability.
- Slow retrieval.
- Queue backlogs.
- Tool timeouts.
- Retry storms.
- Resource contention.

---

# 3. Performance Metrics and SLOs

## 3.1 Core metrics

### Application metrics

- Request latency.
- First-token latency.
- Total generation time.
- Requests per second.
- Error rate.
- Timeout rate.
- Queue wait time.
- Concurrent executions.

### LLM metrics

- Input tokens.
- Output tokens.
- Tokens per second.
- Time to first token.
- Model invocation count.
- Provider rate-limit responses.
- Retry count.
- Model-specific cost.

### Retrieval metrics

- Embedding latency.
- Vector search latency.
- Number of retrieved documents.
- Reranking latency.
- Context token count.
- Retrieval recall.
- Retrieval precision.

### Agent metrics

- Agent execution duration.
- Number of model turns.
- Number of tool calls.
- Tool failure rate.
- Number of repeated actions.
- Total tokens per task.
- Human approval wait time.

## 3.2 Service Level Indicators

An SLI is a measurable indicator of service behavior.

Examples:

```text
Request latency
Successful request percentage
Tool execution success
RAG retrieval latency
Streaming first-token latency
```

## 3.3 Service Level Objectives

An SLO is a target for an SLI.

Example:

| SLI                   | Example SLO       |
| --------------------- | ----------------- |
| API availability      | 99.9%             |
| P95 request latency   | Under 3 seconds   |
| Retrieval P95         | Under 300 ms      |
| Tool success rate     | Above 99%         |
| Streaming first token | Under 1.5 seconds |

These values are illustrative. Actual targets must be based on workload, provider behavior, and business requirements.

## 3.4 Error budgets

An error budget is the amount of unreliability permitted by an availability objective.

For an SLO of 99.9% availability:

\[
ErrorBudget=1-0.999=0.001
\]

For a 30-day period:

\[
30 \times 24 \times 60 \times 0.001
=43.2\text{ minutes}
\]

This provides a basis for balancing reliability improvements with feature development.

---

# 4. Understanding LangChain Execution Overhead

## 4.1 LangChain execution model

LangChain applications are composed of components such as:

- Models.
- Prompts.
- Messages.
- Output parsers.
- Retrievers.
- Tools.
- Runnables.
- Agents.

The orchestration framework connects these components.

A typical execution flow:

```text
Input
  |
  v
Runnable
  |
  +------> Prompt
  |          |
  |          v
  |        Model
  |          |
  |          v
  |        Parser
  |
  v
Output
```

LangChain abstractions do not automatically make an application slow.

The dominant costs usually come from external operations:

- Model inference.
- Network communication.
- Embedding APIs.
- Vector database queries.
- External tools.
- Database operations.

However, unnecessary orchestration, serialization, transformations, and repeated calls can still contribute overhead.

## 4.2 Profile individual components

Use separate timing boundaries.

```python
import time

def measure_execution(name, operation):
    start = time.perf_counter()

    result = operation()

    elapsed = time.perf_counter() - start

    print({
        "operation": name,
        "duration_seconds": round(elapsed, 4),
    })

    return result
```

Usage:

```python
documents = measure_execution(
    "retrieval",
    lambda: retriever.invoke("Explain distributed caching")
)

response = measure_execution(
    "model",
    lambda: model.invoke("Explain distributed caching")
)
```

This simple approach is useful during local profiling.

For production systems, use structured telemetry and distributed tracing rather than relying on printed timings.

## 4.3 Profile the critical path

The critical path is the sequence of dependent operations that determines total request latency.

Example:

```text
Authenticate
    |
    v
Retrieve Context
    |
    v
Generate Answer
    |
    v
Validate Output
```

Independent operations may execute concurrently.

```text
             +--> Load User Preferences --+
Request -----|                            |----> Generate Answer
             +--> Retrieve Documents -----+
```

The total latency of parallel operations is approximately determined by the slowest branch, plus coordination overhead.

\[
T_{parallel}\approx\max(T_1,T_2,\ldots,T_n)+T_{coordination}
\]

---

# 5. LLM Latency Optimization

## 5.1 Understand model latency

LLM request latency can be divided into:

1. Request preparation.
2. Network transmission.
3. Provider queueing.
4. Prompt processing.
5. Token generation.
6. Response transmission.

The first generated token and complete response have different latency characteristics.

## 5.2 Time to First Token

TTFT measures the time between sending a request and receiving the first generated token.

\[
TTFT=T_{firstToken}-T_{requestStart}
\]

TTFT is important for interactive applications.

A user may perceive an application as responsive even if the complete answer takes longer, provided streaming begins quickly.

## 5.3 Time per output token

A simplified generation estimate:

\[
T_{generation}\approx
\frac{N_{output}}{R_{generation}}
\]

Where:

- \(N_{output}\): Number of output tokens.
- \(R_{generation}\): Effective generation rate in tokens per second.

Example:

If a model generates 300 tokens at 60 tokens per second:

\[
T_{generation}\approx5\text{ seconds}
\]

Actual provider latency also includes prefill, queueing, and network overhead.

## 5.4 Reduce unnecessary model calls

A common inefficient architecture:

```text
User Request
    |
    v
LLM Classification
    |
    v
LLM Query Rewriting
    |
    v
LLM Planning
    |
    v
LLM Answer Generation
    |
    v
LLM Formatting
```

Some of these operations may be combined or replaced with deterministic logic.

An optimized architecture:

```text
User Request
    |
    v
Deterministic Routing
    |
    v
Retrieval
    |
    v
Single Generation Call
    |
    v
Structured Output
```

Do not combine calls blindly. Separate calls may be necessary for complex reasoning, validation, or safety requirements.

## 5.5 Reduce output length

Output token count directly affects generation time and cost.

Use appropriate output limits:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0,
    max_tokens=500,
)
```

The model identifier and supported parameters depend on the provider integration and installed version. Verify the provider's current parameter names before deployment.

Do not impose an output limit so low that important information gets truncated.

## 5.6 Choose an appropriate model

A large reasoning model is not necessary for every operation.

Example:

| Task                  | Potential model category        |
| --------------------- | ------------------------------- |
| Intent classification | Small, fast model               |
| Query rewriting       | Small or medium model           |
| Simple extraction     | Small model                     |
| General summarization | Small or medium model           |
| Complex reasoning     | Reasoning-capable model         |
| High-stakes analysis  | Evaluated model with validation |

Model selection should be driven by evaluation results, not parameter count alone.

## 5.7 Reduce network overhead

Potential improvements:

- Reuse HTTP connections.
- Prefer supported persistent connections.
- Deploy services near the model provider or database.
- Avoid unnecessary proxy hops.
- Reduce redundant API requests.
- Use connection pools.
- Set explicit request timeouts.

Do not create a new HTTP client for every request if the provider integration supports reusable clients.

---

# 6. Token Consumption Optimization

## 6.1 Why tokens matter

Tokens influence:

- API cost.
- Prompt processing time.
- Context-window utilization.
- Model throughput.
- Memory requirements.
- Retrieval efficiency.

Total tokens:

\[
T_{total}=T_{input}+T_{output}
\]

For multi-step agents:

\[
T_{agent}=\sum_{i=1}^{n}(T_{input_i}+T_{output_i})
\]

An agent with eight model calls can consume significantly more tokens than a single-call application.

## 6.2 Reduce input tokens

Common sources of unnecessary input tokens:

- Repeated system instructions.
- Large conversation histories.
- Irrelevant retrieved documents.
- Duplicate context.
- Excessively verbose tool descriptions.
- Large tool outputs.
- Unnecessary examples.
- Repeated schema descriptions.

Optimization strategies:

1. Remove duplicated instructions.
2. Retrieve only relevant documents.
3. Limit conversation history.
4. Summarize old messages.
5. Remove irrelevant metadata.
6. Compress large tool outputs.
7. Avoid unnecessary few-shot examples.
8. Keep schemas concise.

## 6.3 Context token budgeting

Define an explicit token budget.

Example:

```text
Maximum context budget: 12,000 tokens

System instructions:       1,000
Conversation history:      2,000
Retrieved documents:       5,000
Tool descriptions:         1,000
Current user input:           500
Reserved output:            2,500
```

The actual available context depends on the selected model and its context-window rules.

A token budget should reserve room for output and provider-specific formatting overhead.

## 6.4 Token counting

Use the provider's tokenizer where available.

For OpenAI-compatible tokenization:

```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o")

text = """
LangChain provides abstractions for building
applications powered by language models.
"""

token_count = len(encoding.encode(text))

print("Tokens:", token_count)
```

Important:

- Different models may use different tokenizers.
- Chat messages have additional formatting overhead.
- Tool schemas can contribute to prompt size.
- Provider-reported usage is more authoritative for billing.

## 6.5 Avoid excessive context

More context does not always produce better answers.

Large prompts can:

- Increase latency.
- Increase cost.
- Introduce irrelevant information.
- Make retrieval noise worse.
- Reduce attention to important details.

The goal is not maximum context. It is sufficient, relevant context.

---

# 7. Model Selection and Routing

## 7.1 Model routing

Model routing selects a model based on request characteristics.

Possible routing dimensions:

- Task complexity.
- Required reasoning.
- Data sensitivity.
- Latency target.
- Output format.
- Token budget.
- Provider availability.
- Geographic requirements.

Example:

```text
                    User Request
                         |
                         v
                   Request Router
                         |
            +------------+------------+
            |            |            |
            v            v            v
         Simple       Moderate      Complex
            |            |            |
            v            v            v
        Small Model   Medium Model  Advanced Model
            |            |            |
            +------------+------------+
                         |
                         v
                    Final Output
```

## 7.2 Cost-aware routing

Let:

- \(C_s\): Cost of the small model.
- \(C_l\): Cost of the large model.
- \(p\): Fraction of requests routed to the large model.

Expected model cost:

\[
E[C]=(1-p)C_s+pC_l
\]

Example:

```text
Small model cost:  $0.001
Large model cost:  $0.020
Large-model traffic: 20%
```

\[
E[C]=0.8(0.001)+0.2(0.020)
\]

\[
E[C]=0.0048
\]

The expected cost is $0.0048 per request under these assumed prices.

Actual costs depend on provider pricing, input/output tokens, caching, and additional operations.

## 7.3 Routing with LangChain

A simple routing function can select a model before invoking it.

```python
def select_model(query: str):
    if len(query) < 100:
        return fast_model

    return advanced_model


def answer(query: str):
    model = select_model(query)
    return model.invoke(query)
```

This example uses input length as a simplistic heuristic.

Production routing should consider evaluated task complexity and quality requirements rather than relying on text length alone.

## 7.4 Fallback models

Fallback routing helps handle provider outages and transient failures.

```text
Primary Model
     |
     v
Request
     |
     +---- Success ----> Response
     |
     +---- Retryable Failure
                 |
                 v
           Fallback Model
                 |
                 v
              Response
```

Important controls:

- Define which errors permit fallback.
- Do not retry invalid requests indefinitely.
- Keep fallback model quality within acceptable limits.
- Avoid sending sensitive data to an unapproved provider.
- Record which model generated the response.
- Apply a global request deadline.

---

# 8. Prompt Optimization

## 8.1 Prompt efficiency

Prompt optimization reduces unnecessary instructions while preserving task performance.

A good prompt should be:

- Clear.
- Specific.
- Consistent.
- Concise.
- Structured.
- Testable.

Poor prompt:

```text
You are a very intelligent, highly advanced,
extremely capable assistant who must always
provide a very comprehensive and detailed
answer to every possible question...
```

Improved prompt:

```text
You are a technical support assistant.

Answer using verified documentation.
If information is missing, state the limitation.
Use concise explanations and code examples
when they improve clarity.
```

The optimized prompt removes redundant language without changing the intended behavior.

## 8.2 Remove repeated instructions

Avoid including the same rules in:

- System prompt.
- User prompt.
- Tool description.
- Retrieved documents.
- Middleware instructions.

Use a single authoritative source where possible.

## 8.3 Prompt templates

LangChain prompt templates allow reusable prompts.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer technical questions using the supplied context."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    ),
])
```

Reuse the same prompt structure across requests.

## 8.4 Prompt caching

Some providers support caching repeated prompt prefixes or other prompt sections.

Benefits:

- Lower processing cost for eligible cached tokens.
- Reduced latency for eligible requests.
- Better efficiency for repeated static instructions.

Caching behavior is provider-specific.

A stable system prompt and consistent prompt prefix can help providers recognize reusable content.

Avoid assuming that every provider or model automatically supports prompt caching.

## 8.5 Prompt optimization must be evaluated

A shorter prompt is not automatically a better prompt.

Compare versions using:

- Task accuracy.
- Instruction following.
- Groundedness.
- Output consistency.
- Token usage.
- Latency.
- Cost.

A prompt change should pass quality regression tests before production rollout.

---

# 9. Conversation Context Optimization

## 9.1 The growing conversation problem

In a multi-turn application, the complete message history may be passed to the model repeatedly.

Example:

```text
Turn 1:  500 tokens
Turn 2:  900 tokens
Turn 3:  1,400 tokens
Turn 4:  2,000 tokens
Turn 5:  2,800 tokens
```

Repeatedly transmitting all previous messages can increase token usage and latency.

## 9.2 Sliding window

A sliding window retains only the most recent messages.

```python
def retain_recent_messages(messages, limit=10):
    return messages[-limit:]
```

Advantages:

- Simple.
- Predictable.
- Low processing overhead.

Disadvantages:

- Older important information may disappear.
- A fixed message count does not guarantee a fixed token count.
- A long single message can still exceed the context budget.

## 9.3 Summarization

Summarization compresses earlier conversation history.

```text
Full Conversation
       |
       v
Conversation Summarizer
       |
       v
Compact Summary
       |
       v
Recent Messages
       |
       v
Model
```

Use summaries for durable context, not as a replacement for exact source records when precision is required.

## 9.4 Hybrid context management

A practical approach:

```text
Current User Message
        |
        +---- Recent Messages
        |
        +---- Conversation Summary
        |
        +---- Relevant Long-Term Memory
        |
        +---- Retrieved External Context
        |
        v
      Model
```

Each source should have a separate token budget.

## 9.5 Context management rules

- Preserve recent conversational intent.
- Keep important user decisions.
- Remove repeated or irrelevant messages.
- Retain exact identifiers only when required.
- Avoid storing secrets in conversational memory.
- Track the token size of assembled context.
- Revalidate context after summarization.

---

# 10. Caching Strategies

Caching avoids recomputing or refetching results that can safely be reused.

## 10.1 Types of caching

| Cache             | Stores                    | Example                   |
| ----------------- | ------------------------- | ------------------------- |
| LLM cache         | Model responses           | Repeated prompts          |
| Embedding cache   | Text embeddings           | Repeated document chunks  |
| Retrieval cache   | Retrieved results         | Repeated search queries   |
| Application cache | Computed application data | User preferences          |
| Tool cache        | External tool results     | Public exchange-rate data |
| Semantic cache    | Similar-query responses   | Similar FAQ questions     |

## 10.2 LLM response caching

LangChain supports model caching through `langchain_core.globals`.

Example using an in-memory cache:

```python
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

set_llm_cache(InMemoryCache())
```

Subsequent identical cacheable model requests may reuse the stored response.

Important limitations:

- In-memory cache is lost when the process restarts.
- It is not automatically shared across workers.
- Cache behavior depends on the model integration and request representation.
- Different prompts or model configurations may produce different cache keys.
- It should not be assumed to be suitable for sensitive data.

For persistent or distributed caching, select an appropriate backend and verify the cache integration supported by the installed LangChain version.

## 10.3 Cache key design

A cache key should include every factor that can change the result.

Example:

```python
import hashlib
import json

def create_cache_key(
    query,
    model_name,
    prompt_version,
    tenant_id,
):
    payload = {
        "query": query,
        "model": model_name,
        "prompt_version": prompt_version,
        "tenant_id": tenant_id,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
    )

    return hashlib.sha256(
        serialized.encode()
    ).hexdigest()
```

Depending on the application, include:

- Model parameters.
- Tool configuration.
- User authorization scope.
- Retrieved document versions.
- Locale.
- Output schema version.
- Tenant identity.

Never allow one tenant's cached private result to be returned to another tenant.

## 10.4 Cache invalidation

Caching introduces a freshness problem.

Common strategies:

### TTL-based invalidation

```text
Cache Entry
    |
    v
TTL Expires
    |
    v
Entry Invalidated
```

### Version-based invalidation

Change the cache namespace when:

- Prompt version changes.
- Model configuration changes.
- Retrieval index changes.
- Business rules change.

### Event-based invalidation

Invalidate entries when underlying source data changes.

## 10.5 Cache hit ratio

\[
HitRatio=\frac{CacheHits}{CacheHits+CacheMisses}
\]

Example:

```text
Cache hits:   800
Cache misses: 200
```

\[
HitRatio=\frac{800}{1000}=80\%
\]

A high hit ratio is useful only if cached responses remain correct and fresh.

## 10.6 Semantic caching

Semantic caching uses embedding similarity to determine whether a previous request is sufficiently similar to the current request.

```text
Incoming Query
      |
      v
Generate Embedding
      |
      v
Search Semantic Cache
      |
      +---- Similar Enough ----> Cached Answer
      |
      +---- No Match ----------> LLM
```

Important risks:

- Similar wording can represent different intent.
- Different tenants may have different permissions.
- Cached answers can become stale.
- Similarity thresholds can produce false matches.
- User-specific context may invalidate reuse.

Use semantic caching primarily for well-defined, low-risk workloads with explicit scope and freshness rules.

## 10.7 When not to cache

Avoid caching when:

- Answers depend on rapidly changing data.
- User authorization changes frequently.
- Requests contain sensitive personal information.
- Results must always be newly generated.
- Tool actions cause external state changes.
- The cache cannot enforce correct tenant isolation.

---

# 11. Batch Processing and Concurrency

## 11.1 Why batching matters

Batching combines multiple independent inputs into fewer execution operations.

Useful for:

- Embedding document collections.
- Offline summarization.
- Dataset processing.
- Classification jobs.
- Bulk extraction.
- Evaluation pipelines.

## 11.2 Runnable batch

LangChain's Runnable interface supports batch execution.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "Summarize this text:\n{text}"
)

chain = prompt | model

inputs = [
    {"text": "Document one..."},
    {"text": "Document two..."},
    {"text": "Document three..."},
]

results = chain.batch(inputs)
```

The actual performance depends on the model integration and provider behavior. A batch call does not guarantee a single provider-side batch request.

## 11.3 Limit concurrency

Unbounded concurrency can overwhelm:

- Model provider rate limits.
- Database connection pools.
- Vector databases.
- Tool services.
- Application memory.

Use an explicit concurrency limit:

```python
results = chain.batch(
    inputs,
    config={
        "max_concurrency": 5,
    },
)
```

Choose the limit through load testing and provider quota analysis.

## 11.4 Batch versus parallel execution

| Batch                       | Parallel execution                        |
| --------------------------- | ----------------------------------------- |
| Processes multiple inputs   | Executes independent tasks simultaneously |
| May use provider batch APIs | May issue separate requests               |
| Useful for bulk workloads   | Useful for interactive workflows          |
| Often throughput-oriented   | Often latency-oriented                    |

They are related but not interchangeable.

## 11.5 Parallel Runnable composition

Independent tasks can be executed with `RunnableParallel`.

```python
from langchain_core.runnables import RunnableParallel

analysis_chain = RunnableParallel(
    summary=summary_chain,
    classification=classification_chain,
)

result = analysis_chain.invoke({
    "text": "The document content..."
})
```

Both branches receive the same input.

The output contains the results from both branches.

Use this only when the operations are genuinely independent.

---

# 12. Asynchronous Execution

## 12.1 Synchronous execution

```python
result = chain.invoke({
    "question": "What is LangChain?"
})
```

The current thread waits for the operation to finish.

## 12.2 Asynchronous execution

```python
result = await chain.ainvoke({
    "question": "What is LangChain?"
})
```

Asynchronous execution is especially useful for I/O-bound operations.

Examples:

- Model API requests.
- Vector database queries.
- HTTP calls.
- Database access.
- External tools.

## 12.3 Asynchronous batch

```python
results = await chain.abatch(
    inputs,
    config={
        "max_concurrency": 10,
    },
)
```

## 12.4 Asynchronous parallel operations

```python
import asyncio

async def process_request():
    documents, preferences = await asyncio.gather(
        retriever.ainvoke("distributed systems"),
        load_user_preferences(),
    )

    return {
        "documents": documents,
        "preferences": preferences,
    }
```

Both operations execute concurrently.

Important:

- `asyncio.gather` does not make CPU-bound work automatically faster.
- Every awaited operation should support asynchronous execution.
- One failed task can affect the combined operation.
- Add timeouts and cancellation policies.
- Avoid blocking the event loop with synchronous CPU-heavy work.

## 12.5 Async versus threads versus processes

| Execution method    | Best suited for                       |
| ------------------- | ------------------------------------- |
| Asyncio             | I/O-bound concurrency                 |
| Thread pool         | Blocking I/O and compatible libraries |
| Process pool        | CPU-intensive Python work             |
| Distributed workers | Large-scale independent jobs          |

Do not introduce process pools or distributed queues without a measured need.

---

# 13. Streaming Performance

## 13.1 Why streaming matters

Streaming delivers partial output before the complete model response is available.

Without streaming:

```text
Request
   |
   v
Wait for Complete Generation
   |
   v
Display Full Response
```

With streaming:

```text
Request
   |
   v
Model Generation
   |
   +---- Token 1 ----> Display
   |
   +---- Token 2 ----> Display
   |
   +---- Token 3 ----> Display
   |
   +---- Token N ----> Display
```

Streaming improves perceived responsiveness.

It does not necessarily reduce total generation time or token cost.

## 13.2 Stream model output

```python
for chunk in model.stream(
    "Explain database indexing."
):
    print(chunk.content, end="", flush=True)
```

## 13.3 Async streaming

```python
async for chunk in model.astream(
    "Explain database indexing."
):
    print(chunk.content, end="", flush=True)
```

## 13.4 Stream a Runnable

```python
async for chunk in chain.astream({
    "question": "Explain vector databases."
}):
    print(chunk)
```

## 13.5 Streaming considerations

- Use an appropriate transport such as Server-Sent Events or WebSockets.
- Handle client disconnects.
- Propagate cancellation.
- Avoid buffering the entire response unnecessarily.
- Separate token chunks from structured events.
- Handle tool-call events correctly.
- Avoid exposing intermediate sensitive reasoning or internal data.
- Measure first-token latency separately from completion latency.

---

# 14. RAG Performance Optimization

RAG performance depends on multiple stages.

```text
User Query
    |
    v
Query Processing
    |
    v
Embedding
    |
    v
Vector Search
    |
    v
Filtering / Reranking
    |
    v
Context Assembly
    |
    v
LLM Generation
    |
    v
Response
```

## 14.1 Retrieval latency

\[
T_{RAG}=
T_{queryEmbedding}+
T_{search}+
T_{reranking}+
T_{context}+
T_{generation}
\]

Profile each stage independently.

## 14.2 Optimize top-k

A large `k` returns more documents.

Potential consequences:

- More context tokens.
- Higher prompt processing cost.
- Increased retrieval latency.
- More irrelevant information.

A smaller `k` can reduce cost but may lower recall.

Example:

```python
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 4,
    }
)
```

The optimal value depends on document structure and evaluation results.

## 14.3 Metadata filtering

Filter documents before sending them to the model.

Example:

```python
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 5,
        "filter": {
            "category": "engineering",
        },
    }
)
```

Filter syntax varies by vector store.

In multi-tenant systems, tenant and authorization filters must be enforced using trusted server-side identity, not user-controlled metadata.

## 14.4 Reranking

Reranking improves the ordering of retrieved documents.

```text
Initial Retrieval
       |
       v
Top 30 Documents
       |
       v
Reranker
       |
       v
Top 5 Documents
       |
       v
LLM Context
```

Reranking adds latency and potentially cost.

Use it when the quality improvement justifies the additional processing.

## 14.5 Context compression

Context compression removes irrelevant information before generation.

Possible methods:

- Metadata filtering.
- Sentence extraction.
- Redundancy removal.
- Query-focused document extraction.
- Summarization.
- Contextual compression retrievers.

The goal is to preserve evidence needed to answer the query while reducing irrelevant tokens.

## 14.6 Optimize document chunking

Chunking affects:

- Retrieval recall.
- Retrieval precision.
- Embedding volume.
- Storage cost.
- Context size.

Large chunks may contain irrelevant content.

Small chunks may lose necessary context.

Evaluate:

- Chunk size.
- Chunk overlap.
- Document structure.
- Retrieval metrics.
- Final answer quality.

Do not choose chunk size solely from a conventional default.

## 14.7 Avoid unnecessary retrieval

Not every user request requires RAG.

Example:

```text
User Query
    |
    v
Request Classification
    |
    +---- General Question ----> Direct Model
    |
    +---- Knowledge Question --> Retriever + Model
    |
    +---- Transaction ---------> Authorized Tool
```

This avoids unnecessary embedding and vector database operations.

---

# 15. Vector Search Optimization

## 15.1 Vector index selection

Vector databases commonly support approximate nearest-neighbor algorithms.

Examples:

- HNSW.
- IVF.
- Product quantization.
- Disk-based approximate indexes.

Trade-offs include:

| Property    | Consideration                         |
| ----------- | ------------------------------------- |
| Recall      | How many relevant neighbors are found |
| Latency     | Search time                           |
| Memory      | Index memory requirements             |
| Build time  | Index construction cost               |
| Update cost | Cost of inserts and deletes           |

## 15.2 Approximate versus exact search

Exact nearest-neighbor search evaluates all eligible vectors.

Approximate nearest-neighbor search uses an index to reduce search work.

Approximate search usually trades some recall for speed and resource efficiency.

The right choice depends on dataset size and retrieval quality requirements.

## 15.3 Optimize metadata filters

Poorly designed filters can reduce index efficiency.

Consider:

- Indexing frequently filtered fields.
- Tenant partitioning.
- Collection design.
- Filter selectivity.
- Database-specific query plans.

## 15.4 Vector database performance metrics

Measure:

- Query latency.
- Recall@k.
- Precision@k.
- Index build time.
- Index memory.
- Insert throughput.
- Update throughput.
- Storage consumption.

A fast retrieval result is not useful if relevant documents are consistently missing.

---

# 16. Agent Performance Optimization

Agents can be expensive because they may perform multiple reasoning and tool-execution cycles.

## 16.1 Agent execution cost

For an agent with \(n\) model calls:

\[
C_{agent}=
\sum_{i=1}^{n}C_{model_i}
+
\sum_{j=1}^{m}C_{tool_j}
+
C_{infrastructure}
\]

The total cost includes model calls, external services, and infrastructure.

## 16.2 Reduce unnecessary agent iterations

Common sources of excessive iterations:

- Poor tool descriptions.
- Overlapping tools.
- Missing tool outputs.
- Ambiguous system instructions.
- Repeated planning.
- Failed tool calls.
- Lack of termination criteria.

Improve the agent by:

1. Simplifying tool interfaces.
2. Providing clear tool descriptions.
3. Setting iteration limits.
4. Returning concise tool results.
5. Using deterministic steps where possible.
6. Validating completion conditions.
7. Avoiding unnecessary agent delegation.

## 16.3 Use deterministic workflows where appropriate

An agent is not always the best solution.

For a predictable workflow:

```text
Validate Input
     |
     v
Fetch Customer
     |
     v
Check Eligibility
     |
     v
Calculate Result
     |
     v
Return Response
```

A deterministic workflow may be faster, cheaper, and easier to test than an agent that decides every step dynamically.

Use agentic behavior when dynamic decisions provide meaningful value.

## 16.4 Limit agent execution

For a LangChain v1 agent, middleware can enforce execution policies.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware

agent = create_agent(
    model=model,
    tools=tools,
    middleware=[
        ModelCallLimitMiddleware(
            run_limit=8,
            exit_behavior="end",
        ),
    ],
)
```

Check the installed LangChain version for the exact middleware API and supported options.

A model-call limit is a safety boundary, not a substitute for good agent design.

## 16.5 Reduce tool output

Avoid returning entire database records or large API responses.

Poor tool output:

```json
{
  "customer": {
    "id": "123",
    "name": "Example",
    "address": "...",
    "internal_metadata": "...",
    "audit_history": "...",
    "full_transactions": ["..."]
  }
}
```

Improved tool output:

```json
{
  "customer_id": "123",
  "status": "active",
  "eligible": true
}
```

Return only information required for the next reasoning step.

## 16.6 Parallelize independent tool operations

If two tools do not depend on each other's outputs, they may execute concurrently.

```text
                  Agent
                    |
          +---------+---------+
          |                   |
          v                   v
     Customer API        Inventory API
          |                   |
          +---------+---------+
                    |
                    v
              Combine Results
```

Do not parallelize dependent or conflicting operations.

For example, an inventory update should not execute before the authorization and availability checks complete.

---

# 17. Tool Execution Optimization

## 17.1 Tool latency

Tool calls often include:

- Network overhead.
- Authentication.
- API processing.
- Database queries.
- Response serialization.

Measure each tool independently.

## 17.2 Tool timeout

Set an explicit timeout for external services.

```python
import asyncio

async def call_tool_safely(tool_call):
    return await asyncio.wait_for(
        tool_call,
        timeout=5,
    )
```

This example applies to an awaitable operation.

Timeouts should reflect the service's expected latency and the overall request deadline.

## 17.3 Retry with exponential backoff

A transient error may be resolved by retrying.

A simplified backoff formula:

\[
Delay_n=\min(Delay_{max},Delay_{base}\times2^n)
\]

Add random jitter to reduce synchronized retry traffic.

Retry only when:

- The error is transient.
- The operation is safe to retry.
- The overall deadline permits another attempt.

For non-idempotent operations, use idempotency keys or another deduplication mechanism.

## 17.4 Circuit breaker

A circuit breaker prevents repeated calls to an unhealthy service.

States:

```text
CLOSED
  |
  | Failures exceed threshold
  v
OPEN
  |
  | Recovery interval
  v
HALF-OPEN
  |
  +---- Success ----> CLOSED
  |
  +---- Failure ----> OPEN
```

Benefits:

- Prevents cascading failures.
- Reduces wasted latency.
- Protects downstream services.
- Enables controlled recovery.

## 17.5 Tool result caching

Cache safe, reusable tool results.

Examples:

- Public documentation.
- Product catalog metadata.
- Static configuration.
- Public reference information.

Avoid caching transactional results without a clear consistency policy.

---

# 18. Memory and State Optimization

## 18.1 State growth

Agent state can grow over time due to:

- Message history.
- Tool outputs.
- Retrieved documents.
- Intermediate results.
- Workflow metadata.

Large state increases persistence, serialization, and model-context costs.

## 18.2 Keep state minimal

Store only information required by future workflow steps.

Poor state:

```python
state = {
    "all_raw_api_responses": [],
    "all_documents": [],
    "all_debug_logs": [],
    "all_intermediate_prompts": [],
}
```

Better state:

```python
state = {
    "user_id": "user-123",
    "query": "Current request",
    "relevant_context": [],
    "result": None,
}
```

## 18.3 Separate different types of memory

| Storage              | Purpose                              |
| -------------------- | ------------------------------------ |
| Checkpoint state     | Resume workflow execution            |
| Conversation history | Preserve interaction context         |
| Long-term memory     | Store reusable information           |
| Application database | Store authoritative business records |
| Cache                | Reuse temporary computed results     |

Do not use agent memory as the authoritative source of transactional or regulated business data.

## 18.4 Avoid unnecessary checkpoint writes

Checkpointing supports durable execution but can add persistence overhead.

Optimize by:

- Keeping state compact.
- Avoiding repeated large payloads.
- Using appropriate checkpoint frequency.
- Separating large files from graph state.
- Storing references instead of full binary objects.

Checkpoint behavior is framework and deployment dependent. Do not disable persistence where recovery and durability are required.

---

# 19. Embedding Performance Optimization

## 19.1 Embedding workload

Embedding operations are common in:

- Document ingestion.
- RAG query processing.
- Semantic search.
- Clustering.
- Semantic caching.

Embedding cost depends on input volume, provider pricing, batching, and caching.

## 19.2 Batch embeddings

Instead of embedding each chunk independently, use the integration's batch embedding support where available.

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectors = embeddings.embed_documents([
    "Document chunk one",
    "Document chunk two",
    "Document chunk three",
])
```

Batching may improve throughput and reduce per-request overhead.

Provider limits still apply.

## 19.3 Embedding cache

Cache embeddings for unchanged text.

A cache key can include:

```text
Hash(
    Normalized Text
    + Embedding Model
    + Model Version
    + Preprocessing Version
)
```

Do not reuse an embedding after changing the embedding model or preprocessing pipeline.

## 19.4 Incremental indexing

Avoid rebuilding an entire vector index when only a small number of documents change.

Use:

- Content hashes.
- Document versioning.
- Incremental updates.
- Deletion tracking.
- Idempotent ingestion jobs.

## 19.5 Reduce embedding volume

Potential techniques:

- Remove duplicate documents.
- Exclude irrelevant fields.
- Normalize source content.
- Avoid unnecessary overlap.
- Reuse embeddings for unchanged content.
- Apply source-specific ingestion policies.

---

# 20. Database and Infrastructure Optimization

## 20.1 Connection pooling

Creating a new database connection for every operation introduces overhead.

Use connection pools where supported.

Benefits:

- Reuse connections.
- Reduce connection establishment time.
- Control database connection counts.
- Improve throughput under concurrent load.

## 20.2 Database query optimization

Common techniques:

- Add appropriate indexes.
- Select only required columns.
- Use pagination.
- Avoid N+1 queries.
- Use prepared statements.
- Analyze query plans.
- Limit unnecessary joins.
- Optimize connection pool sizing.

## 20.3 Redis optimization

Redis can support:

- Application caching.
- Rate limiting.
- Temporary state.
- Queue coordination.
- Distributed locks when correctly designed.

Important considerations:

- Key expiration.
- Memory limits.
- Eviction policies.
- Network latency.
- Serialization overhead.
- Hot keys.
- Tenant-aware key namespaces.

## 20.4 Infrastructure sizing

Monitor:

- CPU utilization.
- Memory utilization.
- Network throughput.
- Database connections.
- Queue depth.
- Worker saturation.
- Container restarts.
- Storage utilization.

Scaling application workers will not necessarily improve performance if the model provider is already the bottleneck.

## 20.5 Horizontal scaling

Horizontal scaling adds more application instances.

```text
              Load Balancer
                    |
          +---------+---------+
          |         |         |
          v         v         v
        API 1     API 2     API 3
          |         |         |
          +---------+---------+
                    |
             Shared Services
```

Consider:

- Stateless API design.
- Shared persistence.
- Distributed cache.
- Request correlation.
- Tenant isolation.
- Rate limiting.
- Worker concurrency.

---

# 21. Cost Engineering

## 21.1 Understand total application cost

LLM application cost is broader than model API pricing.

\[
C_{total}=
C_{models}+
C_{embeddings}+
C_{vectorDB}+
C_{database}+
C_{compute}+
C_{network}+
C_{observability}+
C_{other}
\]

The exact cost structure depends on deployment and provider choices.

## 21.2 Model token cost

For a model with separate input and output pricing:

\[
C_{model}=
\frac{T_{input}}{1,000,000}P_{input}
+
\frac{T_{output}}{1,000,000}P_{output}
\]

Where:

- \(T_{input}\): Input token count.
- \(T_{output}\): Output token count.
- \(P_{input}\): Price per million input tokens.
- \(P_{output}\): Price per million output tokens.

Use the provider's current pricing and account for cached-token pricing or other billing categories when applicable.

## 21.3 Example cost calculation

Assume:

```text
Input tokens:       2,000
Output tokens:        500
Input price:       $2 / 1M tokens
Output price:     $10 / 1M tokens
```

Input cost:

\[
C_{input}=\frac{2000}{1000000}\times2
\]

\[
C_{input}=\$0.004
\]

Output cost:

\[
C_{output}=\frac{500}{1000000}\times10
\]

\[
C_{output}=\$0.005
\]

Total:

\[
C_{request}=0.004+0.005=\$0.009
\]

At 100,000 requests:

\[
C_{total}=100000\times0.009=\$900
\]

This is an illustrative calculation, not a current provider quote.

## 21.4 Cost per successful task

A useful metric is cost per successful task, not simply cost per request.

\[
C_{successfulTask}=
\frac{TotalCost}{SuccessfulTasks}
\]

Example:

```text
Total cost:       $1,000
Successful tasks: 8,000
```

\[
C_{successfulTask}=\frac{1000}{8000}=\$0.125
\]

If a cheaper architecture increases failures, its cost per successful task may be worse.

## 21.5 Cost optimization techniques

| Technique                       | Expected benefit              |
| ------------------------------- | ----------------------------- |
| Smaller models for simple tasks | Lower inference cost          |
| Model routing                   | Match cost to complexity      |
| Prompt reduction                | Fewer input tokens            |
| Output limits                   | Control generation volume     |
| Caching                         | Avoid repeated work           |
| Retrieval filtering             | Reduce context size           |
| Embedding reuse                 | Reduce embedding calls        |
| Batching                        | Improve processing efficiency |
| Fewer agent iterations          | Reduce model calls            |
| Tool output compression         | Reduce prompt tokens          |
| Autoscaling                     | Reduce idle compute           |
| Budget limits                   | Control spending              |

## 21.6 Cost allocation

Track costs by:

- Application.
- Environment.
- Tenant.
- User or department.
- Model.
- Workflow.
- Feature.
- Request type.

Use trusted identifiers and avoid logging sensitive content merely to support cost reporting.

## 21.7 Budget enforcement

Define:

- Per-request token budgets.
- Per-user usage limits.
- Per-tenant spending limits.
- Daily and monthly budgets.
- Maximum agent iterations.
- Maximum tool calls.
- Maximum execution duration.

When a budget is exhausted, return a controlled response or use an approved fallback.

Do not silently bypass budget controls.

---

# 22. Observability and Performance Profiling

## 22.1 Why observability matters

Without observability, it is difficult to determine whether a slowdown originates from:

- Model inference.
- Retrieval.
- Tool execution.
- Network calls.
- Database queries.
- Queue delays.
- Excessive orchestration.

LangSmith supports tracing, evaluation, and monitoring for LangChain and LangGraph applications.

## 22.2 Enable LangSmith tracing

Example environment configuration:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_api_key
LANGSMITH_PROJECT=langchain-performance
```

Keep credentials in environment variables or a secrets manager.

Review data handling and trace retention requirements before enabling production tracing.

## 22.3 Trace a complete request

A useful trace structure:

```text
Application Request
    |
    +---- Authentication
    |
    +---- Query Embedding
    |
    +---- Vector Retrieval
    |
    +---- Prompt Construction
    |
    +---- LLM Invocation
    |
    +---- Tool Execution
    |
    +---- Output Validation
    |
    +---- Response
```

Measure the duration and resource consumption of each component.

## 22.4 Important trace fields

Record useful metadata such as:

```text
request_id
tenant_id
environment
model_name
prompt_version
workflow_version
retrieval_count
input_tokens
output_tokens
tool_count
retry_count
latency_ms
estimated_cost
```

Do not place API keys, credentials, or unnecessary personal data in trace metadata.

## 22.5 LangSmith evaluation

Performance improvements must be evaluated against quality.

Evaluate:

- Correctness.
- Retrieval relevance.
- Groundedness.
- Tool selection.
- Task completion.
- Output structure.
- Safety behavior.

A lower-cost model should not be deployed merely because its token price is lower.

## 22.6 Observability overhead

Tracing can introduce additional work.

To reduce unnecessary overhead:

- Use supported SDKs.
- Avoid synchronous manual trace submission in request-critical paths.
- Apply appropriate sampling.
- Avoid excessively large trace payloads.
- Configure retention according to requirements.
- Keep sensitive data redacted.

LangSmith's SDKs include batching and background trace-sending optimizations; synchronous manual trace submission can affect application performance. See the [LangSmith tracing API documentation](https://docs.langchain.com/langsmith/trace-with-api).

---

# 23. Benchmarking and Load Testing

## 23.1 Why benchmark?

A benchmark provides a measurable baseline before optimization.

Measure:

- P50 latency.
- P95 latency.
- P99 latency.
- Throughput.
- Error rate.
- Cost per request.
- Tokens per request.
- Quality score.
- Resource utilization.

## 23.2 Benchmark methodology

1. Define a representative dataset.
2. Fix model and prompt versions.
3. Record the baseline.
4. Run tests under controlled conditions.
5. Change one major variable.
6. Compare latency, cost, and quality.
7. Repeat under different load levels.
8. Record the results.

## 23.3 Load testing levels

| Test        | Objective                         |
| ----------- | --------------------------------- |
| Smoke test  | Confirm basic functionality       |
| Load test   | Validate expected traffic         |
| Stress test | Find capacity limits              |
| Spike test  | Evaluate sudden traffic increases |
| Soak test   | Detect long-running degradation   |

## 23.4 Benchmark example

```python
import time
import statistics

def benchmark(chain, inputs):
    durations = []

    for item in inputs:
        start = time.perf_counter()

        chain.invoke(item)

        elapsed = time.perf_counter() - start
        durations.append(elapsed)

    durations.sort()

    return {
        "count": len(durations),
        "average_seconds": statistics.mean(durations),
        "p50_seconds": statistics.median(durations),
        "p95_seconds": durations[
            int(len(durations) * 0.95) - 1
        ],
        "max_seconds": max(durations),
    }
```

This is a simple sequential benchmark.

It does not measure production concurrency, distributed behavior, provider rate limits, or realistic traffic arrival patterns. Use a dedicated load-testing tool for those scenarios.

## 23.5 Avoid misleading benchmarks

Do not compare architectures using:

- Different datasets.
- Different model versions.
- Different output requirements.
- Different retrieval indexes.
- Uncontrolled provider load.
- Different concurrency levels.
- Different evaluation criteria.

A valid comparison requires controlled conditions.

---

# 24. Production Optimization Patterns

## 24.1 Fast-path and slow-path architecture

Separate simple requests from complex requests.

```text
             Incoming Request
                    |
                    v
                Classifier
                    |
          +---------+---------+
          |                   |
          v                   v
       Fast Path           Slow Path
          |                   |
    Small Model          Agent Workflow
          |                   |
          |              Retrieval
          |              Tool Calls
          |              Validation
          |                   |
          +---------+---------+
                    |
                    v
                 Response
```

Use the fast path for requests that do not require complex orchestration.

## 24.2 Cache-aside pattern

```text
Request
   |
   v
Cache Lookup
   |
   +---- Hit ----> Return Cached Value
   |
   +---- Miss ---> Compute Result
                         |
                         v
                    Update Cache
                         |
                         v
                       Return
```

Use this pattern for safe, reusable results.

## 24.3 Bulkhead pattern

Isolate workloads so that one failing dependency does not consume all available resources.

Example:

```text
Application
    |
    +---- Model Worker Pool
    |
    +---- Retrieval Worker Pool
    |
    +---- Tool Worker Pool
```

Each pool has independent concurrency limits.

## 24.4 Deadline propagation

Set an overall request deadline.

```text
Total Request Budget: 10 seconds

Retrieval:       1 second
Model:           6 seconds
Tool calls:      2 seconds
Finalization:    1 second
```

Each downstream operation should receive a timeout derived from the remaining request budget.

Do not allow retries to exceed the total deadline.

## 24.5 Graceful degradation

When a dependency is unavailable, provide a controlled alternative.

Examples:

- Return cached public information.
- Use an approved fallback model.
- Skip a nonessential enrichment step.
- Return partial results with clear limitations.
- Queue a noninteractive operation for later processing.

Never degrade authorization or safety checks to maintain availability.

## 24.6 Quality-aware optimization

Every performance change should have a quality acceptance threshold.

Example:

```text
Candidate Architecture
        |
        v
Performance Benchmark
        |
        v
Quality Evaluation
        |
        +---- Quality Pass ----> Canary
        |
        +---- Quality Fail ----> Reject
```

A fast architecture that fails the task is not an optimization.

---

# 25. Common Performance Anti-Patterns

## 25.1 Using the largest model for every task

Problem:

- Unnecessary inference cost.
- Higher latency.
- Lower throughput under constrained quotas.

Solution:

Use evaluated model routing.

## 25.2 Sending the complete conversation history

Problem:

- Increasing token usage.
- Larger prompts.
- Higher inference latency.

Solution:

Use bounded history, summaries, and relevant memory retrieval.

## 25.3 Retrieving too many documents

Problem:

- Large context.
- Retrieval noise.
- Higher model cost.

Solution:

Tune top-k, metadata filtering, and reranking using evaluation data.

## 25.4 Unbounded concurrency

Problem:

- Rate-limit errors.
- Queue growth.
- Database saturation.
- Resource exhaustion.

Solution:

Apply concurrency limits and load testing.

## 25.5 Retrying every failure

Problem:

- Retry storms.
- Duplicate actions.
- Higher costs.
- Longer request duration.

Solution:

Retry only transient errors and enforce idempotency.

## 25.6 Excessive agent reasoning loops

Problem:

- Repeated model calls.
- Increased token consumption.
- Unpredictable execution time.

Solution:

Use clear tool descriptions, iteration limits, and deterministic workflows.

## 25.7 Caching without authorization scope

Problem:

- Cross-user or cross-tenant data exposure.
- Incorrect results.
- Privacy violations.

Solution:

Include trusted authorization context in cache design and enforce access checks before returning cached content.

## 25.8 Optimizing latency without measuring quality

Problem:

- Faster but less accurate results.
- Missing retrieval evidence.
- Incorrect structured outputs.

Solution:

Use quality evaluations and regression tests.

## 25.9 Measuring only average latency

Problem:

- Hides slow outliers.
- Misses tail latency degradation.

Solution:

Track P50, P95, and P99.

## 25.10 Logging complete prompts and outputs indiscriminately

Problem:

- Sensitive data exposure.
- Higher observability storage costs.
- Larger telemetry payloads.

Solution:

Use redaction, selective capture, access controls, and retention policies.

---

# 26. Enterprise Performance Architecture

## 26.1 Reference architecture

```text
                       CLIENTS
                          |
                          v
                    API GATEWAY
                          |
                          v
                AUTHENTICATION / QUOTAS
                          |
                          v
                  REQUEST CLASSIFIER
                          |
              +-----------+-----------+
              |                       |
              v                       v
         FAST WORKFLOW          COMPLEX WORKFLOW
              |                       |
              v                       v
         MODEL ROUTER            LANGGRAPH
              |                       |
              |              +--------+--------+
              |              |        |        |
              |              v        v        v
              |           RETRIEVAL  TOOLS   MEMORY
              |              |        |        |
              +--------------+--------+--------+
                             |
                             v
                       MODEL GATEWAY
                             |
                 +-----------+-----------+
                 |           |           |
                 v           v           v
              MODEL A     MODEL B     MODEL C
                 |           |           |
                 +-----------+-----------+
                             |
                             v
                     OUTPUT VALIDATION
                             |
                             v
                         RESPONSE

     -------------------------------------------------
     Shared platform services:
     - Redis / application cache
     - PostgreSQL / checkpoint persistence
     - Vector database
     - Object storage
     - Queue and worker infrastructure
     - Secrets management
     - LangSmith / OpenTelemetry
     - Cost and usage monitoring
     -------------------------------------------------
```

## 26.2 Key architecture principles

- Separate request handling from long-running execution.
- Use a model gateway for centralized routing and policy.
- Isolate workloads with concurrency limits.
- Keep state and context bounded.
- Use distributed caching where appropriate.
- Track model and tool costs.
- Apply tenant-aware access controls.
- Make expensive operations observable.
- Support controlled fallback behavior.

## 26.3 Optimization ownership

| Layer         | Main responsibility                    |
| ------------- | -------------------------------------- |
| API           | Request validation and deadlines       |
| Orchestration | Avoid unnecessary execution            |
| Model gateway | Model routing and quotas               |
| Retrieval     | Relevance and query efficiency         |
| Cache         | Safe reuse of results                  |
| Tools         | Fast and bounded external operations   |
| Database      | Query and connection optimization      |
| Observability | Detect regressions                     |
| FinOps        | Cost allocation and budget enforcement |

---

# 27. Optimization Workflow

Use a repeatable engineering process.

## Phase 1: Establish a baseline

Record:

- Latency percentiles.
- Token usage.
- Model-call count.
- Tool-call count.
- Retrieval latency.
- Cost per successful task.
- Quality scores.

## Phase 2: Identify bottlenecks

Classify the bottleneck:

```text
Slow Application
      |
      v
Profile Execution
      |
      +---- Model Bound
      |
      +---- Retrieval Bound
      |
      +---- Tool Bound
      |
      +---- Database Bound
      |
      +---- Queue Bound
      |
      +---- CPU / Memory Bound
```

## Phase 3: Prioritize changes

A practical prioritization model:

\[
Priority=
\frac{ExpectedImpact\timesConfidence}
{ImplementationCost}
\]

Use this as an engineering heuristic, not an exact scientific metric.

## Phase 4: Implement one change

Examples:

- Reduce retrieval top-k.
- Add caching.
- Replace an unnecessary model call.
- Add concurrency limits.
- Compress tool results.
- Introduce model routing.

## Phase 5: Evaluate

Compare:

```text
Before:
Latency = 3.2 seconds
Cost = $0.020
Quality = 0.91

After:
Latency = 1.8 seconds
Cost = $0.011
Quality = 0.90
```

These are illustrative values.

Define acceptable quality degradation before running the experiment.

## Phase 6: Roll out safely

- Run regression tests.
- Deploy to staging.
- Perform load tests.
- Use canary traffic.
- Monitor quality and latency.
- Roll back if SLOs or quality thresholds fail.

---

# 28. Practical Implementation

This section combines several optimization techniques into a small LangChain application.

## 28.1 Install dependencies

```bash
pip install -U langchain langchain-openai python-dotenv
```

Pin tested versions in the production dependency lockfile.

## 28.2 Environment configuration

```env
OPENAI_API_KEY=your_api_key

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=performance-optimization
```

Use a secrets manager for production credentials.

## 28.3 Optimized basic chain

```python
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0,
    max_tokens=500,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question accurately and concisely. "
        "Do not include irrelevant information."
    ),
    (
        "human",
        "{question}"
    ),
])

chain = prompt | model


def answer_question(question: str):
    return chain.invoke({
        "question": question,
    })


if __name__ == "__main__":
    response = answer_question(
        "What is LangChain?"
    )

    print(response.content)
```

This demonstrates a concise prompt and a bounded output configuration. It is not a complete production service.

## 28.4 Add caching

```python
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

set_llm_cache(InMemoryCache())
```

For a multi-worker production system, use a shared cache backend with correct expiration, tenant isolation, and invalidation policies.

## 28.5 Add asynchronous execution

```python
import asyncio

async def main():
    response = await chain.ainvoke({
        "question": "Explain asynchronous programming."
    })

    print(response.content)


if __name__ == "__main__":
    asyncio.run(main())
```

## 28.6 Add batch execution

```python
questions = [
    {"question": "What is LangChain?"},
    {"question": "What is LangGraph?"},
    {"question": "What is LangSmith?"},
]

responses = chain.batch(
    questions,
    config={
        "max_concurrency": 3,
    },
)

for response in responses:
    print(response.content)
```

## 28.7 Add execution timing

```python
import time

def invoke_with_metrics(question: str):
    start = time.perf_counter()

    response = chain.invoke({
        "question": question,
    })

    duration = time.perf_counter() - start

    print({
        "latency_seconds": round(duration, 3),
        "response_characters": len(response.content),
    })

    return response
```

In production, capture provider-reported token usage where available and send metrics to your monitoring system.

## 28.8 Production implementation considerations

Before production deployment, add:

- Request validation.
- Authentication and authorization.
- Timeouts.
- Rate limiting.
- Provider error handling.
- Retry policies with jitter.
- Request cancellation.
- Structured logging.
- Distributed tracing.
- Usage and cost accounting.
- Quality evaluation.
- Secret management.
- Dependency version pinning.
- Load testing.

---

# 29. Interview Questions and Answers

## Beginner

### 1. What is performance optimization in LangChain?

It is the process of improving latency, throughput, token efficiency, and resource utilization while preserving application quality and reliability.

### 2. What are the main sources of latency?

Model inference, network communication, retrieval, embeddings, external tool execution, database queries, and orchestration overhead.

### 3. What is TTFT?

Time to First Token measures the time from request initiation until the first generated token is received.

### 4. What is token optimization?

Reducing unnecessary input and output tokens to lower cost, improve prompt processing efficiency, and reduce context pressure.

### 5. What is caching?

Caching stores reusable results to avoid repeating expensive operations.

### 6. What is batching?

Batching processes multiple independent inputs together to improve processing efficiency and throughput.

### 7. Does streaming reduce total generation time?

Not necessarily. It generally improves perceived responsiveness by delivering partial output earlier.

## Intermediate

### 8. What is the difference between latency and throughput?

Latency measures the time taken by an individual request. Throughput measures the number of requests completed per unit of time.

### 9. Why is asynchronous execution useful?

It allows an application to handle multiple I/O-bound operations without blocking a thread while waiting for each external operation.

### 10. What is semantic caching?

Semantic caching reuses a previous result when a new query is sufficiently similar according to an embedding-based similarity measure.

### 11. What is model routing?

Model routing selects a model based on task complexity, cost, latency, capabilities, or policy requirements.

### 12. How do you optimize RAG latency?

Measure the complete pipeline, tune embeddings and vector search, filter irrelevant documents, optimize reranking, reduce context size, and select an appropriate generation model.

### 13. What is tail latency?

Tail latency describes the slowest portion of request execution, often measured using P95 and P99 percentiles.

### 14. What is the difference between batch and parallel execution?

Batching processes multiple inputs as a group. Parallel execution runs independent operations simultaneously. Some implementations can combine both approaches.

### 15. Why is unbounded concurrency dangerous?

It can exhaust provider quotas, database connections, worker capacity, and memory, causing timeouts and cascading failures.

## Advanced

### 16. How do you optimize an expensive agent?

Profile each model and tool call, reduce unnecessary iterations, simplify tool interfaces, limit tool output, parallelize independent tasks, and use deterministic workflows where possible.

### 17. How do you prevent cache leakage between tenants?

Include trusted tenant and authorization scope in cache identity, enforce access checks, isolate namespaces, and avoid using user-controlled tenant identifiers.

### 18. What is cost per successful task?

It is total application cost divided by the number of successfully completed tasks. It captures the relationship between cost and outcome quality.

### 19. Why might a smaller model increase total cost?

It may produce more failures, require additional retries, invoke more tools, or need a larger model to correct its output.

### 20. How do you benchmark two model configurations fairly?

Use the same dataset, prompts, output requirements, concurrency conditions, and evaluation metrics. Compare cost, latency, and quality together.

### 21. How do you control LLM spending?

Use per-request token limits, model routing, budgets, rate limits, caching, usage tracking, and alerts.

### 22. How do retries affect cost?

Retries increase the number of provider requests and can multiply cost. Retry only appropriate transient failures and enforce an overall deadline.

### 23. What is a circuit breaker?

A resilience pattern that temporarily stops requests to an unhealthy dependency to prevent cascading failures.

### 24. How would you reduce P99 latency?

Analyze slow traces, identify high-variance dependencies, bound queueing, control concurrency, use deadlines, improve connection reuse, and isolate slow workloads.

### 25. How do you optimize a production RAG application without reducing accuracy?

Use retrieval and answer-quality evaluations, tune chunking and top-k, filter irrelevant documents, rerank when useful, and compare every optimization against a baseline.

## Expert

### 26. How would you design a cost-aware model router?

Build a routing policy using task classification, model capability, sensitivity, latency objectives, provider health, and cost. Evaluate routing decisions against a representative dataset and enforce fallback and budget policies.

### 27. How do you avoid retry storms?

Use exponential backoff with jitter, bounded retries, circuit breakers, rate limits, concurrency controls, and request deadlines.

### 28. How do you optimize a multi-agent architecture?

Reduce unnecessary agent boundaries, limit delegation, keep shared state compact, execute independent work concurrently, and use deterministic orchestration for predictable steps.

### 29. How do you optimize long-running conversational agents?

Use bounded history, summarization, relevant memory retrieval, compact checkpoint state, context budgets, and prompt caching where supported.

### 30. What is the most important performance optimization principle?

Measure the complete system, identify the actual bottleneck, make controlled changes, and verify both quality and resource improvements.

---

# 30. Advanced Exercises

## Exercise 1: LLM latency profiling

Build a LangChain application that measures:

- Prompt preparation time.
- Model invocation time.
- Total request latency.
- P50, P95, and P99.

Compare two models using the same dataset.

## Exercise 2: Token optimization

Create two prompt versions:

- Original prompt.
- Optimized prompt.

Measure:

- Input tokens.
- Output tokens.
- Latency.
- Accuracy.
- Cost per successful task.

Determine whether the shorter prompt preserves quality.

## Exercise 3: Distributed caching

Implement a cache using Redis.

Requirements:

- Stable cache keys.
- TTL.
- Cache hit/miss metrics.
- Model and prompt versioning.
- Tenant isolation.
- Invalidation strategy.

## Exercise 4: Semantic caching

Build a semantic cache for an FAQ application.

Evaluate:

- Similarity thresholds.
- False cache hits.
- Cache hit ratio.
- Answer freshness.
- Cost reduction.
- Quality degradation.

## Exercise 5: Model router

Build a router that selects between:

- Small model.
- Medium model.
- Advanced model.

Evaluate the routing policy against a single-model baseline.

## Exercise 6: RAG optimization

Benchmark multiple configurations:

```text
Chunk size:
256, 512, 1024

Top-k:
3, 5, 10

Reranking:
Enabled / Disabled
```

Measure:

- Retrieval latency.
- Recall@k.
- Precision@k.
- Context tokens.
- Answer quality.
- Cost per answer.

## Exercise 7: Agent optimization

Build an agent with multiple tools.

Measure:

- Number of model calls.
- Number of tool calls.
- Total execution time.
- Total tokens.
- Cost per successful task.

Then reduce unnecessary iterations.

## Exercise 8: Load testing

Simulate:

```text
10 concurrent requests
25 concurrent requests
50 concurrent requests
100 concurrent requests
```

Measure:

- Throughput.
- P50 latency.
- P95 latency.
- P99 latency.
- Error rate.
- Provider throttling.
- Resource utilization.

## Exercise 9: Cost dashboard

Build a dashboard containing:

```text
Total Requests
Successful Tasks
Input Tokens
Output Tokens
Model Cost
Embedding Cost
Cache Hit Ratio
Average Latency
P95 Latency
Cost Per Successful Task
```

## Exercise 10: Production optimization challenge

Build a production-style RAG agent with:

- Model routing.
- Redis caching.
- Vector retrieval.
- Async execution.
- Streaming.
- Agent iteration limits.
- Tool timeouts.
- Retry and circuit breaker policies.
- LangSmith tracing.
- Cost tracking.
- Quality evaluation.

Demonstrate measurable improvements against an unoptimized baseline.

---

# 31. Performance Optimization Checklist

## Architecture

- [ ] Separate deterministic workflows from agentic workflows.
- [ ] Identify the critical execution path.
- [ ] Avoid unnecessary orchestration.
- [ ] Use independent worker pools where appropriate.
- [ ] Define request deadlines.

## Models

- [ ] Select models based on task requirements.
- [ ] Evaluate model routing.
- [ ] Limit unnecessary output.
- [ ] Measure provider latency.
- [ ] Implement controlled fallbacks.
- [ ] Track token usage.

## Prompts and context

- [ ] Remove redundant instructions.
- [ ] Establish context budgets.
- [ ] Bound conversation history.
- [ ] Summarize old messages when appropriate.
- [ ] Reduce irrelevant retrieved context.
- [ ] Evaluate prompt changes.

## Caching

- [ ] Cache safe reusable results.
- [ ] Use correct cache keys.
- [ ] Define TTL.
- [ ] Implement invalidation.
- [ ] Track hit and miss ratios.
- [ ] Enforce tenant isolation.
- [ ] Avoid stale transactional data.

## Retrieval

- [ ] Tune chunk size and overlap.
- [ ] Optimize top-k.
- [ ] Apply metadata filtering.
- [ ] Measure retrieval quality.
- [ ] Evaluate reranking.
- [ ] Reduce duplicate documents.
- [ ] Cache unchanged embeddings.

## Agents and tools

- [ ] Limit unnecessary model calls.
- [ ] Set agent execution limits.
- [ ] Keep tool descriptions clear.
- [ ] Return compact tool results.
- [ ] Set tool timeouts.
- [ ] Retry only transient failures.
- [ ] Use idempotency for retryable writes.
- [ ] Parallelize independent operations.

## Infrastructure

- [ ] Use connection pooling.
- [ ] Optimize database queries.
- [ ] Set worker concurrency limits.
- [ ] Monitor CPU and memory.
- [ ] Track queue depth.
- [ ] Use horizontal scaling where appropriate.

## Cost and observability

- [ ] Track cost per request.
- [ ] Track cost per successful task.
- [ ] Allocate costs by tenant and feature.
- [ ] Configure usage budgets.
- [ ] Monitor P50, P95, and P99.
- [ ] Use tracing and structured metrics.
- [ ] Redact sensitive telemetry.
- [ ] Run quality regression evaluations.

---

# 32. Quick Revision

| Concept             | Key idea                                        |
| ------------------- | ----------------------------------------------- |
| Latency             | Time required to complete an operation          |
| Throughput          | Completed requests per unit of time             |
| Concurrency         | Number of operations in progress                |
| TTFT                | Time until first generated token                |
| Tail latency        | Slowest portion of request distribution         |
| Token optimization  | Reduce unnecessary input/output tokens          |
| Model routing       | Select an appropriate model per task            |
| Caching             | Reuse valid previous results                    |
| Semantic cache      | Reuse results for sufficiently similar queries  |
| Batching            | Process multiple inputs together                |
| Async execution     | Improve I/O-bound concurrency                   |
| Streaming           | Deliver partial output earlier                  |
| RAG optimization    | Improve retrieval and reduce irrelevant context |
| Reranking           | Reorder retrieved documents by relevance        |
| Context compression | Reduce unnecessary prompt content               |
| Agent optimization  | Reduce unnecessary reasoning and tool calls     |
| Circuit breaker     | Stop repeated calls to unhealthy dependencies   |
| Backoff             | Space retries to reduce overload                |
| Cost per task       | Total cost divided by successful tasks          |
| P95                 | 95% of requests complete within this latency    |
| SLO                 | Target for a service-level indicator            |

## The optimization hierarchy

```text
1. Measure
      |
2. Identify Bottleneck
      |
3. Reduce Unnecessary Work
      |
4. Optimize Model and Context
      |
5. Optimize Retrieval and Tools
      |
6. Add Caching and Concurrency
      |
7. Optimize Infrastructure
      |
8. Measure Quality and Cost Again
      |
9. Deploy Safely
```

**Core principle:** The best LangChain application is not necessarily the one with the fewest tokens or the fastest model. It is the one that consistently delivers the required quality within its latency, reliability, and cost budgets.

---

# 33. Official References

Use these sources to verify current APIs, provider-specific behavior, and implementation details.

## LangChain documentation

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain Runnables and core concepts](https://docs.langchain.com/oss/python/langchain/runnables)
- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain middleware](https://docs.langchain.com/oss/python/langchain/middleware)
- [LangChain retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)

## LangGraph

- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)

## LangSmith

- [LangSmith observability](https://docs.langchain.com/langsmith/observability)
- [Tracing with the API](https://docs.langchain.com/langsmith/trace-with-api)
- [Evaluation types](https://docs.langchain.com/langsmith/evaluation-types)
- [Agent evaluations](https://docs.langchain.com/oss/python/langchain/test/evals)
- [LangSmith usage and billing](https://docs.langchain.com/langsmith/usage-and-billing)
- [LangSmith alerts](https://docs.langchain.com/langsmith/alerts)

## Python performance

- [Python asyncio documentation](https://docs.python.org/3/library/asyncio.html)
- [Python profiling documentation](https://docs.python.org/3/library/profile.html)
- [Python time documentation](https://docs.python.org/3/library/time.html)

## Provider-specific references

- [OpenAI API documentation](https://platform.openai.com/docs/)
- [OpenAI pricing](https://openai.com/api/pricing/)
- [Anthropic documentation](https://docs.anthropic.com/)
- [Anthropic pricing](https://www.anthropic.com/pricing)

---

**Chapter 29 complete — LangChain Performance and Cost Optimization.**
