
# 19. Structured Agent Responses and Reliability

## 1. Introduction

An AI agent must do more than generate fluent text. Production applications need responses that are:

- Structurally valid.
- Machine-readable.
- Consistent with application schemas.
- Semantically correct.
- Grounded in available information.
- Safe to consume.
- Reliable under model and tool failures.

Consider an e-commerce application that asks an agent to classify a customer request.

An ordinary text response might be:

```text
The customer wants to return the product.
The reason is that it arrived damaged.
The request should be escalated.
```

This is understandable to a person, but application code cannot reliably depend on its exact wording.

A structured response is better:

```json
{
  "intent": "return_request",
  "reason": "damaged_product",
  "priority": "high",
  "requires_escalation": true
}
```

The application can validate this object and use its fields directly.

Structured responses are therefore essential for:

- API integrations.
- Workflow automation.
- Agent-to-agent communication.
- Database operations.
- Business decisions.
- Reliable tool execution.
- Enterprise AI applications.

---

## 2. Structured Output Fundamentals

### 2.1 What is structured output?

Structured output means generating model responses that conform to a predefined data structure.

Common output formats include:

| Format                            | Typical use                                   |
| --------------------------------- | --------------------------------------------- |
| JSON                              | API responses and data exchange               |
| Pydantic models                   | Python validation and application integration |
| Typed dictionaries                | Typed Python state and data                   |
| Enumerations                      | Restricting allowed values                    |
| Nested objects                    | Complex application responses                 |
| Lists and arrays                  | Multiple results                              |
| Provider-native structured output | Constrained model generation                  |

### 2.2 Unstructured versus structured output

**Unstructured response:**

```text
The user wants to book a hotel in Mumbai
for three nights with a budget of 5000 per night.
```

**Structured response:**

```json
{
  "destination": "Mumbai",
  "duration_nights": 3,
  "budget_per_night": 5000,
  "currency": "INR"
}
```

The second representation is easier to validate and integrate.

### 2.3 Structured output architecture

```text
             User Request
                  |
                  v
             Agent Runtime
                  |
                  v
             Model Invocation
                  |
                  v
          Structured Output Mode
                  |
                  v
            Generated Result
                  |
                  v
            Schema Validation
                  |
          +-------+-------+
          |               |
          v               v
        Valid           Invalid
          |               |
          v               v
    Application       Error Handling
      Processing          |
                          v
                   Retry / Repair
```

### 2.4 Important distinction

Structured output does not automatically guarantee:

- Factual correctness.
- Complete information.
- Correct business decisions.
- Valid permissions.
- Safe operations.
- Grounded answers.

A response can be perfectly valid JSON and still contain incorrect information.

Production systems need both structural validation and semantic validation.

---

## 3. Structured Output in LangChain v1

LangChain agents support structured responses through the `response_format` argument of `create_agent`.

The main strategies include:

1. Provider-native structured output.
2. Tool-based structured output.

LangChain can select an appropriate strategy when given a schema, depending on model capabilities and configuration.

### 3.1 Basic structured output

```python
from pydantic import BaseModel, Field

from langchain.agents import create_agent


class ProductAnalysis(BaseModel):
    product_name: str = Field(
        description="Name of the product"
    )

    category: str = Field(
        description="Product category"
    )

    sentiment: str = Field(
        description="Customer sentiment"
    )

    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence score"
    )


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=ProductAnalysis
)
```

Invoke:

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Analyze this review: "
                "The laptop is excellent, "
                "fast, and reliable."
            )
        }
    ]
})

structured_result = result["structured_response"]

print(structured_result)
```

The structured result is validated against the supplied schema.

### 3.2 Accessing structured fields

```python
response = result["structured_response"]

print(response.product_name)
print(response.category)
print(response.sentiment)
print(response.confidence)
```

The result type depends on the schema supplied.

For a Pydantic schema, the structured result is a validated Pydantic object.

### 3.3 Why use `response_format`?

Without structured output, developers may need to:

1. Request JSON in the prompt.
2. Parse generated text.
3. Handle malformed JSON.
4. Validate required fields.
5. Convert types.
6. Handle missing values.

Using `response_format` provides a more integrated approach to schema-constrained generation and validation.

---

## 4. Provider-Native Structured Output

Some model providers support structured output directly through their APIs.

This can provide stronger formatting constraints than relying only on prompt instructions.

### 4.1 Architecture

```text
             LangChain Agent
                    |
                    v
             Structured Schema
                    |
                    v
              Model Adapter
                    |
                    v
           Provider Structured API
                    |
                    v
              Constrained Output
                    |
                    v
             Schema Validation
```

### 4.2 Using `ProviderStrategy`

```python
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy,
)


class UserProfile(BaseModel):
    name: str

    age: int = Field(
        ge=0,
        le=120
    )

    occupation: str


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=ProviderStrategy(
        UserProfile
    )
)
```

### 4.3 Advantages

- Better adherence to supported output constraints.
- Reduced malformed JSON.
- More predictable schema generation.
- Direct integration with provider capabilities.

### 4.4 Limitations

- Provider support varies.
- Schema subsets may differ.
- Complex schemas may not be supported equally.
- Model-specific behavior must be tested.
- Valid structure does not guarantee factual correctness.

Do not assume every model supports every Pydantic feature or JSON Schema constraint.

---

## 5. Tool-Based Structured Output

Some models do not support provider-native structured output.

LangChain can use tool calling as a structured-output mechanism.

### 5.1 Tool strategy

The model is instructed to generate a tool call whose arguments match the requested schema.

Conceptually:

```text
             User Request
                  |
                  v
                 LLM
                  |
                  v
          Structured Tool Call
                  |
                  v
          Validate Tool Arguments
                  |
                  v
          Structured Agent Result
```

### 5.2 Using `ToolStrategy`

```python
from pydantic import BaseModel

from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ToolStrategy,
)


class OrderClassification(BaseModel):
    order_type: str
    urgency: str
    requires_support: bool


agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=ToolStrategy(
        OrderClassification
    )
)
```

### 5.3 When to use each strategy

| Feature                     | ProviderStrategy             | ToolStrategy                        |
| --------------------------- | ---------------------------- | ----------------------------------- |
| Mechanism                   | Provider-native constraints  | Tool calling                        |
| Depends on provider support | Yes                          | Depends on tool-calling support     |
| Output schema               | Supplied schema              | Supplied schema                     |
| Typical use                 | Native structured generation | Structured generation through tools |
| Provider compatibility      | Varies                       | Varies                              |
| Validation                  | Schema validation            | Schema validation                   |

### 5.4 Automatic strategy selection

Passing a schema directly is often the simplest approach:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=OrderClassification
)
```

LangChain selects a supported strategy based on model capabilities.

For explicit control, use `ProviderStrategy` or `ToolStrategy`.

---

## 6. Pydantic Schemas for Agent Responses

Pydantic provides a powerful way to define, validate, and document structured data.

### 6.1 Basic schema

```python
from pydantic import BaseModel


class Customer(BaseModel):
    name: str
    email: str
    age: int
```

### 6.2 Field constraints

```python
from pydantic import BaseModel, Field


class PaymentRequest(BaseModel):

    amount: float = Field(
        gt=0,
        le=100000,
        description="Payment amount"
    )

    currency: str = Field(
        min_length=3,
        max_length=3
    )

    payment_method: str
```

### 6.3 Enumerations

Use enumerations to constrain allowed values.

```python
from enum import Enum
from pydantic import BaseModel


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SupportTicket(BaseModel):
    title: str
    priority: Priority
```

### 6.4 Nested schemas

```python
from pydantic import BaseModel


class Address(BaseModel):
    city: str
    country: str
    postal_code: str


class CustomerProfile(BaseModel):
    name: str
    email: str
    address: Address
```

### 6.5 Lists and collections

```python
from pydantic import BaseModel, Field


class ResearchResult(BaseModel):
    topic: str

    findings: list[str] = Field(
        min_length=1
    )

    sources: list[str]
```

### 6.6 Optional fields

```python
from pydantic import BaseModel


class UserProfile(BaseModel):
    name: str
    email: str
    phone: str | None = None
```

### 6.7 Custom validation

```python
from pydantic import (
    BaseModel,
    field_validator,
)


class Account(BaseModel):
    username: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, value):
        if " " in value:
            raise ValueError(
                "Username cannot contain spaces"
            )

        return value
```

### 6.8 Cross-field validation

```python
from pydantic import (
    BaseModel,
    model_validator,
)


class DateRange(BaseModel):
    start_date: str
    end_date: str

    @model_validator(mode="after")
    def validate_range(self):
        if self.start_date > self.end_date:
            raise ValueError(
                "Start date must not exceed end date"
            )

        return self
```

For real date comparisons, use actual date types rather than relying on string ordering.

### 6.9 Schema design principles

- Use descriptive field names.
- Define explicit types.
- Add meaningful descriptions.
- Restrict values when possible.
- Separate optional and required fields.
- Use nested schemas for complex objects.
- Avoid excessively large schemas.
- Avoid ambiguous fields.
- Add deterministic validators for business constraints.

---

## 7. TypedDict and JSON Schema

Pydantic is not the only way to define structured responses.

LangChain supports schema representations such as:

- Pydantic models.
- TypedDict schemas.
- JSON Schema dictionaries.

### 7.1 TypedDict schema

```python
from typing import TypedDict


class SentimentResult(TypedDict):
    sentiment: str
    explanation: str
    confidence: float
```

Use it:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=SentimentResult
)
```

### 7.2 JSON Schema

```python
sentiment_schema = {
    "title": "SentimentResult",
    "description": "Sentiment classification",
    "type": "object",
    "properties": {
        "sentiment": {
            "type": "string",
            "enum": [
                "positive",
                "negative",
                "neutral"
            ]
        },
        "confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1
        }
    },
    "required": [
        "sentiment",
        "confidence"
    ],
    "additionalProperties": False
}
```

Register:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=[],
    response_format=sentiment_schema
)
```

The accepted JSON Schema subset can vary by provider and strategy.

### 7.3 Choosing a schema type

| Schema      | Advantages                                | Considerations                                           |
| ----------- | ----------------------------------------- | -------------------------------------------------------- |
| Pydantic    | Runtime validation and Python integration | More Python-specific                                     |
| TypedDict   | Lightweight typing                        | Does not provide equivalent runtime validation by itself |
| JSON Schema | Language-independent representation       | Provider-supported subset may vary                       |

For applications with complex validation requirements, Pydantic is often a practical default.

---

## 8. Structured Responses in Agent Workflows

Structured output becomes particularly useful when an agent interacts with application services.

### 8.1 Example: customer support agent

Define a response:

```python
from pydantic import BaseModel
from typing import Literal


class SupportResponse(BaseModel):
    category: Literal[
        "billing",
        "technical",
        "shipping",
        "general"
    ]

    priority: Literal[
        "low",
        "medium",
        "high"
    ]

    answer: str

    escalation_required: bool
```

Create the agent:

```python
agent = create_agent(
    model="YOUR_SUPPORTED_MODEL",
    tools=tools,
    response_format=SupportResponse
)
```

Process:

```python
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "My payment was charged twice. "
                "Please help."
            )
        }
    ]
})

response = result["structured_response"]

if response.escalation_required:
    print("Escalate to support")

print(response.answer)
```

The application should separately verify the payment state before making any refund or account change.

### 8.2 Agent response contract

A response contract defines:

- Required fields.
- Field types.
- Allowed values.
- Validation constraints.
- Error behavior.
- Versioning expectations.

Example:

```text
SupportResponse
    |
    +-- category: enum
    |
    +-- priority: enum
    |
    +-- answer: string
    |
    +-- escalation_required: boolean
```

The response contract becomes an interface between the agent and the application.

---

## 9. Structured Output Versus Tool Calling

These concepts are related but serve different purposes.

### 9.1 Tool calling

Tool calling allows a model to request execution of an operation.

Example:

```json
{
  "name": "search_customer",
  "arguments": {
    "customer_id": "CUS-102"
  }
}
```

### 9.2 Structured output

Structured output produces a validated data object.

Example:

```json
{
  "customer_id": "CUS-102",
  "customer_status": "active",
  "risk_level": "low"
}
```

### 9.3 Comparison

| Tool calling                      | Structured output                      |
| --------------------------------- | -------------------------------------- |
| Requests an operation             | Produces structured data               |
| May trigger external side effects | Does not inherently execute operations |
| Uses tool definitions             | Uses output schemas                    |
| Used for action selection         | Used for data representation           |
| Requires tool execution policies  | Requires response validation           |

An agent may use both in the same workflow.

---

## 10. Reliability Fundamentals

Reliability is the ability of an agent system to produce acceptable outcomes consistently despite uncertainty and failures.

An agent can fail at several levels.

### 10.1 Failure categories

| Failure category     | Example                       |
| -------------------- | ----------------------------- |
| Parsing failure      | Invalid JSON                  |
| Schema failure       | Missing required field        |
| Semantic failure     | Incorrect classification      |
| Grounding failure    | Unsupported factual claim     |
| Tool failure         | External API timeout          |
| Model failure        | Provider unavailable          |
| Control-flow failure | Agent exceeds execution limit |
| Security failure     | Unauthorized action           |
| Persistence failure  | Checkpoint not saved          |
| Integration failure  | Invalid API payload           |

### 10.2 Reliability pipeline

```text
                User Request
                     |
                     v
               Input Validation
                     |
                     v
                Agent Execution
                     |
                     v
              Structured Generation
                     |
                     v
              Schema Validation
                     |
                     v
             Semantic Validation
                     |
                     v
              Business Validation
                     |
             +-------+-------+
             |               |
             v               v
           Valid           Invalid
             |               |
             v               v
        Application       Recovery
         Processing          |
                             v
                      Retry / Repair
```

### 10.3 Reliability dimensions

A reliable agent should satisfy:

1. Structural correctness.
2. Semantic correctness.
3. Operational availability.
4. Bounded execution.
5. Predictable failure handling.
6. Safe side-effect management.
7. Traceability.
8. Recoverability.

---

## 11. Schema Validation and Error Handling

Structured generation should always be followed by validation.

### 11.1 Pydantic validation

```python
from pydantic import (
    BaseModel,
    ValidationError,
)


class Invoice(BaseModel):
    invoice_id: str
    amount: float
    paid: bool


raw_data = {
    "invoice_id": "INV-1001",
    "amount": 5000,
    "paid": False
}

try:
    invoice = Invoice.model_validate(
        raw_data
    )

    print(invoice)

except ValidationError as error:
    print("Invalid response")
    print(error.errors())
```

### 11.2 Strict validation

Pydantic can be configured to reject certain implicit type conversions.

```python
from pydantic import (
    BaseModel,
    ConfigDict,
)


class StrictInvoice(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    invoice_id: str
    amount: float
    paid: bool
```

Strict mode is useful when unexpected coercion could cause incorrect business behavior.

### 11.3 Validation layers

| Layer         | Validation                                |
| ------------- | ----------------------------------------- |
| Syntax        | Is the payload parseable?                 |
| Schema        | Are required fields present?              |
| Type          | Are values of the correct type?           |
| Constraint    | Are values within allowed ranges?         |
| Semantic      | Do values make sense together?            |
| Business      | Does the result follow application rules? |
| Authorization | Is the requested action permitted?        |

Passing one layer does not imply passing the others.

---

## 12. Semantic Validation

Schema validation checks structure. Semantic validation checks meaning.

Consider:

```json
{
  "age": -20,
  "account_status": "active"
}
```

The JSON structure might be valid, but the age is invalid.

### 12.1 Deterministic semantic validation

```python
def validate_customer(data):

    if data.age < 0:
        raise ValueError(
            "Age cannot be negative"
        )

    if data.account_status not in {
        "active",
        "inactive",
        "suspended"
    }:
        raise ValueError(
            "Invalid account status"
        )

    return data
```

### 12.2 Cross-field business validation

```python
def validate_payment(payment):

    if payment.status == "completed":
        if payment.transaction_id is None:
            raise ValueError(
                "Completed payment requires transaction ID"
            )

    return payment
```

### 12.3 Semantic validation strategies

- Range checks.
- Cross-field constraints.
- Reference-data checks.
- Database verification.
- External API verification.
- Domain-specific rules.
- Evidence consistency checks.

Use deterministic validation whenever the rule can be expressed deterministically.

---

## 13. Retry Strategies for Structured Output

Models may produce invalid or incomplete responses.

A retry strategy can request a corrected response.

### 13.1 Basic retry architecture

```text
             Model Output
                  |
                  v
             Validation
                  |
             +----+----+
             |         |
             v         v
           Valid     Invalid
             |         |
             v         v
          Accept     Retry
                       |
                       v
                    Model
```

### 13.2 Retry with a validation loop

```python
from pydantic import (
    BaseModel,
    ValidationError,
)


class Product(BaseModel):
    name: str
    price: float


def validate_with_retry(
    raw_data,
    max_attempts=3
):
    last_error = None

    for attempt in range(max_attempts):

        try:
            return Product.model_validate(
                raw_data
            )

        except ValidationError as error:
            last_error = error

            # In a real agent, regenerate the
            # response using structured feedback.

    raise ValueError(
        "Unable to produce a valid product response"
    ) from last_error
```

This demonstrates bounded validation attempts. It does not regenerate the model output; an application-level regeneration step must be added for that behavior.

### 13.3 Retry policy design

A retry policy should define:

- Maximum attempts.
- Eligible error types.
- Delay strategy.
- Whether the original request can be repeated safely.
- Whether the model receives validation feedback.
- When to stop.
- What to return after exhaustion.

### 13.4 Retry versus regeneration

| Retry                         | Regeneration                        |
| ----------------------------- | ----------------------------------- |
| Repeats an operation          | Requests a new model response       |
| Useful for transient errors   | Useful for invalid model output     |
| Often infrastructure-oriented | Often content-oriented              |
| May produce the same failure  | Can incorporate validation feedback |

Avoid retrying the same invalid response without changing the information available to the model.

---

## 14. Output Repair and Correction

Output repair attempts to correct invalid generated data.

Example:

```json
{
  "name": "Laptop",
  "price": "not-a-number"
}
```

Expected:

```json
{
  "name": "Laptop",
  "price": 1200.0
}
```

A repair system should not invent a price merely to satisfy the schema.

### 14.1 Repair strategies

1. Re-prompt with validation errors.
2. Ask the model to regenerate the complete response.
3. Correct deterministic formatting problems in application code.
4. Request clarification for missing information.
5. Return a controlled failure when correction is unsafe.

### 14.2 Validation-feedback prompt

Conceptual instruction:

```text
The previous response did not satisfy the required schema.

Validation errors:
- price must be a number.
- name is required.

Regenerate the response using only information
supported by the input.

Do not invent missing values.
```

### 14.3 Safe repair principles

- Preserve valid original information.
- Do not invent missing facts.
- Keep retries bounded.
- Revalidate the repaired result.
- Record repair attempts.
- Escalate unresolved ambiguity.

---

## 15. Fallback Strategies

Fallback mechanisms allow an application to continue safely when the preferred execution path fails.

### 15.1 Common fallback types

| Fallback           | Example                               |
| ------------------ | ------------------------------------- |
| Model fallback     | Use an alternative model              |
| Provider fallback  | Switch to another provider            |
| Tool fallback      | Use an alternative service            |
| Output fallback    | Return a safe default                 |
| Workflow fallback  | Escalate to a human                   |
| Retrieval fallback | Use an alternative retrieval strategy |
| Cached fallback    | Use a permitted cached result         |

### 15.2 Fallback architecture

```text
             Primary Operation
                    |
              +-----+-----+
              |           |
              v           v
           Success      Failure
              |           |
              v           v
           Return      Fallback
                          |
                     +----+----+
                     |         |
                     v         v
                  Success   Failure
                     |         |
                     v         v
                  Return   Controlled Error
```

### 15.3 Safe fallback responses

For uncertain operations, use explicit status fields.

```python
from pydantic import BaseModel
from typing import Literal


class OperationResult(BaseModel):
    status: Literal[
        "success",
        "failed",
        "needs_review"
    ]

    message: str

    result: dict | None = None
```

This allows the application to distinguish between successful execution and a fallback response.

Never return a fake success result merely to keep the workflow moving.

---

## 16. Model and Tool Reliability

A reliable agent depends on both model availability and tool availability.

### 16.1 Model failure categories

- Provider timeout.
- Rate limit.
- Authentication failure.
- Invalid request.
- Context-window overflow.
- Unsupported tool calling.
- Malformed response.
- Service outage.

### 16.2 Tool failure categories

- Network failure.
- Timeout.
- Invalid arguments.
- Permission denial.
- Resource not found.
- Database failure.
- External service outage.
- Duplicate side effect.

### 16.3 Failure classification

| Error                  | Typical response                      |
| ---------------------- | ------------------------------------- |
| Timeout                | Bounded retry                         |
| Rate limit             | Backoff and respect retry guidance    |
| Invalid arguments      | Correct or reject                     |
| Authentication failure | Stop and investigate credentials      |
| Permission denial      | Reject or escalate                    |
| Resource not found     | Return a controlled result            |
| Provider outage        | Consider fallback                     |
| Duplicate operation    | Check idempotency and operation state |

### 16.4 Do not retry permanent failures

A retry policy should distinguish transient errors from permanent errors.

For example:

- A temporary network timeout may be retryable.
- An invalid API key is generally not retryable.
- A permission denial should not be retried blindly.
- An invalid schema should trigger correction rather than repeated identical execution.

---

## 17. Idempotency and Duplicate Tool Execution

Agent workflows may retry operations after failures or interruptions.

This can accidentally repeat side effects.

Examples:

- Sending the same email twice.
- Creating duplicate orders.
- Charging a customer twice.
- Repeating a database update.
- Publishing duplicate content.

### 17.1 What is idempotency?

An operation is idempotent if repeating the same operation produces the same intended final state as executing it once.

For an operation \(f\):

\[
f(f(x)) = f(x)
\]

### 17.2 Idempotency key

An application can assign a unique key to a logical operation.

Example:

```python
def create_payment(
    payment_request,
    idempotency_key
):
    existing = find_payment_by_key(
        idempotency_key
    )

    if existing:
        return existing

    return payment_provider.create_payment(
        payment_request,
        idempotency_key=idempotency_key
    )
```

The payment provider or application database must enforce uniqueness atomically. A simple check followed by an insert is not sufficient under concurrent execution.

### 17.3 Idempotency best practices

- Generate keys at the application boundary.
- Bind keys to logical operations.
- Persist operation status.
- Enforce uniqueness in storage.
- Handle concurrent requests.
- Return the original result for duplicates.
- Define expiration and retention rules.

### 17.4 Exactly-once execution

Distributed systems generally cannot guarantee exactly-once side effects merely through retries or agent middleware.

A practical design combines:

- At-least-once delivery where needed.
- Idempotency.
- Durable operation records.
- Transactional boundaries.
- Reconciliation.

---

## 18. Agent Termination and Execution Limits

Agents can continue making model and tool calls until they reach a completion condition or execution limit.

Production applications need bounded execution.

### 18.1 Common limits

- Maximum model calls.
- Maximum tool calls.
- Maximum agent steps.
- Maximum execution duration.
- Maximum token budget.
- Maximum cost.
- Maximum retry count.

### 18.2 Model-call limits

```python
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
)


model_limit = ModelCallLimitMiddleware(
    run_limit=10
)
```

### 18.3 Tool-call limits

```python
from langchain.agents.middleware import (
    ToolCallLimitMiddleware,
)


tool_limit = ToolCallLimitMiddleware(
    run_limit=15
)
```

A tool-specific limit can be configured where supported.

### 18.4 Recursion limits

LangGraph execution can be bounded using a recursion limit in the runnable configuration.

```python
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Research this topic."
            }
        ]
    },
    config={
        "recursion_limit": 25
    }
)
```

The recursion limit is a graph execution safeguard. It should not be treated as a direct measure of model calls, tool calls, or elapsed time.

### 18.5 Deadline management

A production application should also enforce a request deadline.

Conceptually:

```text
Request Deadline: 30 seconds

Agent Execution
    |
    +-- Model call
    |
    +-- Tool call
    |
    +-- Model call
    |
    +-- Tool call

If deadline expires:
    |
    v
Cancel or stop execution
    |
    v
Return controlled timeout result
```

Use cancellation-aware execution and provider/tool timeouts. A recursion limit alone does not enforce a wall-clock deadline.

---

## 19. Reliability Through Validation Middleware

Middleware can enforce output policies around agent execution.

Examples:

- Reject invalid input.
- Inspect generated responses.
- Enforce response length.
- Check required fields.
- Record validation errors.
- Prevent unsafe tool calls.

### 19.1 Conceptual validation pipeline

```text
            Agent Response
                  |
                  v
           Response Middleware
                  |
                  v
           Schema Validation
                  |
                  v
           Business Validation
                  |
                  v
           Application Output
```

### 19.2 Important distinction

The `response_format` feature is responsible for structured generation and schema-based response handling.

Application-level validation is still required for:

- Business rules.
- External state.
- Authorization.
- Financial correctness.
- Domain invariants.

Do not assume that a middleware hook inspecting the last AI message automatically validates the final `structured_response`. Validate the actual object returned by the agent.

---

## 20. Reliability in RAG Agents

Structured output is especially useful when an agent answers questions using retrieved documents.

### 20.1 RAG response schema

```python
from pydantic import BaseModel
from typing import Literal


class RAGAnswer(BaseModel):

    answer: str

    confidence: float

    status: Literal[
        "answered",
        "insufficient_evidence"
    ]

    sources: list[str]
```

### 20.2 RAG reliability pipeline

```text
            User Question
                  |
                  v
             Retrieval
                  |
                  v
          Retrieved Documents
                  |
                  v
              Generation
                  |
                  v
          Structured Response
                  |
                  v
          Evidence Validation
                  |
                  v
             Final Answer
```

### 20.3 Evidence validation

Check:

- Every cited source exists.
- Source identifiers refer to retrieved documents.
- Claims are supported by evidence.
- The response distinguishes missing information.
- The answer does not invent citations.
- Confidence is not presented as a calibrated probability unless it has been calibrated.

### 20.4 Grounded response example

```json
{
  "answer": "The return period is 30 days.",
  "confidence": 0.91,
  "status": "answered",
  "sources": [
    "policy-document-12"
  ]
}
```

The application must verify that `policy-document-12` was actually retrieved and supports the claim.

---

## 21. Reliability in Multi-Agent Systems

Multi-agent applications need clear communication contracts.

### 21.1 Why structured communication matters

Without a shared schema, one agent may return a paragraph while another expects a JSON object.

This creates integration failures.

### 21.2 Agent-to-agent response contract

```python
from pydantic import BaseModel
from typing import Literal


class TaskResult(BaseModel):

    task_id: str

    status: Literal[
        "completed",
        "failed",
        "needs_review"
    ]

    summary: str

    artifacts: list[str]

    error: str | None = None
```

### 21.3 Architecture

```text
                Supervisor Agent
                       |
             +---------+---------+
             |                   |
             v                   v
        Research Agent      Coding Agent
             |                   |
             v                   v
        TaskResult           TaskResult
             |                   |
             +---------+---------+
                       |
                       v
                Result Validation
                       |
                       v
                Supervisor Review
                       |
                       v
                  Final Result
```

### 21.4 Multi-agent reliability principles

- Define schemas for every handoff.
- Validate agent outputs.
- Track task identifiers.
- Distinguish completed from failed tasks.
- Preserve provenance.
- Set execution budgets.
- Avoid circular delegation.
- Make side effects idempotent.
- Record intermediate results.

---

## 22. Observability and Reliability Metrics

Reliable agents require measurable behavior.

### 22.1 Important metrics

| Metric               | Description                                     |
| -------------------- | ----------------------------------------------- |
| Schema validity rate | Percentage of outputs passing schema validation |
| Semantic accuracy    | Percentage satisfying semantic checks           |
| Task success rate    | Percentage of tasks completed correctly         |
| Tool success rate    | Percentage of successful tool executions        |
| Retry rate           | Percentage of operations requiring retry        |
| Fallback rate        | Percentage using fallback paths                 |
| Timeout rate         | Percentage exceeding deadlines                  |
| Mean latency         | Average execution duration                      |
| P95 latency          | 95th percentile latency                         |
| Cost per task        | Average model and tool cost                     |
| Escalation rate      | Percentage requiring human review               |

### 22.2 Schema validity rate

\[
\text
=====

\frac{\text{Valid Outputs}}
{\text{Total Outputs}}
\times 100
\]

### 22.3 Task success rate

\[
\text
=====

\frac{\text{Successful Tasks}}
{\text{Total Tasks}}
\times 100
\]

Task success should be evaluated against application-defined correctness criteria, not merely whether the model returned a response.

### 22.4 Observability architecture

```text
               Agent Runtime
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Logs      Traces    Metrics
          |         |         |
          +---------+---------+
                    |
                    v
             Observability
                Platform
                    |
                    v
             Reliability Review
```

For full observability and evaluation workflows, see:

`24-langsmith-observability-and-evaluation.md`

---

## 23. Testing Structured Agent Responses

### 23.1 Unit tests

Test:

- Schema definitions.
- Pydantic validators.
- Enum constraints.
- Optional fields.
- Nested structures.
- Cross-field validation.
- Error handling.

### 23.2 Integration tests

Test:

- Agent invocation.
- Structured response generation.
- Provider compatibility.
- Tool interactions.
- Schema validation.
- Retry behavior.
- Fallback behavior.

### 23.3 Adversarial tests

Test:

- Missing information.
- Contradictory input.
- Unexpected output types.
- Prompt injection.
- Oversized input.
- Malformed tool arguments.
- Invalid enum values.
- Hallucinated identifiers.

### 23.4 Example Pydantic test

```python
import pytest

from pydantic import ValidationError


def test_valid_invoice():

    invoice = Invoice(
        invoice_id="INV-1001",
        amount=5000,
        paid=False
    )

    assert invoice.amount == 5000


def test_invalid_invoice():

    with pytest.raises(ValidationError):
        Invoice(
            invoice_id="INV-1001",
            amount="invalid",
            paid=False
        )
```

### 23.5 Evaluation datasets

Create a fixed test dataset containing:

- Normal requests.
- Ambiguous requests.
- Incomplete requests.
- Contradictory requests.
- Invalid requests.
- High-risk requests.
- Edge cases.

Use the same evaluation dataset when comparing models, prompt versions, and middleware configurations.

---

## 24. Production Architecture: Reliable Structured Agent

A production design can combine structured generation, validation, bounded retries, and controlled execution.

```text
                   Client Request
                         |
                         v
                 Authentication
                         |
                         v
                  Input Validation
                         |
                         v
                    Agent
                         |
               +---------+---------+
               |                   |
               v                   v
           Model Call          Tool Calls
               |                   |
               v                   v
       Structured Output      Tool Validation
               |                   |
               v                   v
        Schema Validation     Authorization
               |                   |
               +---------+---------+
                         |
                         v
                  Semantic Checks
                         |
                         v
                  Business Rules
                         |
                   +-----+-----+
                   |           |
                   v           v
                 Valid       Invalid
                   |           |
                   v           v
                Persist     Retry / Repair
                   |           |
                   v           v
                Respond   Fallback / Review
```

### 24.1 Recommended production components

| Component         | Responsibility                 |
| ----------------- | ------------------------------ |
| API layer         | Request handling               |
| Authentication    | User identity                  |
| Input validator   | Validate user input            |
| Agent runtime     | Coordinate model and tools     |
| Response schema   | Define output contract         |
| Output validator  | Validate structure             |
| Domain service    | Enforce business rules         |
| Retry policy      | Handle eligible failures       |
| Idempotency layer | Prevent duplicate side effects |
| Persistence       | Store operation state          |
| Observability     | Trace and measure execution    |
| Human review      | Approve high-risk actions      |

### 24.2 Production principles

1. Validate every external input.
2. Define explicit output contracts.
3. Validate generated data before consuming it.
4. Separate structural and semantic correctness.
5. Use bounded retries.
6. Avoid duplicate side effects.
7. Apply deterministic business rules.
8. Enforce authorization independently.
9. Record execution and failure metadata.
10. Use human review for high-impact operations.
11. Define safe fallback behavior.
12. Test failure scenarios before deployment.

---

## 25. Common Mistakes

### Mistake 1: Assuming JSON means correct data

Valid JSON can contain incorrect values.

**Solution:** Validate schema, semantics, and business rules.

### Mistake 2: Trusting model-generated confidence

A model-generated confidence value is not automatically calibrated.

**Solution:** Evaluate and calibrate confidence using representative data.

### Mistake 3: Retrying without a limit

Unlimited retries increase cost and can create execution loops.

**Solution:** Use explicit attempt and time budgets.

### Mistake 4: Retrying side-effectful tools blindly

This may duplicate payments, emails, or database changes.

**Solution:** Use idempotency keys and durable operation records.

### Mistake 5: Treating fallback as success

A fallback may produce incomplete or degraded results.

**Solution:** Return explicit status information.

### Mistake 6: Using the schema as a security boundary

A valid schema does not establish authorization.

**Solution:** Enforce permissions at service boundaries.

### Mistake 7: Overcomplicated output schemas

Large, nested schemas can be difficult for models and providers to support.

**Solution:** Use small, task-specific schemas.

### Mistake 8: Accepting fabricated identifiers

A schema can validate a string that does not correspond to a real database record.

**Solution:** Verify identifiers against trusted data sources.

### Mistake 9: Ignoring partial failures

An agent can complete one operation and fail during another.

**Solution:** Persist operation status and define recovery or compensation.

### Mistake 10: Testing only successful cases

Production failures frequently occur at boundaries and during partial execution.

**Solution:** Test malformed output, timeouts, permission failures, retries, and interruptions.

---

## 26. Advanced Design Patterns

### 26.1 Validate-then-act pattern

```text
Generate
   |
   v
Validate Schema
   |
   v
Validate Business Rules
   |
   v
Check Authorization
   |
   v
Execute Operation
```

Use this pattern when the model proposes an action but the application controls execution.

### 26.2 Generate-critique-revise pattern

```text
          Initial Generation
                  |
                  v
             Validation
                  |
                  v
              Critique
                  |
                  v
              Revision
                  |
                  v
             Final Check
```

A critique model can identify potential problems, but deterministic checks should remain authoritative for rules that can be expressed in code.

### 26.3 Structured handoff pattern

Each agent returns a common task schema.

```text
Agent A
   |
   v
TaskResult Schema
   |
   v
Validation
   |
   v
Agent B
```

### 26.4 Safe degradation pattern

When a model or tool fails:

1. Preserve completed work.
2. Stop unsafe operations.
3. Return a truthful status.
4. Offer a human escalation path.
5. Record the failure.

### 26.5 Evidence-backed response pattern

Every important factual claim should be linked to evidence that can be checked independently.

This is particularly important for RAG, research, finance, compliance, and enterprise knowledge systems.

---

## 27. Advanced Practical Project: Reliable Enterprise Support Agent

### 27.1 Project objective

Build a support agent that classifies requests, searches knowledge, produces structured answers, and escalates sensitive cases.

### 27.2 Required response schema

```python
from pydantic import BaseModel, Field
from typing import Literal


class SupportTicketResult(BaseModel):

    category: Literal[
        "billing",
        "technical",
        "shipping",
        "account",
        "general"
    ]

    priority: Literal[
        "low",
        "medium",
        "high",
        "critical"
    ]

    summary: str = Field(
        min_length=5,
        max_length=500
    )

    answer: str

    escalation_required: bool

    evidence_ids: list[str]

    status: Literal[
        "resolved",
        "pending",
        "needs_review"
    ]
```

### 27.3 Functional requirements

- Classify customer requests.
- Retrieve relevant support documents.
- Generate structured responses.
- Validate evidence identifiers.
- Verify account data through tools.
- Escalate sensitive cases.
- Limit model and tool calls.
- Retry transient failures.
- Prevent duplicate operations.
- Record audit information.

### 27.4 Suggested project structure

```text
reliable-support-agent/
│
├── app/
│   ├── main.py
│   │
│   ├── agents/
│   │   ├── support_agent.py
│   │   └── tools.py
│   │
│   ├── schemas/
│   │   ├── ticket.py
│   │   └── operation.py
│   │
│   ├── validation/
│   │   ├── schema_validator.py
│   │   ├── semantic_validator.py
│   │   └── evidence_validator.py
│   │
│   ├── middleware/
│   │   ├── retry.py
│   │   ├── limits.py
│   │   ├── authorization.py
│   │   └── logging.py
│   │
│   ├── services/
│   │   ├── customer_service.py
│   │   ├── payment_service.py
│   │   ├── audit_service.py
│   │   └── escalation_service.py
│   │
│   └── tests/
│       ├── test_schema.py
│       ├── test_semantics.py
│       ├── test_agent.py
│       ├── test_retry.py
│       └── test_security.py
│
├── .env.example
├── requirements.txt
└── README.md
```

### 27.5 Completion criteria

- Every successful response follows the schema.
- Invalid responses are rejected or repaired safely.
- Evidence references are verified.
- Unauthorized operations are blocked.
- Retries are bounded.
- Duplicate operations are prevented.
- Fallback responses are clearly identified.
- High-risk requests can be escalated.
- Logs and traces support debugging.
- Automated tests cover expected and failure paths.

---

## 28. Interview Questions and Answers

### Q1. What is structured output in LangChain?

Structured output generates model responses that conform to a predefined schema, such as a Pydantic model, TypedDict, or JSON Schema.

### Q2. What is `response_format`?

It is the `create_agent` argument used to configure structured response generation.

### Q3. What is `ProviderStrategy`?

It uses a model provider's native structured-output capabilities when supported.

### Q4. What is `ToolStrategy`?

It uses tool calling to generate data conforming to the supplied schema.

### Q5. What is the difference between structured output and tool calling?

Structured output represents data. Tool calling requests an operation to be executed.

### Q6. Why use Pydantic?

Pydantic provides typed data models, runtime validation, field constraints, and custom validators.

### Q7. What is JSON Schema?

JSON Schema is a language-independent standard for describing the structure and constraints of JSON documents.

### Q8. Does structured output guarantee factual correctness?

No. It guarantees neither factual correctness nor semantic correctness. It primarily addresses the structure and constraints of generated data.

### Q9. What is semantic validation?

Semantic validation checks whether values are logically and contextually correct.

### Q10. What is the difference between schema and business validation?

Schema validation checks data structure and field constraints. Business validation checks application-specific rules and invariants.

### Q11. What is structured-output retry?

It is a recovery strategy that requests a new response after validation detects an invalid result.

### Q12. Why should retries be bounded?

To prevent excessive latency, cost, and repeated failure loops.

### Q13. What is output repair?

Output repair attempts to correct invalid model-generated data through deterministic transformations or regeneration.

### Q14. What is model fallback?

Model fallback switches to an alternative model when the preferred model fails under eligible conditions.

### Q15. What is idempotency?

Idempotency ensures that repeating the same logical operation does not create additional unintended effects.

### Q16. Why are idempotency keys important for agents?

Agents may retry tool calls after failures or interruptions. Idempotency keys help prevent duplicate operations such as payments and orders.

### Q17. What is the difference between a retry and a fallback?

Retry repeats an operation. Fallback uses an alternative execution path.

### Q18. What is a recursion limit?

It is a graph execution safeguard that limits recursive graph steps. It is not the same as a token, cost, or wall-clock limit.

### Q19. How can you prevent infinite agent loops?

Use model-call limits, tool-call limits, recursion limits, deadlines, termination conditions, and explicit workflow validation.

### Q20. How do you evaluate structured output quality?

Measure schema validity, semantic accuracy, task success, evidence correctness, and performance on a representative evaluation dataset.

### Q21. What is a structured agent contract?

It is an explicit interface defining the fields, types, constraints, and semantics expected from an agent response.

### Q22. Why is confidence calibration important?

A model-generated confidence value may not reflect actual correctness. Calibration evaluates whether confidence scores correspond to observed accuracy.

### Q23. How do you make tool execution reliable?

Use validation, authorization, bounded retries, timeouts, idempotency, durable operation records, and observability.

### Q24. How should multi-agent systems communicate?

Use versioned, validated schemas with explicit task identifiers, status fields, provenance, and error information.

### Q25. What is graceful degradation?

It means preserving safe and useful behavior when part of the system fails, without pretending that the operation succeeded.

### Q26. What is the most important principle of agent reliability?

Never trust generated output solely because it is syntactically valid. Validate it against trusted data, deterministic rules, and application policies before taking consequential action.

---

## 29. Practical Exercises

### Beginner

1. Define a Pydantic schema for a product.
2. Generate structured sentiment output.
3. Use enums to restrict classification labels.
4. Create a nested response schema.
5. Validate generated JSON with Pydantic.

### Intermediate

6. Configure `ProviderStrategy`.
7. Configure `ToolStrategy`.
8. Implement custom Pydantic validators.
9. Build a semantic validation layer.
10. Implement bounded structured-output retries.
11. Create a model fallback policy.
12. Add explicit success and failure statuses.
13. Validate RAG evidence identifiers.

### Advanced

14. Build a reliable agent with structured responses.
15. Add tool-level idempotency.
16. Implement a deadline-aware execution policy.
17. Design multi-agent task contracts.
18. Create a structured-output evaluation dataset.
19. Measure schema validity and task success rates.
20. Add failure recovery and human escalation.

### Expert

21. Build an agent workflow with schema, semantic, and business validation.
22. Implement durable side-effect tracking.
23. Design safe retries for distributed tool execution.
24. Build a calibrated confidence evaluation pipeline.
25. Compare provider-native structured output across supported models.
26. Create a production reliability dashboard.

---

## 30. Final Revision Checklist

### Structured output

- [ ] Understand structured output.
- [ ] Understand `response_format`.
- [ ] Understand `ProviderStrategy`.
- [ ] Understand `ToolStrategy`.
- [ ] Use Pydantic schemas.
- [ ] Use TypedDict schemas.
- [ ] Understand JSON Schema.
- [ ] Build nested response models.
- [ ] Apply field and cross-field validation.

### Reliability

- [ ] Understand structural validation.
- [ ] Understand semantic validation.
- [ ] Understand business validation.
- [ ] Implement bounded retries.
- [ ] Implement output repair.
- [ ] Implement fallback behavior.
- [ ] Handle model failures.
- [ ] Handle tool failures.
- [ ] Prevent duplicate side effects.
- [ ] Configure execution limits.
- [ ] Implement deadlines.
- [ ] Handle partial failures.

### Production engineering

- [ ] Define response contracts.
- [ ] Validate evidence and provenance.
- [ ] Implement idempotency.
- [ ] Test failure scenarios.
- [ ] Measure reliability metrics.
- [ ] Implement structured logging.
- [ ] Build evaluation datasets.
- [ ] Support human escalation.
- [ ] Document failure policies.

---

## 31. Official Documentation and References

1. [LangChain Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
2. [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
3. [LangChain Middleware](https://docs.langchain.com/oss/python/langchain/middleware)
4. [LangChain Custom Middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
5. [LangChain Built-in Middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
6. [LangChain Model Integrations](https://docs.langchain.com/oss/python/integrations/chat)
7. [Pydantic Documentation](https://docs.pydantic.dev/latest/)
8. [Pydantic Validators](https://docs.pydantic.dev/latest/concepts/validators/)
9. [JSON Schema Documentation](https://json-schema.org/learn)
10. [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)

---

## 32. Final Summary

Structured output makes agent responses usable by applications. Reliability engineering makes those responses safe and dependable.

The essential concepts are:

1. Structured output and response contracts.
2. `response_format`.
3. Provider-native structured output.
4. Tool-based structured output.
5. Pydantic, TypedDict, and JSON Schema.
6. Schema validation.
7. Semantic and business validation.
8. Structured-output retries.
9. Output repair and regeneration.
10. Model and tool fallback.
11. Idempotency and duplicate prevention.
12. Agent execution limits.
13. Reliability middleware.
14. RAG evidence validation.
15. Multi-agent communication contracts.
16. Observability and reliability metrics.
17. Testing and production architecture.

**Expert principle:** A production agent should never be considered reliable merely because it returns valid JSON. Reliability requires validated structure, correct semantics, trusted evidence, deterministic business rules, bounded execution, safe side-effect handling, and measurable outcomes.
