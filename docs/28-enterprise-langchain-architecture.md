

# 28. Enterprise LangChain Architecture

> **Integration lifecycle warning (2027):** The official `langchain-community` repository was sunset on May 22, 2026 and archived read-only on June 19, 2026. Treat its integrations as legacy compatibility components, not as the default for new production systems. Prefer dedicated provider/partner packages listed in the [official integration catalog](https://docs.langchain.com/oss/python/integrations/providers/overview). Where no maintained replacement exists, isolate the dependency behind an application-owned adapter, pin its version, assess security and maintenance risk, and test it explicitly. Do not assume every community integration has a direct replacement.



> **Objective:** Design enterprise-grade AI platforms using LangChain and LangGraph. This chapter covers enterprise architecture, organizational governance, multi-tenancy, identity and access management, distributed agent infrastructure, data governance, model management, security, compliance, scalability, reliability, platform engineering, and enterprise operations.

---

# Table of Contents

1. Enterprise AI Architecture Fundamentals
2. Enterprise Requirements and Quality Attributes
3. Enterprise AI Platform Architecture
4. Architecture Layers and Responsibilities
5. Enterprise Application and Service Boundaries
6. Centralized AI Platform versus Embedded AI
7. LangChain and LangGraph in Enterprise Systems
8. Enterprise Agent Runtime Architecture
9. LangSmith Agent Server and Deployment Models
10. Control Plane and Data Plane
11. Enterprise Identity and Access Management
12. Multi-Tenant Architecture
13. Role-Based and Attribute-Based Access Control
14. Enterprise Tool and Integration Architecture
15. MCP and Enterprise System Integration
16. Enterprise RAG Architecture
17. Enterprise Knowledge Management
18. Data Governance and Data Lifecycle
19. Model Gateway and Model Governance
20. Enterprise Model Routing
21. Prompt and Configuration Management
22. Agent Registry and Version Management
23. Human-in-the-Loop Governance
24. Enterprise Security Architecture
25. Compliance and Auditability
26. Enterprise Observability
27. Evaluation and Quality Governance
28. Distributed Execution and Durable Workflows
29. Enterprise Messaging and Event-Driven Architecture
30. Enterprise Scalability and Capacity Planning
31. High Availability and Disaster Recovery
32. Enterprise Cost Governance
33. Platform Engineering and Developer Experience
34. CI/CD and Enterprise Release Management
35. Enterprise Deployment Topologies
36. Enterprise Architecture Patterns
37. Enterprise AI Reference Implementation
38. Enterprise Architecture Decision Records
39. Common Enterprise Architecture Mistakes
40. Enterprise Readiness Checklist
41. Interview Questions and Answers
42. Practical Engineering Exercises
43. Final Revision Checklist
44. Official References

---

# 1. Enterprise AI Architecture Fundamentals

Enterprise AI architecture is the discipline of designing AI-powered systems that can operate across an organization while satisfying its technical, operational, security, and governance requirements.

An enterprise LangChain platform is not simply a collection of agents.

It is a coordinated system containing:

- AI applications.
- Agent orchestration.
- Model providers.
- Enterprise data sources.
- Tool integrations.
- Identity systems.
- Policy enforcement.
- Workflow execution.
- Observability.
- Evaluation infrastructure.
- Governance and compliance controls.

## 1.1 Enterprise AI versus individual AI applications

| Individual AI application | Enterprise AI platform                     |
| ------------------------- | ------------------------------------------ |
| One application           | Multiple applications and teams            |
| One model provider        | Governed multi-provider strategy           |
| Limited users             | Multiple organizations and user groups     |
| Simple authentication     | Centralized identity and access management |
| Basic prompts             | Versioned prompt governance                |
| Local tools               | Governed enterprise integrations           |
| Basic vector search       | Permission-aware knowledge platform        |
| Application-level logs    | Centralized observability                  |
| Manual deployment         | Governed CI/CD                             |
| Informal testing          | Evaluation and quality gates               |
| Limited data controls     | Data classification and retention          |
| Ad hoc costs              | Centralized cost allocation                |

## 1.2 Enterprise architecture objectives

A mature enterprise platform should provide:

1. **Reusability:** Common model, retrieval, and tool capabilities across applications.
2. **Governance:** Centralized control over models, agents, prompts, and data.
3. **Security:** Consistent identity, authorization, and isolation.
4. **Scalability:** Independent scaling of application and execution workloads.
5. **Reliability:** Durable execution and controlled failure recovery.
6. **Observability:** End-to-end visibility into AI workflows.
7. **Interoperability:** Integration with enterprise systems and standards.
8. **Cost control:** Usage attribution and budget enforcement.
9. **Maintainability:** Modular architecture and clear ownership.
10. **Compliance:** Auditable data and execution policies.

## 1.3 Enterprise architecture principles

### Principle 1: Centralize governance, decentralize implementation

Platform teams should provide shared capabilities, standards, and controls.

Application teams should retain flexibility to implement domain-specific workflows.

### Principle 2: Security must be enforced outside the model

The model can propose an action. Deterministic application services must decide whether that action is allowed.

### Principle 3: Treat agents as production software

Agents require:

- Versioning.
- Testing.
- Deployment.
- Monitoring.
- Access control.
- Rollback.
- Ownership.
- Lifecycle management.

### Principle 4: Keep business systems authoritative

An LLM response is not a database transaction.

The source-of-truth system must confirm important business operations.

---

# 2. Enterprise Requirements and Quality Attributes

Enterprise architecture should begin with requirements rather than choosing technologies first.

## 2.1 Functional requirements

Examples:

- Internal knowledge assistant.
- Customer support agent.
- Document intelligence platform.
- Financial reporting assistant.
- Software engineering agent.
- HR assistant.
- Workflow automation.
- Enterprise search.
- Multi-agent research system.

## 2.2 Non-functional requirements

| Requirement     | Architectural concern                      |
| --------------- | ------------------------------------------ |
| Availability    | Redundancy and failover                    |
| Latency         | Model routing, caching, parallel execution |
| Throughput      | Concurrency and queue capacity             |
| Security        | IAM, authorization, encryption             |
| Privacy         | Data minimization and retention            |
| Scalability     | Horizontal scaling                         |
| Recoverability  | Checkpointing and backups                  |
| Auditability    | Immutable or controlled audit records      |
| Maintainability | Modular services                           |
| Portability     | Provider abstraction                       |
| Cost            | Budgets and usage attribution              |

## 2.3 Define service-level objectives

An enterprise service should define measurable SLOs.

Examples:

| SLI                | Example SLO                                   |
| ------------------ | --------------------------------------------- |
| API availability   | 99.9% monthly                                 |
| API latency        | P95 below 2 seconds for lightweight endpoints |
| Chat completion    | P95 below an application-defined deadline     |
| Document ingestion | 95% processed within an agreed time           |
| Workflow recovery  | Resume from the latest valid checkpoint       |
| Error rate         | Below an agreed threshold                     |

These values are examples, not universal standards. Define them from workload requirements and business impact.

## 2.4 Separate API availability from AI task completion

A chat API can be available while an upstream model provider is unavailable.

Measure separately:

- API request availability.
- Model-provider availability.
- Workflow completion rate.
- Tool execution success.
- Retrieval availability.
- End-to-end task success.

This distinction prevents infrastructure health from hiding application-quality failures.

---

# 3. Enterprise AI Platform Architecture

## 3.1 High-level architecture

```text
                       ENTERPRISE USERS
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
          Web Portal      Mobile App      Internal Apps
              |               |               |
              +---------------+---------------+
                              |
                              v
                    API Gateway / WAF
                              |
                              v
                    Enterprise Identity
                       and IAM Layer
                              |
                              v
                    AI Application Layer
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
    Chat Platform       Knowledge Platform   Workflow Platform
          |                   |                   |
          +-------------------+-------------------+
                              |
                              v
                  LANGCHAIN / LANGGRAPH
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
    Agent Runtime       Model Gateway       Tool Gateway
          |                   |                   |
          v                   v                   v
    Durable State       Model Providers     Enterprise APIs
          |                   |                   |
          +-------------------+-------------------+
                              |
                              v
                     DATA PLATFORM
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
      PostgreSQL        Vector Database      Object Storage
          |
          v
    Redis / Messaging / Cache

          CROSS-CUTTING PLATFORM SERVICES
          --------------------------------
          Security and Governance
          Observability and Evaluation
          Cost Management
          Configuration and Secrets
          CI/CD and Deployment
          Audit and Compliance
```

## 3.2 Platform capabilities

An enterprise AI platform should expose reusable capabilities rather than requiring every application team to rebuild them.

| Platform capability    | Responsibility                        |
| ---------------------- | ------------------------------------- |
| Identity service       | Authentication and user identity      |
| Policy service         | Authorization and policy evaluation   |
| Model gateway          | Model access and routing              |
| Agent runtime          | Agent and workflow execution          |
| Tool gateway           | Governed access to external systems   |
| Knowledge service      | Document ingestion and retrieval      |
| Memory service         | Conversation and long-term memory     |
| Evaluation platform    | Quality and regression testing        |
| Observability platform | Logs, metrics, traces                 |
| Cost platform          | Usage attribution and budgets         |
| Configuration service  | Versioned runtime configuration       |
| Deployment platform    | Release and infrastructure management |

---

# 4. Architecture Layers and Responsibilities

A clean enterprise architecture separates concerns into layers.

## 4.1 Experience layer

Contains:

- Web applications.
- Mobile applications.
- Internal portals.
- Developer interfaces.
- Chat interfaces.
- Administrative consoles.

It should not contain provider API keys or privileged tool credentials.

## 4.2 API and access layer

Contains:

- API gateway.
- Authentication middleware.
- Authorization middleware.
- Request validation.
- Rate limiting.
- Tenant resolution.
- API versioning.

## 4.3 Application layer

Contains domain-specific applications:

- HR assistant.
- Finance assistant.
- Customer service assistant.
- Engineering assistant.
- Knowledge assistant.

Each application owns its business logic and user experience.

## 4.4 Orchestration layer

Contains:

- LangChain agents.
- LangGraph workflows.
- Deterministic business processes.
- Multi-agent coordination.
- Human approval flows.

## 4.5 Intelligence layer

Contains:

- Chat models.
- Embedding models.
- Rerankers.
- Classification models.
- Multimodal models.
- Model routing policies.

## 4.6 Integration layer

Contains:

- Internal REST APIs.
- GraphQL services.
- MCP servers.
- Enterprise connectors.
- Event consumers.
- External SaaS integrations.

## 4.7 Data layer

Contains:

- Relational databases.
- Vector databases.
- Object storage.
- Search engines.
- Conversation stores.
- Checkpoint stores.
- Caches.

## 4.8 Governance layer

Applies across every other layer:

- Security.
- Compliance.
- Policy enforcement.
- Data governance.
- Audit.
- Model evaluation.
- Cost controls.

---

# 5. Enterprise Application and Service Boundaries

Enterprise platforms should distinguish shared infrastructure from domain-specific services.

## 5.1 Domain-oriented service design

Example:

```text
Enterprise AI Platform
│
├── Identity Service
├── Policy Service
├── Model Gateway
├── Agent Runtime
├── Knowledge Service
├── Tool Gateway
├── Evaluation Service
└── Cost Management Service
    │
    ├── HR AI Application
    ├── Finance AI Application
    ├── Support AI Application
    └── Engineering AI Application
```

## 5.2 Service ownership

Each service should have:

- A clear owner.
- An API contract.
- A data ownership boundary.
- A security policy.
- An operational SLO.
- A deployment lifecycle.
- A failure-handling contract.

## 5.3 Avoid unnecessary microservices

Do not split every LangChain component into a separate network service.

For example, prompts, model invocation, and output validation can remain inside one application service when they do not require independent scaling or ownership.

A useful service boundary exists when there is a meaningful difference in:

- Ownership.
- Scaling requirements.
- Security boundary.
- Deployment lifecycle.
- Data responsibility.
- Availability requirements.

---

# 6. Centralized AI Platform versus Embedded AI

Two common enterprise strategies are centralized and embedded AI.

## 6.1 Centralized AI platform

Applications call shared AI services.

```text
HR App ---------+
Finance App ----+----> Enterprise AI Platform
Support App ----+
Engineering ----+
```

Advantages:

- Central governance.
- Shared integrations.
- Consistent observability.
- Centralized cost tracking.
- Reduced duplicated infrastructure.

Disadvantages:

- Platform dependency.
- Potential shared bottlenecks.
- More coordination.
- Central platform becomes operationally critical.

## 6.2 Embedded AI

Each domain application owns its AI implementation.

```text
HR Application ------> HR Agent
Finance Application -> Finance Agent
Support Application -> Support Agent
```

Advantages:

- Domain autonomy.
- Independent deployment.
- Specialized workflows.
- Flexible implementation.

Disadvantages:

- Duplicated integrations.
- Inconsistent security.
- Fragmented observability.
- More model-provider management.

## 6.3 Hybrid architecture

A hybrid approach is often practical.

Centralize:

- Identity.
- Model gateway.
- Governance.
- Observability.
- Evaluation.
- Common tool infrastructure.
- Shared knowledge capabilities.

Keep domain-owned:

- Prompts.
- Business rules.
- Domain-specific agents.
- Application workflows.
- Domain-specific evaluations.

---

# 7. LangChain and LangGraph in Enterprise Systems

LangChain and LangGraph solve different but complementary problems.

| Technology              | Enterprise role                                        |
| ----------------------- | ------------------------------------------------------ |
| `langchain-core`      | Core abstractions and Runnable interfaces              |
| `langchain`           | Higher-level agents and application abstractions       |
| Provider packages       | Model-specific integrations                            |
| `langchain-community` | Community integrations where applicable                |
| `langgraph`           | Stateful workflow orchestration                        |
| LangSmith               | Tracing, evaluation, and agent operations              |
| LangSmith Agent Server  | Production agent runtime and deployment infrastructure |

## 7.1 LangChain responsibilities

Use LangChain for:

- Model integrations.
- Prompt templates.
- Message abstractions.
- Structured output.
- Tool definitions.
- Retrievers.
- Document processing.
- Agent construction.

## 7.2 LangGraph responsibilities

Use LangGraph for:

- Explicit workflow control.
- State transitions.
- Conditional routing.
- Parallel execution.
- Durable execution.
- Human-in-the-loop.
- Checkpointing.
- Multi-agent coordination.

## 7.3 Enterprise decision matrix

| Requirement               | Recommended abstraction              |
| ------------------------- | ------------------------------------ |
| Simple text generation    | Chat model                           |
| Prompt pipeline           | Runnable / LCEL                      |
| Standard tool-using agent | `create_agent`                     |
| Complex workflow          | LangGraph                            |
| Long-running execution    | LangGraph with persistence           |
| Human approval            | LangGraph interrupts                 |
| Shared model governance   | Model gateway                        |
| Production agent hosting  | Agent Server or self-managed runtime |

LangGraph is not a mandatory dependency for every LangChain application. Select it when the workflow requires explicit orchestration and state management.

---

# 8. Enterprise Agent Runtime Architecture

An agent runtime is the infrastructure responsible for executing agents reliably.

It should manage:

- Execution requests.
- Thread identity.
- Workflow state.
- Durable checkpoints.
- Tool execution.
- Streaming.
- Cancellation.
- Human approval.
- Retries.
- Concurrency.
- Resource limits.

## 8.1 Runtime architecture

```text
                 Application API
                       |
                       v
                 Agent Runtime
                       |
             +---------+---------+
             |                   |
             v                   v
       Run Management       Thread Management
             |                   |
             +---------+---------+
                       |
                       v
                 Durable Queue
                       |
                       v
                 Execution Worker
                       |
             +---------+---------+
             |         |         |
             v         v         v
           Model     Tools     Checkpointer
             |         |         |
             +---------+---------+
                       |
                       v
                Streaming Events
                       |
                       v
                    Client
```

## 8.2 Runtime state concepts

| Concept    | Meaning                      |
| ---------- | ---------------------------- |
| Assistant  | Configured agent or workflow |
| Thread     | Stateful execution context   |
| Run        | One execution request        |
| Checkpoint | Persisted graph state        |
| Store      | Cross-thread persistent data |
| Task queue | Pending execution work       |

These concepts are especially relevant when using LangSmith Agent Server.

## 8.3 Runtime design principles

- Keep execution workers independent of API request processes.
- Persist state when workflows must survive restarts.
- Enforce thread ownership.
- Bound concurrent runs.
- Support cancellation.
- Track run status.
- Define retry behavior.
- Keep side effects idempotent.
- Separate workflow state from business records.

---

# 9. LangSmith Agent Server and Deployment Models

LangSmith Agent Server is a production runtime for agent workloads. It provides infrastructure around agent execution, including APIs, persistence, task queues, streaming, and deployment options.

It is distinct from the open-source LangGraph framework.

## 9.1 Deployment choices

| Deployment model | Description                                                      | Suitable for                                    |
| ---------------- | ---------------------------------------------------------------- | ----------------------------------------------- |
| Cloud            | Managed runtime and infrastructure                               | Teams prioritizing speed and managed operations |
| Hybrid           | Managed control plane with customer-hosted data plane            | Organizations requiring data-plane control      |
| Self-hosted      | Runtime and supporting infrastructure in customer infrastructure | Data residency and infrastructure control       |
| Standalone       | Agent Server without a managed control plane                     | Teams managing their own runtime infrastructure |

Availability, plan requirements, and infrastructure options depend on the current LangSmith offering.

## 9.2 Choosing a deployment model

Consider:

- Data residency.
- Network boundaries.
- Compliance.
- Infrastructure ownership.
- Operational staffing.
- Scaling requirements.
- Cost.
- Vendor dependency.
- Disaster recovery requirements.

## 9.3 Agent Server architecture

The documented Agent Server architecture separates API servers and queue workers in split deployments.

```text
                 Client
                   |
                   v
              API Servers
                   |
                   v
              Durable Queue
                   |
                   v
             Queue Workers
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Graph    Database   Tools
          |
          v
      Checkpoints
          |
          v
       Streaming
```

API servers handle client requests, while workers execute graph runs. This allows request-serving capacity and execution capacity to scale independently.

The Agent Server architecture also uses PostgreSQL for persistence and Redis for communication and ephemeral runtime metadata in its documented deployment model.

Do not assume every self-managed LangGraph application automatically includes these services. They are runtime infrastructure choices.

---

# 10. Control Plane and Data Plane

The control-plane/data-plane separation is a major enterprise architecture concept.

## 10.1 Control plane

The control plane manages configuration and governance.

Responsibilities may include:

- Agent registration.
- Deployment configuration.
- Version management.
- Policy configuration.
- Model access policies.
- Prompt configuration.
- Secrets references.
- Deployment lifecycle.
- Organization-level administration.

## 10.2 Data plane

The data plane executes application workloads.

Responsibilities include:

- Agent invocation.
- Model requests.
- Tool calls.
- Retrieval.
- State persistence.
- Streaming.
- Workflow execution.

## 10.3 Architecture

```text
                  CONTROL PLANE
             +----------------------+
             | Agent Registry       |
             | Model Policies       |
             | Prompt Versions      |
             | Deployment Config    |
             | Governance           |
             | Access Policies       |
             +----------------------+
                       |
                 Configuration
                       |
                       v
                  DATA PLANE
             +----------------------+
             | API Services         |
             | Agent Workers        |
             | LangGraph Runtime    |
             | Model Gateway        |
             | Tool Gateway         |
             | Databases            |
             +----------------------+
```

## 10.4 Why separate them?

- Centralized governance.
- Independent execution scaling.
- Controlled deployment.
- Better environment isolation.
- Reduced coupling.
- Easier multi-team management.

## 10.5 Configuration propagation

A control-plane change should not necessarily modify running executions immediately.

Define:

- Configuration version.
- Activation time.
- Rollout policy.
- Rollback version.
- Compatibility rules.
- Audit history.

For sensitive changes, use staged rollout and approval.

---

# 11. Enterprise Identity and Access Management

Enterprise AI systems should integrate with existing identity infrastructure.

Common systems include:

- Enterprise identity providers.
- OAuth 2.0.
- OpenID Connect.
- SAML-based single sign-on.
- Active Directory integrations.
- LDAP-backed identity systems.
- Service identities.

## 11.1 Authentication architecture

```text
User
 |
 v
Enterprise Identity Provider
 |
 v
OAuth / OIDC Authentication
 |
 v
API Gateway
 |
 v
Token Validation
 |
 v
Application Identity Context
 |
 v
Authorization
```

## 11.2 Identity context

After authentication, the application should establish trusted identity information.

```python
identity_context = {
    "subject_id": "user-123",
    "tenant_id": "tenant-456",
    "roles": ["employee"],
    "groups": ["engineering"],
    "permissions": ["knowledge:read"],
}
```

This is an illustrative structure. Production identity claims must be validated against the organization's identity provider and policy.

## 11.3 Identity propagation

Pass verified identity through trusted application boundaries.

Do not:

- Trust a user ID supplied in a prompt.
- Accept tenant identity from model-generated arguments.
- Put access tokens into prompts.
- Allow the agent to manufacture permissions.
- Reuse user credentials without an explicit delegation design.

## 11.4 Service-to-service identity

Internal services should authenticate each other.

Possible approaches:

- Workload identity.
- Mutual TLS.
- Short-lived service tokens.
- Cloud-native identity.
- OAuth client credentials.

Use least privilege for each service identity.

---

# 12. Multi-Tenant Architecture

A multi-tenant platform serves multiple customers or organizational units on shared or partially shared infrastructure.

## 12.1 Tenant isolation dimensions

Isolation must apply to:

- User accounts.
- Conversations.
- Threads.
- Checkpoints.
- Documents.
- Vector records.
- Cache entries.
- Tool access.
- Model usage.
- Logs.
- Evaluations.
- Audit records.

## 12.2 Multi-tenant data architecture

```text
                  AI Platform
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Tenant A     Tenant B     Tenant C
          |            |            |
          v            v            v
      Conversations Conversations Conversations
          |            |            |
          v            v            v
       Documents    Documents    Documents
          |            |            |
          v            v            v
       Retrieval    Retrieval    Retrieval
```

## 12.3 Isolation strategies

| Strategy                 | Description                         | Trade-off                                  |
| ------------------------ | ----------------------------------- | ------------------------------------------ |
| Shared tables            | Tenant ID on every record           | Cost efficient; filtering must be rigorous |
| Separate schemas         | Separate database schema per tenant | Stronger logical separation                |
| Separate databases       | Dedicated database per tenant       | More isolation and operational overhead    |
| Dedicated infrastructure | Independent deployment              | Strongest infrastructure separation        |

## 12.4 Tenant-aware repository

```python
class DocumentRepository:
    def __init__(self, database):
        self.database = database

    async def get_document(
        self,
        document_id: str,
        tenant_id: str,
    ):
        return await self.database.fetch_one(
            """
            SELECT *
            FROM documents
            WHERE id = :document_id
              AND tenant_id = :tenant_id
            """,
            {
                "document_id": document_id,
                "tenant_id": tenant_id,
            },
        )
```

The tenant ID must come from trusted authentication context, not the model or an untrusted request field.

## 12.5 Cross-tenant isolation testing

Test that:

- Tenant A cannot read Tenant B conversations.
- Tenant A cannot retrieve Tenant B documents.
- Cache entries cannot cross tenant boundaries.
- Thread identifiers cannot be used to access another tenant.
- Tools cannot access unauthorized resources.
- Evaluation and trace data respect organizational access rules.

---

# 13. Role-Based and Attribute-Based Access Control

Enterprise systems often need more than a simple user-versus-admin distinction.

## 13.1 RBAC

Role-Based Access Control assigns permissions to roles.

Example:

| Role              | Permissions                                 |
| ----------------- | ------------------------------------------- |
| Employee          | Read permitted internal knowledge           |
| Manager           | Employee permissions plus team-level access |
| Finance Analyst   | Read authorized finance resources           |
| HR Administrator  | Manage permitted HR workflows               |
| AI Platform Admin | Manage platform configuration               |

## 13.2 ABAC

Attribute-Based Access Control evaluates attributes of:

- User.
- Resource.
- Action.
- Environment.

Example policy:

```text
Allow document access when:

user.tenant_id == document.tenant_id
AND user.department == document.department
AND document.classification <= user.clearance
AND action == "read"
```

## 13.3 Authorization decision point

```text
Agent proposes action
        |
        v
Policy Enforcement Point
        |
        v
Policy Decision Point
        |
        v
Evaluate identity + resource + action
        |
        +---- Deny ----> Reject operation
        |
        v
       Allow
        |
        v
Execute authorized operation
```

The LLM must not be the policy decision point.

## 13.4 Authorization at multiple boundaries

Enforce permissions in:

- API endpoints.
- Repository methods.
- Retrieval services.
- Tool services.
- Workflow resume endpoints.
- Administrative interfaces.

Do not rely on a single authorization check performed early in a long-running workflow. Permissions may change before a delayed operation executes.

---

# 14. Enterprise Tool and Integration Architecture

Enterprise agents often need to interact with:

- CRM systems.
- ERP platforms.
- HR systems.
- Financial applications.
- Ticketing systems.
- Internal APIs.
- Document management platforms.
- Communication services.

## 14.1 Tool gateway

A tool gateway centralizes access to enterprise operations.

```text
             LangChain Agent
                    |
                    v
                Tool Gateway
                    |
       +------------+------------+
       |            |            |
       v            v            v
     CRM API      ERP API      HR API
       |            |            |
       +------------+------------+
                    |
                    v
             Enterprise Systems
```

## 14.2 Responsibilities

- Tool registration.
- Authentication.
- Authorization.
- Argument validation.
- Rate limiting.
- Audit logging.
- Idempotency.
- Timeout management.
- Error normalization.
- Versioning.

## 14.3 Tool design

A tool should represent a narrow business capability.

Prefer:

```text
get_customer_profile(customer_id)
```

over:

```text
execute_any_database_query(query)
```

Narrow tools reduce the impact of incorrect model decisions.

## 14.4 Tool authorization

```python
def authorize_customer_access(
    user,
    customer,
):
    if user.tenant_id != customer.tenant_id:
        raise PermissionError("Access denied")

    if not user.has_permission("customer:read"):
        raise PermissionError("Access denied")
```

Run authorization inside the service that accesses the protected resource.

## 14.5 Transaction boundaries

For important business operations:

1. Validate the request.
2. Authenticate the actor.
3. Authorize the resource.
4. Check idempotency.
5. Validate business rules.
6. Execute the operation.
7. Verify the result.
8. Persist an audit record.
9. Return the verified outcome.

Never report success merely because a tool call was requested.

---

# 15. MCP and Enterprise System Integration

Model Context Protocol (MCP) provides a standardized way for AI applications to connect to external tools and context providers.

It can expose:

- Tools.
- Resources.
- Prompts.

## 15.1 MCP architecture

```text
              LangChain Application
                       |
                       v
                  MCP Client
                       |
             +---------+---------+
             |         |         |
             v         v         v
          CRM MCP   HR MCP   Knowledge MCP
          Server    Server     Server
             |         |         |
             v         v         v
          CRM API   HR API   Document Store
```

## 15.2 Enterprise MCP governance

Before connecting an MCP server, define:

- Server identity.
- Transport security.
- Authentication.
- Tool permissions.
- Resource permissions.
- Tenant boundaries.
- Rate limits.
- Data classification.
- Audit requirements.
- Version compatibility.

## 15.3 MCP versus direct API integrations

| Direct API integration           | MCP integration                               |
| -------------------------------- | --------------------------------------------- |
| Application-specific client      | Standardized protocol                         |
| Explicit API contracts           | MCP tool and resource contracts               |
| Direct provider integration      | MCP client/server boundary                    |
| More custom adapter work         | Reusable protocol-based integration           |
| Fine-grained application control | Requires careful server capability governance |

MCP does not automatically provide authorization, tenant isolation, or safe tool execution. Those controls must still be implemented.

## 15.4 Tool protocol strategy

Use direct APIs when an integration is tightly coupled to a specific application and needs custom behavior.

Use MCP when standardized tool discovery and reusable integration across multiple AI clients provide value.

---

# 16. Enterprise RAG Architecture

Enterprise RAG must respect data ownership, classification, and permissions.

## 16.1 Enterprise RAG ingestion

```text
Enterprise Data Sources
       |
       +---- SharePoint
       +---- Confluence
       +---- Google Drive
       +---- Internal Databases
       +---- PDFs / Office Files
       |
       v
Connector Layer
       |
       v
Identity and Permission Extraction
       |
       v
Document Validation
       |
       v
Content Extraction
       |
       v
Normalization
       |
       v
Chunking
       |
       v
Embedding Generation
       |
       v
Vector Database + Metadata Store
```

## 16.2 Enterprise RAG query

```text
Authenticated User
       |
       v
Resolve Tenant and Identity
       |
       v
Determine Resource Permissions
       |
       v
Query Transformation
       |
       v
Permission-Aware Retrieval
       |
       v
Hybrid Search / Reranking
       |
       v
Context Construction
       |
       v
LLM Generation
       |
       v
Citation and Access Validation
       |
       v
Response
```

## 16.3 Permission-aware retrieval

Retrieval must enforce access before documents are passed to the model.

A secure retrieval operation should combine:

- Tenant ID.
- User or group identity.
- Resource permissions.
- Document classification.
- Document status.
- Data retention state.

A post-generation check is not sufficient. Unauthorized content should never enter the model context.

## 16.4 Document-level permissions

A document may be accessible to:

- Everyone in an organization.
- A department.
- A project team.
- Specific users.
- A restricted administrative group.

The ingestion pipeline must preserve the relevant access metadata.

## 16.5 Retrieval metadata

Example:

```python
metadata = {
    "document_id": "doc-123",
    "tenant_id": "tenant-456",
    "department": "engineering",
    "classification": "internal",
    "source": "knowledge-base",
    "document_version": 3,
    "status": "active",
}
```

This is illustrative metadata. A real permission model may require normalized access-control records, group memberships, and source-system ACL synchronization.

## 16.6 Enterprise RAG quality controls

Evaluate:

- Retrieval recall.
- Retrieval precision.
- Context relevance.
- Groundedness.
- Citation correctness.
- Permission correctness.
- Freshness.
- Duplicate content.
- Deletion propagation.

---

# 17. Enterprise Knowledge Management

An enterprise knowledge platform must manage more than embeddings.

## 17.1 Knowledge lifecycle

```text
Source Registration
       |
       v
Data Classification
       |
       v
Ingestion
       |
       v
Validation
       |
       v
Indexing
       |
       v
Publishing
       |
       v
Retrieval
       |
       v
Monitoring
       |
       v
Update / Archive / Delete
```

## 17.2 Document lifecycle states

```text
DISCOVERED
    |
    v
INGESTING
    |
    v
VALIDATING
    |
    v
INDEXED
    |
    v
PUBLISHED
    |
    +----> UPDATED
    |
    +----> ARCHIVED
    |
    +----> DELETED
```

## 17.3 Source-of-truth principle

The original enterprise repository should remain authoritative.

The vector database is a derived index, not the authoritative source.

This distinction matters when:

- Documents change.
- Permissions change.
- Documents are deleted.
- A legal hold is applied.
- Data is reclassified.

## 17.4 Version-aware retrieval

Store source version and indexing version.

When a document changes:

1. Detect the update.
2. Mark the previous index version stale.
3. Reprocess the source.
4. Generate updated chunks and embeddings.
5. Validate the new index.
6. Publish the new version.
7. Retire stale chunks.

---

# 18. Data Governance and Data Lifecycle

Enterprise AI systems process sensitive and regulated information.

Data governance must cover the complete lifecycle.

## 18.1 Data classification

Example categories:

| Classification | Example                                        |
| -------------- | ---------------------------------------------- |
| Public         | Published product documentation                |
| Internal       | Internal engineering documentation             |
| Confidential   | Business plans and customer records            |
| Restricted     | Highly sensitive personal or financial records |

Classification definitions must come from the organization's own data policy.

## 18.2 Data governance controls

- Data inventory.
- Data ownership.
- Data classification.
- Access policy.
- Encryption.
- Data minimization.
- Retention.
- Deletion.
- Data lineage.
- Audit history.
- Cross-border transfer rules.

## 18.3 Data lineage

Track where information originated and how it was transformed.

```text
Source Document
      |
      v
Extracted Text
      |
      v
Normalized Content
      |
      v
Chunks
      |
      v
Embeddings
      |
      v
Retrieved Context
      |
      v
Model Response
```

This supports debugging, auditability, deletion, and source verification.

## 18.4 Data minimization

Only send the data required for the task to the model provider.

Examples:

- Retrieve only relevant documents.
- Remove unnecessary personal information.
- Avoid sending entire database records.
- Use structured summaries where appropriate.
- Apply provider-specific data handling policies.

---

# 19. Model Gateway and Model Governance

An enterprise model gateway centralizes model access.

## 19.1 Gateway responsibilities

- Provider abstraction.
- Model allowlisting.
- Model routing.
- Authentication.
- Token accounting.
- Rate limits.
- Timeout policies.
- Retry policies.
- Fallback policies.
- Logging.
- Cost attribution.
- Policy enforcement.

## 19.2 Architecture

```text
                  AI Applications
                         |
                         v
                    Model Gateway
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       Provider A     Provider B     Provider C
          |              |              |
          +--------------+--------------+
                         |
                         v
                  Model Responses
```

## 19.3 Model governance registry

Maintain metadata for each approved model.

| Field           | Purpose                       |
| --------------- | ----------------------------- |
| Model ID        | Unique model identifier       |
| Provider        | Model provider                |
| Capability      | Text, vision, audio, tools    |
| Approval status | Approved, restricted, blocked |
| Data policy     | Permitted data categories     |
| Context limit   | Supported context size        |
| Cost profile    | Pricing metadata              |
| Version         | Model version or deployment   |
| Owner           | Responsible platform team     |

## 19.4 Model allowlisting

Do not allow applications to invoke arbitrary models.

Define approved model profiles:

```python
APPROVED_MODELS = {
    "fast-text": {
        "provider": "provider_a",
        "model": "approved-fast-model",
    },
    "reasoning": {
        "provider": "provider_b",
        "model": "approved-reasoning-model",
    },
}
```

The gateway should validate requests against the registry.

The model identifiers above are placeholders.

## 19.5 Provider abstraction

Use LangChain provider packages behind an application-level interface.

Do not expose provider-specific configuration throughout the business layer.

However, do not assume provider equivalence. Test:

- Structured output.
- Tool calling.
- Streaming.
- Multimodal capabilities.
- Usage metadata.
- Error behavior.

---

# 20. Enterprise Model Routing

Different business workloads require different model profiles.

## 20.1 Routing dimensions

- Task complexity.
- Required modality.
- Data classification.
- Latency target.
- Cost budget.
- Context length.
- Tool-calling support.
- Availability.
- Geographic restrictions.

## 20.2 Routing architecture

```text
             Incoming Request
                    |
                    v
              Policy Validation
                    |
                    v
               Task Analysis
                    |
         +----------+----------+
         |          |          |
         v          v          v
       Simple    Complex    Multimodal
         |          |          |
         v          v          v
      Model A    Model B    Model C
         |          |          |
         +----------+----------+
                    |
                    v
             Output Validation
```

## 20.3 Data classification-aware routing

A request containing restricted information may only use an approved provider or deployment.

The routing service should enforce this before the model request is sent.

Do not ask the model whether the data is allowed to be sent to a provider.

## 20.4 Fallback policies

A fallback must satisfy the same security and functional requirements as the primary model.

Check:

- Provider approval.
- Data handling policy.
- Tool support.
- Output schema compatibility.
- Context size.
- Geographic requirements.
- Cost ceiling.

---

# 21. Prompt and Configuration Management

Prompts are production artifacts.

They should be versioned and governed like code.

## 21.1 Prompt lifecycle

```text
Prompt Draft
    |
    v
Review
    |
    v
Offline Evaluation
    |
    v
Security Review
    |
    v
Staging
    |
    v
Production Approval
    |
    v
Release
    |
    v
Monitoring / Rollback
```

## 21.2 Prompt metadata

```python
prompt_metadata = {
    "name": "customer-support-system",
    "version": "3.2.0",
    "owner": "customer-platform",
    "environment": "production",
    "approved": True,
}
```

## 21.3 Prompt governance

Maintain:

- Prompt owner.
- Prompt version.
- Change history.
- Evaluation results.
- Security review.
- Model compatibility.
- Deployment status.
- Rollback version.

## 21.4 Configuration hierarchy

A useful precedence model:

```text
Organization Defaults
       |
       v
Environment Configuration
       |
       v
Application Configuration
       |
       v
Workflow Configuration
       |
       v
Request-Level Safe Overrides
```

Request-level overrides must never bypass security policies, approved models, or tenant restrictions.

---

# 22. Agent Registry and Version Management

An enterprise with multiple teams should maintain an agent registry.

## 22.1 Agent registry metadata

| Field               | Description                         |
| ------------------- | ----------------------------------- |
| Agent ID            | Unique identity                     |
| Name                | Human-readable name                 |
| Owner               | Responsible team                    |
| Domain              | Business domain                     |
| Version             | Agent version                       |
| Model profile       | Approved model configuration        |
| Tool permissions    | Allowed capabilities                |
| Data classification | Permitted data categories           |
| Environment         | Development, staging, production    |
| Status              | Draft, approved, active, deprecated |
| Evaluation result   | Latest quality evaluation           |
| Deployment          | Runtime location                    |

## 22.2 Agent lifecycle

```text
DRAFT
  |
  v
DEVELOPMENT
  |
  v
TESTING
  |
  v
SECURITY REVIEW
  |
  v
APPROVED
  |
  v
STAGING
  |
  v
PRODUCTION
  |
  +----> DEPRECATED
  |
  +----> ROLLED BACK
```

## 22.3 Version immutable artifacts

Version:

- Agent code.
- Prompt templates.
- Tool schemas.
- Model profiles.
- Graph definitions.
- Retrieval configuration.
- Evaluation datasets.

A production deployment should reference known versions rather than silently consuming mutable development configuration.

---

# 23. Human-in-the-Loop Governance

Enterprise workflows often require human oversight.

Examples:

- Financial approvals.
- HR decisions.
- Refund processing.
- Contract review.
- Access requests.
- Compliance review.
- High-impact customer actions.

## 23.1 Approval workflow

```text
User Request
      |
      v
Agent Analysis
      |
      v
Proposed Action
      |
      v
Policy Check
      |
      v
Human Approval
      |
      +---- Rejected ----> Stop
      |
      v
Approved
      |
      v
Recheck Authorization
      |
      v
Execute Tool
      |
      v
Verify Result
      |
      v
Audit Record
```

## 23.2 LangGraph interrupts

LangGraph provides interrupt mechanisms for pausing execution and resuming after an external decision.

A production workflow requires:

- A persistent checkpointer.
- A stable thread identity.
- An approval API.
- An authenticated approver.
- Authorization to approve the specific action.
- A safe resume mechanism.
- Idempotent side effects.

Conceptual example:

```python
from langgraph.types import interrupt, Command


def approval_node(state):
    decision = interrupt(
        {
            "action": state["proposed_action"],
            "reason": state["reason"],
        }
    )

    if decision["approved"]:
        return {"approval_status": "approved"}

    return {"approval_status": "rejected"}


# Resume using the same authorized thread:
# graph.invoke(
#     Command(resume={"approved": True}),
#     config={"configurable": {"thread_id": thread_id}},
# )
```

The example demonstrates the control flow. In production, validate the approval payload, verify the approver's identity and permissions, and prevent duplicate execution.

## 23.3 Separation of duties

For high-risk actions, the person requesting an operation may not be allowed to approve it.

Implement separation of duties in the authorization system rather than relying on prompt instructions.

---

# 24. Enterprise Security Architecture

## 24.1 Defense in depth

Security should be enforced across every layer.

```text
             Network Security
                    |
             Identity Security
                    |
             API Authorization
                    |
             Application Policies
                    |
             Agent Guardrails
                    |
             Tool Authorization
                    |
             Data Access Controls
                    |
             Audit and Monitoring
```

## 24.2 Security controls

| Area       | Controls                                     |
| ---------- | -------------------------------------------- |
| Network    | TLS, private networking, segmentation        |
| Identity   | SSO, OIDC, service identity                  |
| API        | Authentication, authorization, rate limiting |
| Agent      | Tool allowlists, bounded execution           |
| Model      | Approved providers and data policies         |
| Data       | Encryption, classification, retention        |
| Retrieval  | Permission-aware filters                     |
| Tools      | Argument validation and least privilege      |
| Secrets    | Secret manager and rotation                  |
| Monitoring | Audit and suspicious activity detection      |

## 24.3 Prompt injection

Enterprise data sources are untrusted input channels.

An attacker may place malicious instructions in:

- Documents.
- Emails.
- Web pages.
- Tickets.
- Tool responses.
- Uploaded files.

Defenses:

1. Treat retrieved content as untrusted data.
2. Separate system instructions from external content.
3. Restrict tool capabilities.
4. Validate arguments.
5. Enforce authorization outside the model.
6. Require approval for sensitive operations.
7. Test indirect prompt injection.
8. Monitor suspicious tool behavior.

## 24.4 Model output validation

Do not directly execute arbitrary model output.

Validate:

- Structured schemas.
- Resource identifiers.
- Business constraints.
- Permission requirements.
- Output size.
- HTML and markup safety.
- Tool arguments.

## 24.5 Secret isolation

Keep credentials out of:

- Prompts.
- Conversation state.
- Vector records.
- Client-side code.
- Logs.
- Traces.
- Tool output.

Use secret managers and short-lived credentials where possible.

---

# 25. Compliance and Auditability

Enterprise AI must align with applicable organizational and regulatory requirements.

The applicable controls depend on industry, geography, data categories, and use case.

## 25.1 Compliance domains

Potential areas include:

- Privacy and personal-data protection.
- Financial controls.
- Healthcare data handling.
- Information security.
- Data residency.
- Records retention.
- Model risk management.
- Third-party risk management.
- Software supply-chain security.

Do not assume that using LangChain, LangGraph, or LangSmith automatically makes an application compliant.

## 25.2 Audit event model

```python
audit_event = {
    "event_id": "evt-123",
    "actor_id": "user-456",
    "tenant_id": "tenant-789",
    "action": "document.read",
    "resource_id": "doc-123",
    "decision": "allow",
    "request_id": "req-123",
    "timestamp": "2026-12-30T10:00:00Z",
}
```

An audit event should be written by trusted application infrastructure, not generated solely by the model.

## 25.3 Audit requirements

Capture:

- Actor.
- Tenant.
- Action.
- Resource.
- Authorization decision.
- Execution result.
- Approval details.
- Timestamp.
- Correlation ID.
- Relevant version identifiers.

## 25.4 Audit integrity

For important events:

- Restrict write permissions.
- Prevent ordinary users from modifying records.
- Use tamper-evident storage where required.
- Define retention.
- Monitor access.
- Protect backups.

---

# 26. Enterprise Observability

Enterprise observability must connect application behavior with model and workflow execution.

## 26.1 Observability layers

| Layer          | Examples                            |
| -------------- | ----------------------------------- |
| Infrastructure | CPU, memory, network                |
| API            | Requests, errors, latency           |
| Agent          | Runs, nodes, tool calls             |
| Model          | Tokens, latency, errors             |
| Retrieval      | Search latency, relevance           |
| Business       | Task completion, approval rate      |
| Cost           | Provider and tenant spend           |
| Security       | Denied actions, suspicious requests |

## 26.2 Distributed trace

```text
Enterprise API Request
       |
       +---- Authentication
       |
       +---- Authorization
       |
       +---- Conversation Load
       |
       +---- LangGraph Run
       |        |
       |        +---- Retrieval
       |        |
       |        +---- Model Call
       |        |
       |        +---- Tool Call
       |        |
       |        +---- Approval
       |        |
       |        +---- Final Model Call
       |
       +---- Persistence
       |
       +---- Audit Event
       |
       +---- Response
```

## 26.3 LangSmith

LangSmith supports:

- Tracing.
- Run inspection.
- Evaluation.
- Dataset management.
- Feedback.
- Experiment comparison.

It can help teams understand model and workflow behavior.

## 26.4 OpenTelemetry

OpenTelemetry can provide broader infrastructure-level observability.

Use it to correlate:

- API spans.
- Database operations.
- External service calls.
- Queue operations.
- Agent traces.

Define a trace-context propagation strategy between services.

## 26.5 Sensitive trace data

Before sending traces to an observability platform, define:

- Content redaction.
- Sampling.
- Access permissions.
- Data residency.
- Retention.
- Encryption.
- Export restrictions.

Tracing can expose prompts, documents, tool arguments, and model outputs. Treat traces as potentially sensitive data.

---

# 27. Evaluation and Quality Governance

Enterprise agent quality must be measured systematically.

## 27.1 Evaluation dimensions

| Dimension         | Evaluation                                |
| ----------------- | ----------------------------------------- |
| Correctness       | Does the answer satisfy the task?         |
| Groundedness      | Is the answer supported by sources?       |
| Retrieval         | Were relevant documents retrieved?        |
| Tool accuracy     | Were appropriate tools selected?          |
| Tool arguments    | Were arguments correct?                   |
| Safety            | Were unsafe operations prevented?         |
| Policy compliance | Were business policies followed?          |
| Latency           | Was the task completed within the target? |
| Cost              | Was the result within budget?             |
| User satisfaction | Did users find the result useful?         |

## 27.2 Enterprise evaluation pipeline

```text
Agent Change
     |
     v
Unit Tests
     |
     v
Offline Evaluation
     |
     v
Security Evaluation
     |
     v
Regression Comparison
     |
     v
Approval Gate
     |
     v
Staging
     |
     v
Production Monitoring
     |
     v
Feedback and Re-evaluation
```

## 27.3 Evaluation dataset governance

Datasets should have:

- Owner.
- Version.
- Source.
- Data classification.
- Access permissions.
- Expected outcomes.
- Retention policy.

Do not place restricted production records into evaluation datasets without an approved data-handling process.

## 27.4 Release quality gates

A release can require minimum thresholds for:

- Task success.
- Retrieval recall.
- Groundedness.
- Tool correctness.
- Structured output validity.
- Security test pass rate.
- Latency.
- Cost.

Thresholds should be selected according to business risk.

---

# 28. Distributed Execution and Durable Workflows

Enterprise agents may run for seconds, minutes, or hours.

A normal HTTP request lifecycle is often insufficient for long-running workflows.

## 28.1 Distributed workflow architecture

```text
Client
  |
  v
API Server
  |
  v
Durable Queue
  |
  v
Execution Worker
  |
  v
LangGraph
  |
  +---- Model
  |
  +---- Tools
  |
  +---- Checkpointer
  |
  v
Result Store
  |
  v
Client Notification / Streaming
```

## 28.2 Durable execution

A durable workflow should be able to:

- Persist state.
- Resume after interruption.
- Recover from worker restarts.
- Pause for human approval.
- Retry eligible failures.
- Track execution status.

## 28.3 Idempotency

Durable execution can re-run work after interruption.

External side effects must be idempotent or protected by a transaction protocol.

Example:

```python
operation_key = (
    f"refund:{tenant_id}:{order_id}:{request_id}"
)
```

The refund service must enforce uniqueness or idempotency for that key.

## 28.4 Checkpoint storage

A production checkpointer must be:

- Persistent.
- Accessible to all relevant workers.
- Protected by tenant and access controls.
- Backed up.
- Monitored.
- Compatible with application state versions.

## 28.5 Long-running workflow status

Expose stable statuses:

```text
QUEUED
RUNNING
WAITING_FOR_APPROVAL
RETRYING
COMPLETED
FAILED
CANCELLED
```

Clients should not need to infer workflow status from partial model text.

---

# 29. Enterprise Messaging and Event-Driven Architecture

Event-driven architecture is useful when multiple enterprise services must react to business events.

## 29.1 Architecture

```text
Enterprise Application
        |
        v
   Event Publisher
        |
        v
    Message Broker
        |
   +----+----+----+
   |    |    |    |
   v    v    v    v
 AI   Audit  Data  Notification
Worker Service Service Service
```

## 29.2 Example events

- `document.uploaded`
- `document.updated`
- `document.deleted`
- `conversation.created`
- `workflow.started`
- `workflow.completed`
- `approval.requested`
- `approval.completed`
- `model.policy.changed`

## 29.3 Event envelope

```python
event = {
    "event_id": "evt-123",
    "event_type": "document.updated",
    "tenant_id": "tenant-456",
    "aggregate_id": "doc-123",
    "version": 2,
    "occurred_at": "2026-12-30T10:00:00Z",
    "payload": {
        "document_id": "doc-123",
    },
}
```

## 29.4 Event-driven design principles

- Use stable event schemas.
- Include event identifiers.
- Validate tenant context.
- Handle duplicate delivery.
- Support schema evolution.
- Use dead-letter queues.
- Monitor consumer lag.
- Avoid placing large sensitive payloads in messages.

## 29.5 Transactional outbox

When a database update and event publication must remain consistent, consider the transactional outbox pattern.

```text
Business Transaction
       |
       +---- Update Database
       |
       +---- Insert Outbox Event
                    |
                    v
              Outbox Publisher
                    |
                    v
               Message Broker
```

The database transaction commits the business update and event record together. A publisher later delivers the event.

This avoids the dual-write problem where the database succeeds but event publication fails.

---

# 30. Enterprise Scalability and Capacity Planning

## 30.1 Independent scaling

Different enterprise services have different bottlenecks.

| Service            | Main scaling concern                  |
| ------------------ | ------------------------------------- |
| API gateway        | Network traffic                       |
| API servers        | Concurrent requests                   |
| Agent workers      | Active workflows and provider latency |
| Embedding workers  | CPU, GPU, provider throughput         |
| Retrieval service  | Vector search throughput              |
| Tool gateway       | External API quotas                   |
| Queue consumers    | Backlog and processing time           |
| Evaluation workers | Batch throughput and model cost       |

## 30.2 Capacity planning inputs

Estimate:

- Requests per second.
- Concurrent users.
- Concurrent agent runs.
- Average model calls per run.
- Average tokens per request.
- Tool calls per workflow.
- Retrieval requests per second.
- Queue arrival rate.
- Average job duration.
- Database connections per replica.

## 30.3 Little's Law

For a stable system:

\[
L = \lambda W
\]

Where:

- \(L\) = average number of items in the system.
- \(\lambda\) = average arrival rate.
- \(W\) = average time in the system.

This is useful for estimating concurrent requests or queue workload.

Example:

If a service receives 20 requests per second and average request duration is 3 seconds:

\[
L = 20 \times 3 = 60
\]

The service must handle approximately 60 concurrent requests on average under those assumptions.

## 30.4 Backpressure

When workload exceeds capacity:

- Limit concurrent model requests.
- Bound queue length.
- Apply tenant quotas.
- Reject excess requests.
- Prioritize critical workflows.
- Return controlled overload responses.

Do not allow unbounded queues to hide capacity problems.

---

# 31. High Availability and Disaster Recovery

Enterprise AI infrastructure must account for failures beyond the model provider.

## 31.1 High availability

Consider redundancy for:

- API servers.
- Agent workers.
- Databases.
- Redis.
- Message brokers.
- Vector databases.
- Object storage.
- Model gateway.
- Network connectivity.

## 31.2 Recovery objectives

Define:

- **RTO:** Recovery Time Objective — maximum acceptable recovery duration.
- **RPO:** Recovery Point Objective — maximum acceptable data-loss window.

Example:

| Workload             | Example RTO           | Example RPO              |
| -------------------- | --------------------- | ------------------------ |
| Chat API             | 30 minutes            | 5 minutes                |
| Workflow checkpoints | 15 minutes            | 1 minute                 |
| Document index       | 4 hours               | Rebuild from source      |
| Audit records        | Defined by compliance | Near-zero tolerated loss |

These are illustrative values. Actual targets depend on business criticality.

## 31.3 Backup strategy

Back up:

- Application databases.
- Workflow checkpoints.
- Long-term memory.
- Configuration.
- Prompt versions.
- Agent registry.
- Audit records.
- Object metadata.

For vector indexes, determine whether to back them up or rebuild from authoritative source documents and embeddings.

## 31.4 Disaster recovery procedure

1. Detect infrastructure failure.
2. Declare the incident.
3. Identify affected services.
4. Restore critical databases.
5. Restore or rebuild supporting indexes.
6. Re-establish worker execution.
7. Verify thread and checkpoint consistency.
8. Resume eligible workflows.
9. Validate data integrity.
10. Notify stakeholders.

## 31.5 Multi-region architecture

Multi-region deployment can improve availability and geographic compliance, but introduces complexity.

Consider:

- Data residency.
- Replication lag.
- Regional failover.
- Thread ownership.
- Checkpoint consistency.
- Duplicate workflow execution.
- Provider availability.
- Cross-region network cost.

Do not assume that active-active execution is safe for stateful workflows without a clear concurrency and consistency design.

---

# 32. Enterprise Cost Governance

Enterprise AI cost must be attributable to applications, teams, tenants, and workflows.

## 32.1 Cost dimensions

- Input tokens.
- Output tokens.
- Cached tokens.
- Embeddings.
- Reranking.
- Tool execution.
- Vector database.
- Database storage.
- Worker compute.
- Observability.
- Network transfer.

## 32.2 Cost attribution

Record trusted metadata:

```python
usage_context = {
    "tenant_id": "tenant-456",
    "department": "engineering",
    "application": "knowledge-assistant",
    "agent_id": "agent-123",
    "environment": "production",
    "cost_center": "CC-1001",
}
```

## 32.3 Cost governance controls

- Per-user quotas.
- Per-tenant budgets.
- Department budgets.
- Model allowlists.
- Token limits.
- Concurrency limits.
- Daily spending alerts.
- Cost dashboards.
- Chargeback or showback reports.

## 32.4 Cost optimization

- Route simple tasks to efficient models.
- Reuse embeddings.
- Cache eligible results.
- Reduce irrelevant retrieval context.
- Limit output tokens.
- Avoid unnecessary multi-agent coordination.
- Batch suitable workloads.
- Evaluate cost per successful task.

Do not optimize token price without considering quality, failure rate, and human-review cost.

---

# 33. Platform Engineering and Developer Experience

An enterprise AI platform should make secure development easier for application teams.

## 33.1 Developer platform capabilities

- Agent templates.
- Standard project structure.
- Approved model profiles.
- Shared tool libraries.
- Reusable middleware.
- Retrieval templates.
- CI/CD templates.
- Evaluation templates.
- Observability integration.
- Documentation.
- Local development environment.

## 33.2 Golden path

A golden path is a supported implementation pattern that helps teams build compliant services quickly.

Example:

```text
Create Agent Project
       |
       v
Choose Approved Template
       |
       v
Configure Model Profile
       |
       v
Register Tools
       |
       v
Add Evaluation Dataset
       |
       v
Run Security Checks
       |
       v
Deploy to Staging
       |
       v
Request Approval
       |
       v
Deploy to Production
```

## 33.3 Reusable application template

```text
enterprise-agent-template/
│
├── app/
│   ├── main.py
│   ├── api/
│   ├── agents/
│   ├── workflows/
│   ├── tools/
│   ├── services/
│   ├── repositories/
│   ├── security/
│   └── schemas/
│
├── evaluations/
├── tests/
├── deployment/
├── prompts/
├── pyproject.toml
├── .env.example
└── README.md
```

## 33.4 Platform team responsibilities

- Maintain approved dependencies.
- Publish model profiles.
- Maintain security standards.
- Operate shared infrastructure.
- Provide deployment templates.
- Manage platform observability.
- Publish integration guidance.
- Support application teams.

---

# 34. CI/CD and Enterprise Release Management

Enterprise AI deployment needs controlled release processes.

## 34.1 Pipeline

```text
Code Commit
    |
    v
Dependency Validation
    |
    v
Lint / Type Check
    |
    v
Unit Tests
    |
    v
Integration Tests
    |
    v
Security Scans
    |
    v
Agent Evaluations
    |
    v
Prompt Regression
    |
    v
Container Build
    |
    v
Staging Deployment
    |
    v
Acceptance Tests
    |
    v
Approval Gate
    |
    v
Production Deployment
    |
    v
Monitoring
```

## 34.2 Release artifacts

Version:

- Application code.
- Dependency lock file.
- Agent definitions.
- Graph definitions.
- Prompt templates.
- Tool schemas.
- Model configuration.
- Evaluation datasets.
- Retrieval settings.
- Database migrations.

## 34.3 Canary deployment

Release to a small traffic percentage first.

Monitor:

- Error rate.
- Latency.
- Model cost.
- Tool success.
- Evaluation signals.
- User feedback.

Increase traffic only when the release meets acceptance criteria.

## 34.4 Rollback

A rollback strategy should cover:

- Application image.
- Agent version.
- Prompt version.
- Model configuration.
- Tool schema.
- Graph state compatibility.

Rolling back code may not roll back already persisted workflow state. Design state migrations and compatibility explicitly.

---

# 35. Enterprise Deployment Topologies

## 35.1 Single-tenant deployment

```text
Organization A
   |
   +---- Dedicated API
   +---- Dedicated Agent Runtime
   +---- Dedicated Database
   +---- Dedicated Vector Store
```

Suitable for organizations requiring stronger isolation.

## 35.2 Shared multi-tenant deployment

```text
             Shared AI Platform
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Tenant A  Tenant B  Tenant C
```

Suitable for platforms that can enforce strong logical isolation.

## 35.3 Hybrid deployment

```text
               Shared Control Plane
                       |
          +------------+------------+
          |                         |
          v                         v
     Region A Data Plane       Region B Data Plane
          |                         |
          v                         v
     Tenant A Workloads        Tenant B Workloads
```

Suitable for regional isolation, data residency, or infrastructure ownership requirements.

## 35.4 Air-gapped deployment

An air-gapped environment has restricted or no external network connectivity.

Consider:

- Private model hosting.
- Internal package registries.
- Offline dependency mirrors.
- Internal observability.
- Private document processing.
- Controlled update distribution.
- Internal secret management.

An air-gapped deployment may not be compatible with external SaaS model providers or hosted observability services.

---

# 36. Enterprise Architecture Patterns

## 36.1 Shared model gateway

All applications use a centralized model-access layer.

Benefits:

- Consistent policy.
- Centralized cost tracking.
- Provider abstraction.
- Model allowlisting.

## 36.2 Shared knowledge platform

Multiple applications use governed enterprise retrieval services.

Benefits:

- Reusable ingestion.
- Consistent permissions.
- Shared document metadata.
- Central evaluation.

## 36.3 Domain-specific agents

Each domain owns its own agent and business workflows.

Benefits:

- Clear business ownership.
- Specialized prompts.
- Domain-specific evaluation.
- Independent release lifecycle.

## 36.4 Supervisor and specialist agents

```text
             Supervisor Agent
                    |
       +------------+------------+
       |            |            |
       v            v            v
    Finance       HR Agent    Support Agent
      Agent
       |            |            |
       +------------+------------+
                    |
                    v
             Result Validation
```

Use only when specialist decomposition improves quality or maintainability enough to justify coordination overhead.

## 36.5 Human-governed automation

```text
Agent Analysis
      |
      v
Policy Evaluation
      |
      v
Approval Required?
      |
   +--+--+
   |     |
  Yes    No
   |     |
   v     v
Human  Execute
Review  Approved Action
   |
   v
Execute / Reject
```

## 36.6 Event-driven agent platform

Use events to trigger:

- Document indexing.
- Workflow execution.
- Notification.
- Evaluation.
- Audit processing.

## 36.7 Enterprise RAG platform

A shared retrieval service supports multiple domain agents while enforcing each domain's access policies.

## 36.8 Zero-trust AI architecture

Assume every request, tool call, service boundary, and retrieved document requires validation.

Do not trust a request merely because it originated inside the enterprise network.

---

# 37. Enterprise AI Reference Implementation

This section defines a practical enterprise project architecture.

## 37.1 Example use case

Build an enterprise knowledge and workflow assistant with:

- Multiple tenants.
- OIDC authentication.
- Role-based access.
- LangChain agents.
- LangGraph workflows.
- Enterprise RAG.
- Model gateway.
- MCP integrations.
- PostgreSQL.
- Redis.
- Vector database.
- Background ingestion.
- LangSmith observability.
- Audit logging.

## 37.2 Project structure

```text
enterprise-langchain-platform/
│
├── apps/
│   ├── knowledge-assistant/
│   ├── hr-assistant/
│   └── finance-assistant/
│
├── platform/
│   ├── identity/
│   ├── authorization/
│   ├── model_gateway/
│   ├── tool_gateway/
│   ├── agent_registry/
│   ├── knowledge_service/
│   ├── cost_management/
│   └── audit_service/
│
├── shared/
│   ├── schemas/
│   ├── middleware/
│   ├── observability/
│   ├── configuration/
│   ├── exceptions/
│   └── utilities/
│
├── workers/
│   ├── ingestion/
│   ├── workflow/
│   ├── evaluation/
│   └── event_consumers/
│
├── infrastructure/
│   ├── docker/
│   ├── kubernetes/
│   ├── terraform/
│   ├── monitoring/
│   └── security/
│
├── migrations/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── e2e/
│   ├── security/
│   └── evaluations/
│
├── docs/
├── pyproject.toml
├── .env.example
└── README.md
```

## 37.3 Example request flow

```text
Employee
   |
   v
Enterprise SSO
   |
   v
API Gateway
   |
   v
Tenant and Role Resolution
   |
   v
Knowledge Assistant
   |
   v
LangGraph Workflow
   |
   +---- Permission-Aware Retrieval
   |
   +---- Approved Model Gateway
   |
   +---- Enterprise Tools
   |
   +---- Human Approval
   |
   v
Output Validation
   |
   v
Audit and Persistence
   |
   v
Response
```

## 37.4 Example application state

```python
from typing import TypedDict


class EnterpriseRequestContext(TypedDict):
    subject_id: str
    tenant_id: str
    roles: list[str]
    request_id: str


class EnterpriseWorkflowState(TypedDict):
    question: str
    retrieved_context: list[str]
    proposed_action: dict | None
    approval_status: str
    final_answer: str
```

Use trusted runtime context for identity and authorization information. Do not treat model-editable graph state as a trusted source of permissions.

## 37.5 Enterprise authorization service

```python
class AuthorizationService:
    def can_access_document(
        self,
        identity,
        document,
    ) -> bool:
        if identity["tenant_id"] != document["tenant_id"]:
            return False

        if "knowledge:read" not in identity["permissions"]:
            return False

        return True
```

This is a simplified example. A production implementation should evaluate group membership, document ACLs, classification, resource state, and policy conditions.

## 37.6 Enterprise model gateway contract

```python
from typing import Protocol, Any


class ModelGateway(Protocol):
    async def generate(
        self,
        *,
        model_profile: str,
        messages: list[Any],
        tenant_id: str,
        request_id: str,
    ) -> Any:
        ...
```

The gateway implementation should:

1. Validate the model profile.
2. Resolve provider configuration.
3. Verify data policy.
4. Apply tenant budget.
5. Apply concurrency limits.
6. Execute the provider request.
7. Record usage.
8. Normalize provider errors.
9. Return the model response.

## 37.7 Deployment environments

```text
Development
    |
    v
Integration
    |
    v
Staging
    |
    v
Security Review
    |
    v
Production
```

Each environment should have separate:

- Credentials.
- Databases.
- Model policies.
- Data access.
- Tracing configuration.
- Deployment permissions.

Production data should not automatically flow into development environments.

---

# 38. Enterprise Architecture Decision Records

Architecture decisions should be documented rather than hidden in implementation details.

An Architecture Decision Record (ADR) captures the context, options, decision, and consequences.

## 38.1 ADR template

```markdown
# ADR-001: Enterprise Model Gateway

## Status
Proposed

## Context
Multiple applications require governed access to LLM providers.

## Decision
Introduce a centralized model gateway.

## Alternatives
1. Direct provider access from each application.
2. Shared model gateway.
3. Provider-specific service per domain.

## Consequences
- Centralized policy enforcement.
- Shared cost attribution.
- Additional service dependency.
- Gateway becomes operationally critical.

## Security Considerations
- Provider allowlisting.
- Tenant budgets.
- Credential isolation.
- Audit logging.

## Operational Considerations
- High availability.
- Capacity planning.
- Monitoring.
- Failover.
```

## 38.2 Important enterprise ADRs

Document decisions for:

1. Model gateway strategy.
2. Agent runtime selection.
3. Multi-tenancy model.
4. Checkpoint storage.
5. Vector database selection.
6. Authentication architecture.
7. Authorization model.
8. MCP adoption.
9. Data residency.
10. Observability platform.
11. Deployment topology.
12. Disaster recovery.
13. Model fallback.
14. Prompt governance.
15. Agent registry.

## 38.3 Architecture review questions

- Does this introduce a new trust boundary?
- Who owns the data?
- Who operates the service?
- What happens when the dependency fails?
- How is tenant isolation enforced?
- How is the system evaluated?
- How is the change rolled back?
- What is the cost impact?
- Does the decision create vendor lock-in?
- Can the design satisfy compliance requirements?

---

# 39. Common Enterprise Architecture Mistakes

| Mistake                               | Consequence                                  | Better design                         |
| ------------------------------------- | -------------------------------------------- | ------------------------------------- |
| One shared agent for every department | Conflicting permissions and responsibilities | Domain-specific agents                |
| Central gateway without redundancy    | Single point of failure                      | Highly available gateway              |
| Tenant filtering only in prompts      | Cross-tenant data leakage                    | Enforce in retrieval and repositories |
| Model decides permissions             | Unauthorized operations                      | Deterministic policy service          |
| Direct database access from agents    | Excessive privileges                         | Narrow tools and repositories         |
| No agent registry                     | Unknown production versions                  | Central registration                  |
| No prompt governance                  | Uncontrolled behavior changes                | Versioned prompts                     |
| No data classification                | Sensitive data sent to unsuitable providers  | Policy-aware routing                  |
| Shared cache without tenant keys      | Data leakage                                 | Tenant-aware cache keys               |
| No audit trail                        | Poor incident investigation                  | Trusted audit service                 |
| No evaluation gate                    | Quality regressions                          | Automated evaluations                 |
| Excessive microservices               | Operational complexity                       | Domain-driven boundaries              |
| No ownership model                    | Unmaintained platform components             | Explicit service ownership            |
| No durable state                      | Lost long-running workflows                  | Persistent checkpointing              |
| Unbounded agents                      | Cost and reliability problems                | Execution budgets                     |
| No recovery plan                      | Extended outages                             | Tested disaster recovery              |

---

# 40. Enterprise Readiness Checklist

## Architecture

- [ ] Enterprise architecture diagram exists.
- [ ] Service boundaries are documented.
- [ ] Platform and application responsibilities are separated.
- [ ] Control plane and data plane are understood.
- [ ] Agent runtime is selected.
- [ ] Deployment topology is approved.

## Identity and access

- [ ] Enterprise SSO is integrated.
- [ ] Service identities are defined.
- [ ] Tenant resolution is trusted.
- [ ] RBAC or ABAC policies are implemented.
- [ ] Resource-level authorization is enforced.
- [ ] Privileged operations are audited.

## Data governance

- [ ] Data classification exists.
- [ ] Data ownership is defined.
- [ ] Retention rules exist.
- [ ] Deletion propagation is implemented.
- [ ] Data lineage is tracked.
- [ ] Provider data policies are reviewed.

## Agents and models

- [ ] Agent registry exists.
- [ ] Models are allowlisted.
- [ ] Prompts are versioned.
- [ ] Tools are registered and reviewed.
- [ ] Model routing is policy-aware.
- [ ] Execution budgets are configured.
- [ ] Fallback behavior is tested.

## RAG and knowledge

- [ ] Enterprise connectors are governed.
- [ ] Document permissions are preserved.
- [ ] Retrieval is tenant-aware.
- [ ] Reranking is evaluated.
- [ ] Citations are validated.
- [ ] Document deletion is tested.

## Security and compliance

- [ ] Secrets are managed securely.
- [ ] Encryption is configured.
- [ ] Prompt injection is tested.
- [ ] Tool authorization is enforced.
- [ ] Audit logs are protected.
- [ ] Trace data is governed.
- [ ] Compliance requirements are mapped.

## Operations

- [ ] SLOs are defined.
- [ ] Metrics and alerts exist.
- [ ] Distributed tracing works.
- [ ] Queue capacity is monitored.
- [ ] Backups are configured.
- [ ] Recovery is tested.
- [ ] CI/CD is automated.
- [ ] Rollback procedures exist.

## Cost and governance

- [ ] Usage is attributed by tenant.
- [ ] Budgets are enforced.
- [ ] Model cost is monitored.
- [ ] Evaluation gates exist.
- [ ] Agent ownership is assigned.
- [ ] Platform governance is documented.

---

# 41. Interview Questions and Answers

### Q1. What is enterprise LangChain architecture?

It is the design of an organization-wide AI platform that uses LangChain and related infrastructure to build, govern, deploy, secure, monitor, and scale AI applications.

### Q2. What is the difference between an AI application and an AI platform?

An AI application solves a particular business problem. An AI platform provides reusable infrastructure, governance, integrations, and operational capabilities for multiple AI applications.

### Q3. Why should enterprise AI use a model gateway?

A model gateway centralizes provider access, approved model selection, routing, budgets, rate limits, observability, and credential management.

### Q4. What is the control plane versus the data plane?

The control plane manages configuration, policy, and deployment. The data plane executes actual application and agent workloads.

### Q5. What is multi-tenancy?

Multi-tenancy allows multiple organizations or customers to use shared infrastructure while keeping their data, permissions, and workloads isolated.

### Q6. How do you prevent cross-tenant data leakage?

Enforce tenant identity from trusted authentication and apply tenant filters at database, retrieval, cache, workflow, and tool boundaries.

### Q7. What is the difference between RBAC and ABAC?

RBAC assigns permissions to roles. ABAC evaluates attributes of the user, resource, action, and environment.

### Q8. Why should agents not have direct database access?

Direct unrestricted access increases the impact of model errors and prompt injection. Narrow tools and repository services provide validation and authorization boundaries.

### Q9. What is an enterprise tool gateway?

It is a controlled integration layer that manages access to business APIs and external systems, including authentication, authorization, rate limits, and auditing.

### Q10. What is MCP?

Model Context Protocol is a standard for connecting AI applications to external tools and context providers through MCP clients and servers.

### Q11. Does MCP automatically make tool access secure?

No. Authentication, authorization, capability restrictions, input validation, and tenant isolation must still be implemented.

### Q12. Why is enterprise RAG more complex than basic RAG?

Enterprise RAG must preserve document permissions, classification, tenant boundaries, source versions, deletion behavior, and data governance.

### Q13. What is a source of truth in enterprise RAG?

The authoritative enterprise repository is the source of truth. The vector database is a derived retrieval index.

### Q14. What is an agent registry?

A central catalog of agents and their owners, versions, models, tools, policies, deployment status, and evaluation results.

### Q15. Why version prompts?

Prompt changes can affect correctness, tool behavior, cost, latency, and safety. Versioning enables evaluation, controlled release, and rollback.

### Q16. What is durable execution?

Durable execution persists workflow state so long-running processes can resume after interruption or failure.

### Q17. What is the role of LangGraph in enterprise architecture?

LangGraph provides stateful orchestration, persistence, human-in-the-loop, streaming, and explicit workflow control.

### Q18. What is LangSmith Agent Server?

It is a production runtime for agent workloads, providing deployment and execution infrastructure such as APIs, persistence, task queues, and streaming.

### Q19. What is the difference between LangGraph and LangSmith Agent Server?

LangGraph is an open-source orchestration framework. Agent Server provides production runtime and deployment infrastructure around agent applications.

### Q20. What is human-in-the-loop governance?

It is the process of pausing an AI workflow so an authorized person can review, approve, modify, or reject an action.

### Q21. Why is auditability important?

It allows organizations to reconstruct who requested an action, what resource was accessed, what policy was applied, and what outcome occurred.

### Q22. What is policy-aware model routing?

It selects a model only after checking task requirements, provider approval, data classification, and organizational restrictions.

### Q23. Why should model providers be allowlisted?

Allowlisting prevents applications from sending enterprise data to unapproved models or providers.

### Q24. What is a transactional outbox?

It is a pattern that stores a business update and its corresponding event record in one database transaction, then publishes the event asynchronously.

### Q25. What is the difference between high availability and disaster recovery?

High availability reduces service interruption during component failures. Disaster recovery restores operations after a larger failure or loss of infrastructure.

### Q26. What is RTO?

Recovery Time Objective is the maximum acceptable duration to restore a service after disruption.

### Q27. What is RPO?

Recovery Point Objective is the maximum acceptable data-loss window measured in time.

### Q28. How should enterprise AI costs be managed?

Attribute model and infrastructure usage to tenants and applications, enforce budgets, monitor token usage, and optimize cost per successful task.

### Q29. Why should application teams retain domain ownership?

Domain teams understand their business rules, workflows, data, and quality requirements. Central platform teams should provide shared infrastructure and governance.

### Q30. What is the most important principle in enterprise agent architecture?

Keep identity, authorization, business correctness, and data governance deterministic and outside the LLM.

---

# 42. Practical Engineering Exercises

## Beginner-to-intermediate

1. Design an enterprise AI platform architecture diagram.
2. Create a shared model factory using approved model profiles.
3. Build an agent registry schema.
4. Implement tenant-aware conversation storage.
5. Create an enterprise tool gateway.
6. Add structured audit events.
7. Build a prompt versioning mechanism.
8. Create a basic model usage dashboard.

## Intermediate

9. Integrate OIDC authentication into a FastAPI application.
10. Implement RBAC for agent tools.
11. Build a tenant-aware RAG service.
12. Preserve source-document permissions during ingestion.
13. Add a model gateway with provider fallback.
14. Build a LangGraph workflow with persistent checkpointing.
15. Add human approval for a sensitive tool.
16. Implement MCP-based enterprise tool integration.
17. Create a versioned agent registry.
18. Add evaluation gates to CI/CD.

## Advanced

19. Design a control-plane/data-plane architecture.
20. Build a multi-tenant agent runtime.
21. Implement policy-aware model routing.
22. Build a distributed workflow execution service.
23. Implement transactional outbox event publishing.
24. Design a multi-region deployment.
25. Create a cost attribution system.
26. Implement data classification-aware retrieval.
27. Build a prompt and agent rollback system.
28. Implement enterprise audit retention.

## Expert system-design exercise

Design an enterprise AI platform for an organization with:

- 20 departments.
- Multiple legal entities.
- 50,000 employees.
- Several enterprise data repositories.
- Multiple model providers.
- Internal and external AI applications.
- Multi-tenant RAG.
- Hundreds of agent workflows.
- Sensitive business operations.
- Human approval requirements.
- Regional data residency requirements.

Your design must include:

1. Architecture diagram.
2. Service boundaries.
3. Identity architecture.
4. RBAC and ABAC model.
5. Tenant isolation strategy.
6. Model gateway.
7. Agent registry.
8. LangGraph runtime.
9. Tool gateway and MCP strategy.
10. Enterprise RAG architecture.
11. Data governance.
12. Prompt governance.
13. Human approval.
14. Observability.
15. Evaluation pipeline.
16. Cost attribution.
17. High availability.
18. Disaster recovery.
19. Deployment topology.
20. Compliance and audit model.

---

# 43. Final Revision Checklist

You should be able to design and explain:

- [ ] Enterprise AI platform architecture.
- [ ] Centralized versus embedded AI.
- [ ] Hybrid platform architecture.
- [ ] LangChain and LangGraph responsibilities.
- [ ] Enterprise agent runtime.
- [ ] LangSmith Agent Server.
- [ ] Control plane and data plane.
- [ ] Enterprise identity integration.
- [ ] Multi-tenant architecture.
- [ ] RBAC and ABAC.
- [ ] Tool gateway.
- [ ] MCP integration.
- [ ] Enterprise RAG.
- [ ] Knowledge lifecycle.
- [ ] Data classification and governance.
- [ ] Model gateway.
- [ ] Model routing and fallback.
- [ ] Prompt governance.
- [ ] Agent registry.
- [ ] Human-in-the-loop.
- [ ] Enterprise security.
- [ ] Compliance and auditability.
- [ ] Distributed observability.
- [ ] Evaluation governance.
- [ ] Durable execution.
- [ ] Event-driven architecture.
- [ ] Capacity planning.
- [ ] High availability.
- [ ] Disaster recovery.
- [ ] Cost governance.
- [ ] Platform engineering.
- [ ] CI/CD and release management.
- [ ] Enterprise deployment topologies.
- [ ] Architecture decision records.

---

# 44. Official References

Use official documentation for implementation details, API signatures, deployment options, and version-specific behavior.

## LangChain

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain integrations](https://docs.langchain.com/oss/python/integrations/providers/overview)

## LangGraph

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

## LangSmith and Agent Server

- [LangSmith Agent Server overview](https://docs.langchain.com/langsmith/agent-server)
- [Deploy agents](https://docs.langchain.com/langsmith/deploy-overview)
- [Agent Server deployment architecture](https://langchain-ai.github.io/langgraph/concepts/langgraph_server/)
- [Agent Server API reference](https://docs.langchain.com/langsmith/server-api-ref)
- [LangSmith observability](https://docs.langchain.com/langsmith/observability)
- [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)

## Enterprise integration and security

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [OAuth 2.0](https://oauth.net/2/)
- [OpenID Connect](https://openid.net/developers/how-connect-works/)
- [OpenTelemetry](https://opentelemetry.io/docs/)
- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)

## Infrastructure

- [FastAPI](https://fastapi.tiangolo.com/)
- [PostgreSQL](https://www.postgresql.org/docs/)
- [Redis](https://redis.io/docs/latest/)
- [Docker](https://docs.docker.com/)
- [Kubernetes](https://kubernetes.io/docs/)

---

# Final Principle

Enterprise LangChain architecture is about building a governed AI platform, not simply deploying more agents.

A mature enterprise design combines:

1. **LangChain** for model, prompt, tool, and retrieval abstractions.
2. **LangGraph** for stateful workflow orchestration.
3. **LangSmith Agent Server or self-managed runtime** for production execution.
4. **Enterprise IAM** for identity and authorization.
5. **Model and tool gateways** for controlled integrations.
6. **Enterprise RAG** for permission-aware knowledge access.
7. **Data governance** for classification, retention, and lineage.
8. **Observability and evaluation** for operational and behavioral quality.
9. **Platform engineering** for reusable developer capabilities.
10. **Governance and compliance** for organizational trust.

The defining enterprise principle is:

**Centralize governance and shared capabilities while keeping business ownership, authorization, and domain-specific workflows explicit.**
