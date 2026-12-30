# LangChain Complete Mastery

A structured, engineering-focused documentation repository for learning **LangChain with Python** from foundational concepts to advanced agent engineering, production architecture, enterprise deployment, and legacy API migration.

The repository is organized as a progressive curriculum. Each chapter is a standalone Markdown reference with concepts, architecture, practical examples, trade-offs, implementation guidance, and revision material.

> **Scope:** LangChain ecosystem and its Python integrations. LangGraph and LangSmith are covered where they support orchestration, durable execution, observability, and evaluation. Provider-specific behavior can vary by package and version.

## Learning path

| Stage | Chapters | Focus |
|---|---:|---|
| Foundations | 00–08 | Core concepts, models, messages, prompts, structured output, Runnables, LCEL, workflow composition |
| Data and RAG | 09–14 | Ingestion, transformations, splitting, embeddings, vector stores, retrieval, RAG, conversation history |
| Tools and agents | 15–19 | Tool calling, agent fundamentals, advanced agents, middleware, reliable structured responses |
| Runtime and ecosystem | 20–26 | Streaming, multimodality, integrations, LangGraph, LangSmith, testing, security |
| Production and expertise | 27–32 | Production architecture, enterprise design, optimization, deployment, design patterns, migration |

## Documentation index

### Foundations

1. [00 — LangChain roadmap](docs/00-langchain-roadmap.md)
2. [01 — LangChain fundamentals](docs/01-langchain-fundamentals.md)
3. [02 — LangChain core architecture](docs/02-langchain-core-architecture.md)
4. [03 — Models and LLM integration](docs/03-models-and-llm-integration.md)
5. [04 — Messages and conversation structure](docs/04-messages-and-conversation-structure.md)
6. [05 — Prompt templates and engineering](docs/05-prompt-templates-and-engineering.md)
7. [06 — Output parsers and structured output](docs/06-output-parsers-and-structured-output.md)
8. [07 — Runnable interface and LCEL](docs/07-runnable-interface-and-lcel.md)
9. [08 — Chains and workflow composition](docs/08-chains-and-workflow-composition.md)

### Data and RAG

10. [09 — Document loaders and ingestion](docs/09-document-loaders-and-ingestion.md)
11. [10 — Document transformers and text splitters](docs/10-document-transformers-and-text-splitters.md)
12. [11 — Embeddings and vector store integrations](docs/11-embeddings-and-vector-store-integrations.md)
13. [12 — Retrievers and advanced retrieval](docs/12-retrievers-and-advanced-retrieval.md)
14. [13 — RAG with LangChain](docs/13-rag-with-langchain.md)
15. [14 — Conversation history and memory](docs/14-conversation-history-and-memory.md)

### Tools and agents

16. [15 — Tools and tool calling](docs/15-tools-and-tool-calling.md)
17. [16 — LangChain agents fundamentals](docs/16-langchain-agents-fundamentals.md)
18. [17 — Advanced agent engineering](docs/17-advanced-agent-engineering.md)
19. [18 — Agent middleware and customization](docs/18-agent-middleware-and-customization.md)
20. [19 — Structured agent responses and reliability](docs/19-structured-agent-responses-and-reliability.md)

### Runtime and ecosystem

21. [20 — Streaming and real-time execution](docs/20-streaming-and-real-time-execution.md)
22. [21 — Multimodal LangChain](docs/21-multimodal-langchain.md)
23. [22 — LangChain integrations and extensibility](docs/22-langchain-integrations-and-extensibility.md)
24. [23 — LangGraph integration for LangChain](docs/23-langgraph-integration-for-langchain.md)
25. [24 — LangSmith observability and evaluation](docs/24-langsmith-observability-and-evaluation.md)
26. [25 — LangChain testing and quality engineering](docs/25-langchain-testing-and-quality-engineering.md)
27. [26 — LangChain security and guardrails](docs/26-langchain-security-and-guardrails.md)

### Production and expertise

28. [27 — LangChain production architecture](docs/27-langchain-production-architecture.md)
29. [28 — Enterprise LangChain architecture](docs/28-enterprise-langchain-architecture.md)
30. [29 — LangChain performance and cost optimization](docs/29-langchain-performance-and-cost-optimization.md)
31. [30 — LangChain deployment and operations](docs/30-langchain-deployment-and-operations.md)
32. [31 — LangChain expert design patterns](docs/31-langchain-expert-design-patterns.md)
33. [32 — LangChain legacy APIs and migration](docs/32-langchain-legacy-apis-and-migration.md)

## Recommended study workflow

1. Follow the chapter order; do not skip the Runnable, retrieval, and state-management foundations.
2. Run each code example in a clean virtual environment and pin compatible package versions.
3. Rebuild the examples without copying, then add tests and failure handling.
4. For every architecture, identify state ownership, trust boundaries, retry behavior, observability, and cost.
5. Build one end-to-end project: ingestion → retrieval → grounded response → tool use → state → evaluation → deployment.
6. Revisit the checklists and exercises after implementation.

## Environment baseline

Use Python 3.10+ unless a provider integration specifies a different minimum. Create an isolated environment and install only the packages required by the chapter:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

Install LangChain integrations explicitly, for example:

```bash
pip install langchain langchain-core langchain-openai
```

For other providers, install their dedicated integration package. Do not assume that installing `langchain` installs every provider, vector database, loader, or optional dependency.

## Version and API policy

- Prefer the current documented APIs for new projects.
- Treat code examples as version-sensitive; pin dependencies in real applications.
- LangChain v1 separates core abstractions and provider integrations into packages. Check import paths against the installed package version.
- Use `create_agent` for the current high-level LangChain agent interface where appropriate; use LangGraph directly when explicit graph/state orchestration is required.
- Legacy APIs are discussed for maintenance and migration, not as the default for new systems.
- Consult official release notes and API references before upgrading production dependencies.

## Contribution and maintenance

When adding or updating a chapter:

- Keep the filename and numbering aligned with the index.
- State prerequisites and package assumptions.
- Prefer runnable, minimal examples over pseudocode; label illustrative snippets clearly.
- Explain trade-offs, failure modes, security implications, and operational concerns.
- Link to official documentation for version-sensitive behavior.
- Avoid committing API keys, credentials, local databases, or generated secrets.

## Official resources

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Python API reference](https://reference.langchain.com/python/)
- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangSmith documentation](https://docs.langchain.com/langsmith/home)
- [LangChain migration guides](https://docs.langchain.com/oss/python/migrate/langchain-v1)

---

**Goal:** understand the abstractions, build reliable systems, and make sound engineering decisions—not merely memorize API calls.
