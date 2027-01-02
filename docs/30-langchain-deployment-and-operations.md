

# LangChain Deployment and Operations

> **Integration lifecycle warning (2027):** The official `langchain-community` repository was sunset on May 22, 2026 and archived read-only on June 19, 2026. Treat its integrations as legacy compatibility components, not as the default for new production systems. Prefer dedicated provider/partner packages listed in the [official integration catalog](https://docs.langchain.com/oss/python/integrations/providers/overview). Where no maintained replacement exists, isolate the dependency behind an application-owned adapter, pin its version, assess security and maintenance risk, and test it explicitly. Do not assume every community integration has a direct replacement.


> A comprehensive guide to deploying, configuring, scaling, monitoring, securing, and operating LangChain applications in real-world environments — from local development and Docker deployment to Kubernetes, CI/CD, LangGraph Agent Server, production observability, incident response, and operational excellence.

---

## Table of Contents

1. [Introduction to Deployment and Operations](#1-introduction-to-deployment-and-operations)
2. [Understanding the LangChain Deployment Ecosystem](#2-understanding-the-langchain-deployment-ecosystem)
3. [Deployment Architecture](#3-deployment-architecture)
4. [Application Project Structure](#4-application-project-structure)
5. [Environment and Configuration Management](#5-environment-and-configuration-management)
6. [Dependency and Version Management](#6-dependency-and-version-management)
7. [Local Development Environment](#7-local-development-environment)
8. [Deploying LangChain with FastAPI](#8-deploying-langchain-with-fastapi)
9. [Docker Deployment](#9-docker-deployment)
10. [Docker Compose Deployment](#10-docker-compose-deployment)
11. [LangGraph Agent Server Deployment](#11-langgraph-agent-server-deployment)
12. [Cloud Deployment Strategies](#12-cloud-deployment-strategies)
13. [Kubernetes Deployment](#13-kubernetes-deployment)
14. [CI/CD for LangChain Applications](#14-cicd-for-langchain-applications)
15. [Configuration and Secrets in Production](#15-configuration-and-secrets-in-production)
16. [Database and Persistence Operations](#16-database-and-persistence-operations)
17. [Queue and Background Job Operations](#17-queue-and-background-job-operations)
18. [Scaling and Capacity Management](#18-scaling-and-capacity-management)
19. [Health Checks and Readiness](#19-health-checks-and-readiness)
20. [Logging and Monitoring](#20-logging-and-monitoring)
21. [Distributed Tracing and Observability](#21-distributed-tracing-and-observability)
22. [Error Handling and Incident Management](#22-error-handling-and-incident-management)
23. [Reliability and Disaster Recovery](#23-reliability-and-disaster-recovery)
24. [Security Operations](#24-security-operations)
25. [Deployment Strategies and Release Management](#25-deployment-strategies-and-release-management)
26. [Database Migrations and Versioning](#26-database-migrations-and-versioning)
27. [Production Cost and Resource Operations](#27-production-cost-and-resource-operations)
28. [Operational Runbooks](#28-operational-runbooks)
29. [Production Deployment Project](#29-production-deployment-project)
30. [Common Deployment Mistakes](#30-common-deployment-mistakes)
31. [Interview Questions and Answers](#31-interview-questions-and-answers)
32. [Advanced Practical Exercises](#32-advanced-practical-exercises)
33. [Production Deployment Checklist](#33-production-deployment-checklist)
34. [Quick Revision](#34-quick-revision)
35. [Official References](#35-official-references)

---

# 1. Introduction to Deployment and Operations

## 1.1 What is deployment?

Deployment is the process of making an application available in an environment where users or other services can access it.

A LangChain application may include:

- LLM integrations.
- Prompt templates.
- Retrieval pipelines.
- Vector databases.
- Agents.
- LangGraph workflows.
- External tools.
- APIs.
- Background workers.
- Persistent storage.
- Observability infrastructure.

Deploying such an application requires more than running a Python script.

A production deployment must account for:

- Application availability.
- Configuration management.
- Secret management.
- Database connectivity.
- Model-provider connectivity.
- Request handling.
- Concurrent execution.
- Failure recovery.
- Logging and monitoring.
- Scaling.
- Security.
- Cost management.

## 1.2 What are operations?

Operations refers to the activities required to keep a deployed application reliable and maintainable.

Examples:

- Monitoring application health.
- Investigating failed requests.
- Updating dependencies.
- Rotating credentials.
- Scaling workers.
- Managing databases.
- Handling incidents.
- Deploying new versions.
- Restoring from backups.
- Tracking service-level objectives.

Deployment gets the application running. Operations keeps it running correctly.

## 1.3 Development versus production

| Area           | Development          | Production                                |
| -------------- | -------------------- | ----------------------------------------- |
| Configuration  | Local `.env`       | Managed configuration                     |
| Secrets        | Local environment    | Secrets manager                           |
| Database       | Local instance       | Managed or highly available               |
| Logging        | Console output       | Structured centralized logs               |
| Monitoring     | Basic debugging      | Metrics and alerts                        |
| Scaling        | Single process       | Controlled horizontal scaling             |
| Error handling | Basic exceptions     | Explicit failure policies                 |
| Deployment     | Manual               | Automated CI/CD                           |
| Security       | Development controls | Production security policies              |
| Persistence    | Local or temporary   | Durable storage                           |
| Testing        | Manual and automated | Automated gates and production monitoring |

## 1.4 Production readiness

A production-ready LangChain application should satisfy these requirements:

1. Reproducible installation.
2. Explicit environment configuration.
3. Secure credential handling.
4. Reliable model and tool integrations.
5. Persistent state where required.
6. Bounded execution and timeouts.
7. Health and readiness endpoints.
8. Structured logs and metrics.
9. Automated tests.
10. Controlled deployments and rollback.

---

# 2. Understanding the LangChain Deployment Ecosystem

The LangChain ecosystem contains multiple components with different responsibilities.

## 2.1 LangChain

LangChain provides abstractions for:

- Models.
- Messages.
- Prompts.
- Tools.
- Retrieval.
- Structured output.
- Agents.

It is primarily an application development framework. It does not require a particular deployment platform.

A LangChain application can run inside:

- FastAPI.
- Flask.
- Django.
- A background worker.
- A command-line process.
- A custom application server.

## 2.2 LangGraph

LangGraph provides low-level orchestration primitives for stateful workflows and agents.

It supports concepts such as:

- Graph-based execution.
- State transitions.
- Persistence.
- Streaming.
- Human-in-the-loop execution.
- Durable workflows.

LangGraph can be used independently of LangChain.

It is especially useful when an application needs more control over execution than a simple model chain or agent provides.

## 2.3 LangSmith

LangSmith supports:

- Tracing.
- Observability.
- Evaluation.
- Prompt management.
- Debugging.
- Production analysis.

LangSmith observability and LangGraph application hosting are separate architectural decisions.

An application can run on its own infrastructure while sending traces to LangSmith, subject to the configured connectivity and data-handling policies.

## 2.4 LangGraph CLI

The LangGraph CLI provides commands for local development, building, and deploying applications that expose a compatible graph application.

Important commands:

| Command                  | Purpose                                     |
| ------------------------ | ------------------------------------------- |
| `langgraph dev`        | Run a local development server              |
| `langgraph build`      | Build an Agent Server image                 |
| `langgraph up`         | Run the server locally in Docker            |
| `langgraph deploy`     | Deploy to a supported LangSmith environment |
| `langgraph dockerfile` | Generate a Dockerfile for customization     |

CLI options and deployment behavior can change between versions. Check the installed CLI's `--help` output before using version-specific flags.

## 2.5 LangSmith Agent Server

LangSmith Agent Server provides a runtime for deploying agent workloads.

It includes concepts such as:

- Assistants.
- Threads.
- Runs.
- Persistence.
- Task queues.
- Streaming.
- Human review.
- Runtime scaling.

It is not mandatory for every LangChain application.

A basic LangChain API can be deployed with a conventional Python web server. Agent Server becomes relevant when its graph-oriented runtime capabilities match the application's requirements.

Official reference: [Deploy agents](https://docs.langchain.com/langsmith/deploy-overview).

## 2.6 Choosing the right deployment approach

| Application                       | Suitable deployment approach                      |
| --------------------------------- | ------------------------------------------------- |
| Simple LLM API                    | FastAPI + Docker                                  |
| RAG API                           | FastAPI + Docker + vector database                |
| Background document ingestion     | Worker + queue                                    |
| Stateful agent                    | LangGraph persistence                             |
| Long-running graph workflow       | LangGraph + Agent Server or custom worker runtime |
| Enterprise multi-service platform | Containers + orchestration                        |
| Small prototype                   | Local development server                          |

The correct deployment platform depends on the execution model, persistence requirements, operational capabilities, and infrastructure constraints.

---

# 3. Deployment Architecture

## 3.1 Basic architecture

A simple production LangChain service:

```text
                  CLIENT
                    |
                    v
               API GATEWAY
                    |
                    v
                FASTAPI
                    |
                    v
             LANGCHAIN SERVICE
                    |
          +---------+---------+
          |         |         |
          v         v         v
        MODEL    RETRIEVER   TOOLS
          |         |         |
          v         v         v
       PROVIDER  VECTOR DB  EXTERNAL APIs
                    |
                    v
                RESPONSE
```

## 3.2 Enterprise architecture

```text
                        CLIENTS
                           |
                           v
                     LOAD BALANCER
                           |
                           v
                      API GATEWAY
                           |
                 +---------+---------+
                 |                   |
                 v                   v
            AUTH SERVICE         RATE LIMITER
                 |                   |
                 +---------+---------+
                           |
                           v
                    APPLICATION API
                           |
              +------------+------------+
              |            |            |
              v            v            v
           LANGCHAIN    LANGGRAPH    RAG SERVICE
              |            |            |
              +------------+------------+
                           |
                     MODEL GATEWAY
                           |
               +-----------+-----------+
               |           |           |
               v           v           v
            PROVIDER A  PROVIDER B  PROVIDER C

       ------------------------------------------------
       Shared Infrastructure
       ------------------------------------------------
       PostgreSQL | Redis | Vector Database
       Object Storage | Queue | Secrets Manager
       ------------------------------------------------

       Observability:
       Logs | Metrics | Traces | Evaluations | Alerts
```

## 3.3 Control plane and data plane

The control plane manages configuration and deployment.

Examples:

- Deployment configuration.
- Application versions.
- Model policies.
- Environment definitions.
- Access control.
- Release management.

The data plane handles actual requests and application execution.

Examples:

- API requests.
- Model inference.
- Retrieval.
- Tool execution.
- Workflow state.
- Database operations.

Separating these responsibilities improves operational clarity and scalability.

---

# 4. Application Project Structure

A well-organized project separates application logic from deployment configuration.

## 4.1 Recommended FastAPI project structure

```text
langchain-production/
│
├── app/
│   ├── __init__.py
│   │
│   ├── main.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes/
│   │       ├── health.py
│   │       └── chat.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── exceptions.py
│   │
│   ├── services/
│   │   ├── model_service.py
│   │   ├── rag_service.py
│   │   └── agent_service.py
│   │
│   ├── chains/
│   │   └── question_chain.py
│   │
│   ├── agents/
│   │   └── support_agent.py
│   │
│   ├── tools/
│   │   └── support_tools.py
│   │
│   ├── schemas/
│   │   └── chat.py
│   │
│   └── infrastructure/
│       ├── database.py
│       ├── redis.py
│       └── vector_store.py
│
├── tests/
│   ├── test_health.py
│   └── test_chat.py
│
├── scripts/
│   └── ingest_documents.py
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── .dockerignore
├── .env.example
├── .gitignore
└── README.md
```

## 4.2 Separation of responsibilities

| Directory           | Responsibility                                      |
| ------------------- | --------------------------------------------------- |
| `api/`            | HTTP endpoints                                      |
| `core/`           | Configuration and shared application infrastructure |
| `services/`       | Business logic                                      |
| `chains/`         | Runnable compositions                               |
| `agents/`         | Agent definitions                                   |
| `tools/`          | External capabilities                               |
| `schemas/`        | Request and response schemas                        |
| `infrastructure/` | Database and infrastructure clients                 |
| `tests/`          | Automated tests                                     |
| `scripts/`        | Operational scripts                                 |

## 4.3 Important architecture rule

Avoid placing the entire application inside one endpoint.

Poor structure:

```python
@app.post("/chat")
def chat(request):
    # Create model
    # Connect database
    # Load documents
    # Build prompt
    # Execute model
    # Process output
    # Return response
    ...
```

Better structure:

```python
@app.post("/chat")
async def chat(request):
    return await chat_service.execute(request)
```

The endpoint should handle HTTP concerns. The service should handle application behavior.

---

# 5. Environment and Configuration Management

## 5.1 Why environment configuration matters

Different environments require different configuration values.

Typical environments:

- Local development.
- Automated testing.
- Staging.
- Production.

Examples of environment-dependent settings:

- Model provider credentials.
- Database URLs.
- Redis URLs.
- Vector database credentials.
- LangSmith configuration.
- Logging level.
- Allowed origins.
- Request timeouts.

## 5.2 Environment file

Example `.env.example`:

```env
APP_NAME=langchain-production
APP_ENV=development
APP_VERSION=1.0.0
DEBUG=false

HOST=0.0.0.0
PORT=8000

OPENAI_API_KEY=replace_me

DATABASE_URL=postgresql://user:password@localhost:5432/langchain_db
REDIS_URL=redis://localhost:6379/0

LANGSMITH_TRACING=false
LANGSMITH_API_KEY=replace_me
LANGSMITH_PROJECT=langchain-production

LOG_LEVEL=INFO
REQUEST_TIMEOUT_SECONDS=30
```

`.env.example` contains placeholders, not production credentials.

## 5.3 Configuration with Pydantic Settings

Install:

```bash
pip install pydantic-settings
```

Create `app/core/config.py`:

```python
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "langchain-production"
    app_env: str = "development"
    app_version: str = "1.0.0"
    debug: bool = False

    openai_api_key: str

    database_url: str
    redis_url: str

    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "langchain-production"

    log_level: str = "INFO"
    request_timeout_seconds: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings():
    return Settings()


settings = get_settings()
```

Benefits:

- Centralized configuration.
- Type validation.
- Environment-based values.
- Fewer hardcoded settings.
- Cached configuration access.

Production deployments should inject environment variables or use a managed secrets/configuration service.

## 5.4 Environment separation

```text
Development
    |
    +---- Local database
    +---- Test API keys
    +---- Debug logging

Staging
    |
    +---- Staging database
    +---- Restricted test credentials
    +---- Production-like infrastructure

Production
    |
    +---- Production database
    +---- Managed secrets
    +---- Restricted network access
    +---- Production monitoring
```

Never reuse development credentials in production.

---

# 6. Dependency and Version Management

## 6.1 Why dependency management matters

LangChain consists of multiple packages.

Examples:

- `langchain`
- `langchain-core`
- `langchain-openai`
- `langchain-community`
- `langgraph`
- `langsmith`

Provider integrations may have separate release cycles.

An application can fail after deployment if its environment resolves incompatible package versions.

## 6.2 Requirements file

Example:

```text
langchain
langchain-core
langchain-openai
langgraph
fastapi
uvicorn[standard]
pydantic-settings
python-dotenv
```

This is a development-oriented dependency list, not a production lockfile.

## 6.3 Pin tested versions

After validating a working environment, record exact dependency versions using a lockfile.

For example:

```bash
pip freeze > requirements-lock.txt
```

For larger projects, use a dependency manager such as:

- `uv`
- Poetry
- pip-tools

A lockfile should be generated and tested for the target runtime platform.

## 6.4 Dependency upgrade strategy

Do not blindly upgrade all dependencies in production.

Use this process:

```text
Dependency Update
       |
       v
Automated Tests
       |
       v
Integration Tests
       |
       v
Staging Deployment
       |
       v
Production Canary
       |
       v
Full Rollout
```

Check breaking changes, deprecated APIs, provider compatibility, and security advisories.

## 6.5 Reproducible builds

A reproducible deployment should define:

- Python runtime version.
- Dependency versions.
- Base container image.
- Build configuration.
- Application commit.
- Environment configuration schema.

Avoid relying on whatever package versions happen to be available at build time.

---

# 7. Local Development Environment

## 7.1 Install dependencies

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 7.2 Run the application

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The reload option is intended for development.

Do not use development reload mode as the default production process.

## 7.3 Local testing

```bash
pytest
```

Test:

- API behavior.
- Model integration.
- Retrieval.
- Tool execution.
- Configuration loading.
- Error handling.
- Database connectivity.

Use mocks or controlled test providers when testing should not incur real model costs.

---

# 8. Deploying LangChain with FastAPI

FastAPI provides an HTTP interface for LangChain applications.

## 8.1 Create a model service

`app/services/model_service.py`:

```python
from langchain.chat_models import init_chat_model

from app.core.config import settings


model = init_chat_model(
    "openai:gpt-4.1-mini",
    temperature=0,
    api_key=settings.openai_api_key,
)


async def generate_answer(question: str):
    response = await model.ainvoke(question)

    return response.content
```

The model identifier and supported parameters must match the provider integration installed in the project.

## 8.2 Create request schema

`app/schemas/chat.py`:

```python
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=5000,
    )


class ChatResponse(BaseModel):
    answer: str
```

## 8.3 Create chat endpoint

`app/api/routes/chat.py`:

```python
from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.model_service import generate_answer


router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        answer = await generate_answer(
            request.question
        )

        return ChatResponse(answer=answer)

    except Exception as exc:
        # Log the original exception through the
        # application's structured logging system.
        raise HTTPException(
            status_code=502,
            detail="Model service temporarily unavailable",
        ) from exc
```

In production, use typed exception handling rather than converting every failure into the same status code.

## 8.4 Create health endpoint

`app/api/routes/health.py`:

```python
from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health/live")
async def liveness():
    return {
        "status": "alive",
    }


@router.get("/health/ready")
async def readiness():
    return {
        "status": "ready",
    }
```

This is a minimal example.

A real readiness endpoint should check critical dependencies with bounded timeouts and should not perform expensive model inference.

## 8.5 Application entry point

`app/main.py`:

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize shared resources here if required.
    yield
    # Close database, Redis, and HTTP clients here.


app = FastAPI(
    title="LangChain Production API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(chat_router)
app.include_router(health_router)


@app.get("/")
async def root():
    return {
        "service": "langchain-production",
        "status": "running",
    }
```

## 8.6 Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

FastAPI exposes an OpenAPI specification and interactive API documentation, subject to the application's configuration.

---

# 9. Docker Deployment

Docker packages an application and its dependencies into a container image.

## 9.1 Why Docker?

Benefits:

- Consistent runtime.
- Reproducible deployment.
- Dependency isolation.
- Portability.
- Easier CI/CD integration.
- Simplified scaling.

## 9.2 Dockerfile

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD [
    "uvicorn",
    "app.main:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000"
]
```

For stronger supply-chain security, pin the base image by digest and use a tested dependency lockfile.

## 9.3 Build the image

```bash
docker build -t langchain-api:1.0.0 .
```

## 9.4 Run the container

```bash
docker run \
  -p 8000:8000 \
  --env-file .env \
  langchain-api:1.0.0
```

On Windows PowerShell, the command can be written on one line:

```powershell
docker run -p 8000:8000 --env-file .env langchain-api:1.0.0
```

Do not bake `.env` files or credentials into the Docker image.

## 9.5 Docker ignore file

Create `.dockerignore`:

```text
.git
.github
.venv
__pycache__
*.pyc
.pytest_cache
.mypy_cache
.ruff_cache
.env
.env.*
!.env.example
tests
README.md
```

Adjust the file according to whether tests or documentation are needed in the build context.

## 9.6 Container security

Production recommendations:

- Run as a non-root user.
- Use a minimal trusted base image.
- Pin dependencies.
- Scan images for vulnerabilities.
- Avoid storing secrets in image layers.
- Use read-only filesystems where practical.
- Set CPU and memory limits.
- Keep container images small.
- Rebuild regularly for security updates.

---

# 10. Docker Compose Deployment

Docker Compose is useful for local integration environments and small deployments.

## 10.1 Example architecture

```text
Docker Compose
    |
    +---- FastAPI
    |
    +---- PostgreSQL
    |
    +---- Redis
    |
    +---- Vector Database
```

## 10.2 Compose configuration

Create `compose.yaml`:

```yaml
services:
  api:
    build: .
    container_name: langchain-api
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    restart: unless-stopped

  postgres:
    image: postgres:16
    container_name: langchain-postgres
    environment:
      POSTGRES_DB: langchain_db
      POSTGRES_USER: langchain_user
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test:
        [
          "CMD-SHELL",
          "pg_isready -U langchain_user -d langchain_db"
        ]
      interval: 10s
      timeout: 5s
      retries: 5
    restart: unless-stopped

  redis:
    image: redis:7
    container_name: langchain-redis
    command: redis-server --appendonly yes
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5
    restart: unless-stopped

volumes:
  postgres_data:
  redis_data:
```

This example demonstrates service wiring. It is not a complete production security configuration.

For production:

- Use managed databases or hardened database deployments.
- Use strong generated credentials.
- Restrict network access.
- Configure backups.
- Configure TLS where required.
- Pin image versions and digests.
- Avoid exposing internal services publicly.

## 10.3 Start services

```bash
docker compose up -d --build
```

## 10.4 View logs

```bash
docker compose logs -f api
```

## 10.5 Stop services

```bash
docker compose down
```

To delete persistent volumes as well:

```bash
docker compose down -v
```

The `-v` option deletes the Compose-managed volumes. Do not use it when persistent database data must be retained.

---

# 11. LangGraph Agent Server Deployment

LangGraph Agent Server is useful for applications that need a managed runtime for graph-based workflows.

## 11.1 When to use Agent Server

Consider it when the application requires:

- Stateful graph execution.
- Durable execution.
- Thread management.
- Persistent checkpoints.
- Streaming.
- Human-in-the-loop workflows.
- Background runs.
- Agent-specific APIs.
- Runtime scaling.

A conventional FastAPI service may be simpler for a basic stateless model endpoint.

## 11.2 Application structure

Example:

```text
agent-project/
│
├── agent/
│   ├── __init__.py
│   └── graph.py
│
├── requirements.txt
├── langgraph.json
└── .env
```

## 11.3 Define a graph

`agent/graph.py`:

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    question: str
    answer: str


def generate_answer(state: State):
    question = state["question"]

    return {
        "answer": f"Processed question: {question}"
    }


builder = StateGraph(State)

builder.add_node(
    "generate_answer",
    generate_answer,
)

builder.add_edge(
    START,
    "generate_answer",
)

builder.add_edge(
    "generate_answer",
    END,
)

graph = builder.compile()
```

This is a minimal graph for illustrating deployment configuration. Replace the placeholder logic with the actual application workflow.

## 11.4 Configure LangGraph

`langgraph.json`:

```json
{
  "dependencies": [
    "."
  ],
  "graphs": {
    "assistant": "./agent/graph.py:graph"
  },
  "env": ".env",
  "python_version": "3.12"
}
```

The configuration schema and supported fields depend on the installed LangGraph CLI version. Validate the file against the current documentation.

## 11.5 Install the CLI

```bash
pip install -U "langgraph-cli[inmem]"
```

For production builds, install and lock the appropriate CLI version and application dependencies.

## 11.6 Run local development server

```bash
langgraph dev
```

This starts a lightweight development server.

It is useful for:

- Local testing.
- Graph inspection.
- API experimentation.
- Debugging.
- Development workflows.

Do not treat the development server as a production deployment.

## 11.7 Run with Docker locally

```bash
langgraph up
```

This runs the Agent Server environment using Docker.

It is useful for testing the production-style runtime locally.

## 11.8 Build an image

```bash
langgraph build -t my-agent:1.0.0
```

Check `langgraph build --help` for options supported by the installed CLI version.

## 11.9 Deploy to LangSmith

For a supported LangSmith Agent Server environment:

```bash
langgraph deploy
```

The CLI uses a LangSmith API key, commonly supplied through `LANGSMITH_API_KEY`.

Example:

```env
LANGSMITH_API_KEY=your_langsmith_api_key
```

The destination and available deployment options depend on the workspace, plan, infrastructure, and CLI version.

## 11.10 Deployment models

Current Agent Server deployment options include:

| Deployment model | Description                                                                              |
| ---------------- | ---------------------------------------------------------------------------------------- |
| Cloud            | Managed hosting by LangChain                                                             |
| Hybrid           | Managed control plane with application runtime and data plane in customer infrastructure |
| Self-hosted      | Customer-managed hosting and control plane                                               |
| Standalone       | Agent Server runtime without a managed control plane                                     |

The hosting choice and the location of LangSmith observability are separate decisions.

Reference: [LangSmith deployment options](https://docs.langchain.com/langsmith/deploy-overview).

## 11.11 Agent Server runtime architecture

A typical Agent Server architecture uses:

```text
                CLIENT
                   |
                   v
              API SERVERS
                   |
                   v
              TASK QUEUE
                   |
                   v
             QUEUE WORKERS
                   |
                   v
             GRAPH EXECUTION
                   |
          +--------+--------+
          |                 |
          v                 v
      PostgreSQL          Redis
      Persistence       Coordination
```

The documented runtime architecture uses API servers and queue workers with shared PostgreSQL and Redis infrastructure.

- API servers handle client requests and streaming.
- Queue workers execute graph workloads.
- PostgreSQL supports persistent application resources and checkpoints.
- Redis supports runtime coordination and related infrastructure functions.

The exact responsibilities and topology depend on the Agent Server deployment mode.

Reference: [Agent Server runtime architecture](https://langchain-ai.github.io/langgraph/concepts/langgraph_server/).

## 11.12 Deployment modes

Agent Server documents several runtime configurations:

1. Single host.
2. Split API and queue workers.
3. Distributed runtime.

The single-host mode is useful for development and lower-traffic scenarios. Split and distributed modes support independent scaling and larger workloads.

At least one worker must remain available to process queued work.

## 11.13 Compiled graph versus factory function

Agent Server supports deploying a compiled graph or a graph factory.

Use a compiled graph when the workflow does not need to be customized for every invocation.

Use a factory when runtime configuration requires different graph construction.

A factory executes during graph creation and can introduce additional initialization overhead. Keep it lightweight.

The runtime can inject configured persistence and store infrastructure. Follow the Agent Server application structure documentation rather than manually configuring conflicting persistence components.

Reference: [Agent Server application structure](https://langchain-ai.github.io/langgraph/tutorials/langgraph-platform/local-server/).

---

# 12. Cloud Deployment Strategies

A LangChain application can run on multiple cloud environments.

## 12.1 Major deployment options

| Platform               | Typical use                                    |
| ---------------------- | ---------------------------------------------- |
| AWS                    | Containers, serverless, managed databases      |
| Google Cloud           | Cloud Run, GKE, managed databases              |
| Microsoft Azure        | Container Apps, AKS, managed databases         |
| Private cloud          | Controlled enterprise infrastructure           |
| On-premises            | Data residency or internal infrastructure      |
| LangSmith Agent Server | Managed or supported self-hosted agent runtime |

## 12.2 AWS architecture example

```text
                  INTERNET
                      |
                      v
                 API GATEWAY
                      |
                      v
               LOAD BALANCER
                      |
                      v
                ECS / EKS
                      |
              +-------+-------+
              |               |
              v               v
          API SERVICE      WORKERS
              |               |
              +-------+-------+
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       RDS         ElastiCache   S3
    PostgreSQL      Redis      Documents
```

Possible AWS services:

- ECS or EKS for containers.
- RDS for relational storage.
- ElastiCache for Redis.
- S3 for documents and artifacts.
- Secrets Manager for credentials.
- CloudWatch for monitoring.
- Application Load Balancer for traffic distribution.

Choose services according to workload and operational requirements.

## 12.3 Google Cloud architecture example

```text
                 CLOUD LOAD BALANCER
                          |
                          v
                      CLOUD RUN
                          |
                +---------+---------+
                |                   |
                v                   v
             API SERVICE         WORKER
                |                   |
                +---------+---------+
                          |
               +----------+----------+
               |          |          |
               v          v          v
           CLOUD SQL   MEMORystore  CLOUD STORAGE
```

## 12.4 Azure architecture example

```text
                AZURE FRONT DOOR
                       |
                       v
                 CONTAINER APPS
                       |
             +---------+---------+
             |                   |
             v                   v
          API SERVICE          WORKER
             |                   |
             +---------+---------+
                       |
             +---------+---------+
             |         |         |
             v         v         v
          AZURE SQL  REDIS    BLOB STORAGE
```

## 12.5 Serverless versus containers

| Serverless                     | Containers                             |
| ------------------------------ | -------------------------------------- |
| Less infrastructure management | More runtime control                   |
| Can scale automatically        | Requires scaling configuration         |
| May have cold starts           | Can maintain warm instances            |
| Execution limits may apply     | More flexible long-running processes   |
| Useful for event-driven tasks  | Useful for persistent APIs and workers |

LLM workflows with long-running operations, streaming, or durable state require careful platform selection.

---

# 13. Kubernetes Deployment

Kubernetes manages containerized applications across a cluster.

## 13.1 Why Kubernetes?

Useful capabilities:

- Container orchestration.
- Horizontal scaling.
- Service discovery.
- Rolling updates.
- Health probes.
- Resource management.
- Secret integration.
- Workload isolation.

Kubernetes is not mandatory for every LangChain deployment. For small workloads, a managed container service may be operationally simpler.

## 13.2 Kubernetes architecture

```text
                  INGRESS
                     |
                     v
                 K8S SERVICE
                     |
             +-------+-------+
             |       |       |
             v       v       v
            POD 1   POD 2   POD 3
             |       |       |
             +-------+-------+
                     |
                     v
              EXTERNAL SERVICES
                     |
       +-------------+-------------+
       |             |             |
       v             v             v
   PostgreSQL      Redis       Model APIs
```

## 13.3 Deployment manifest

`deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment

metadata:
  name: langchain-api

spec:
  replicas: 3

  selector:
    matchLabels:
      app: langchain-api

  template:
    metadata:
      labels:
        app: langchain-api

    spec:
      containers:
        - name: api
          image: my-registry/langchain-api:1.0.0

          ports:
            - containerPort: 8000

          env:
            - name: APP_ENV
              value: production

            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: langchain-secrets
                  key: openai-api-key

          resources:
            requests:
              cpu: "250m"
              memory: "512Mi"

            limits:
              cpu: "1"
              memory: "1Gi"

          livenessProbe:
            httpGet:
              path: /health/live
              port: 8000
            initialDelaySeconds: 15
            periodSeconds: 20

          readinessProbe:
            httpGet:
              path: /health/ready
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
```

The example uses a Kubernetes Secret reference. For stronger production security, integrate an external secrets manager and appropriate encryption/access controls.

## 13.4 Service manifest

`service.yaml`:

```yaml
apiVersion: v1
kind: Service

metadata:
  name: langchain-api

spec:
  selector:
    app: langchain-api

  ports:
    - protocol: TCP
      port: 80
      targetPort: 8000

  type: ClusterIP
```

## 13.5 Apply manifests

```bash
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
```

## 13.6 Inspect deployment

```bash
kubectl get pods
kubectl get deployments
kubectl get services
```

## 13.7 View logs

```bash
kubectl logs deployment/langchain-api
```

## 13.8 Horizontal Pod Autoscaler

Example:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler

metadata:
  name: langchain-api-hpa

spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: langchain-api

  minReplicas: 2
  maxReplicas: 10

  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
```

CPU utilization is not always a good proxy for LLM application demand.

Consider custom metrics such as:

- Active requests.
- Queue depth.
- Worker utilization.
- Pending runs.
- Request latency.

## 13.9 Separate API and worker deployments

For a workload with long-running jobs:

```text
Kubernetes Cluster
       |
       +---- API Deployment
       |         |
       |         v
       |      API Service
       |
       +---- Worker Deployment
       |         |
       |         v
       |       Queue
       |
       +---- Database
       |
       +---- Redis
```

API and worker replicas can scale independently.

---

# 14. CI/CD for LangChain Applications

## 14.1 What is CI/CD?

Continuous Integration (CI) validates changes automatically.

Continuous Delivery or Deployment (CD) moves validated changes through release environments.

A typical pipeline:

```text
Developer Push
      |
      v
Git Repository
      |
      v
CI Pipeline
      |
      +---- Lint
      |
      +---- Unit Tests
      |
      +---- Integration Tests
      |
      +---- Security Scan
      |
      v
Build Container
      |
      v
Publish Image
      |
      v
Deploy Staging
      |
      v
Smoke / Quality Tests
      |
      v
Production Deployment
      |
      v
Monitoring
```

## 14.2 CI stages

### Stage 1: Code quality

```bash
ruff check .
```

### Stage 2: Automated tests

```bash
pytest
```

### Stage 3: Type checking

```bash
mypy app
```

### Stage 4: Dependency validation

Check:

- Package compatibility.
- Vulnerable dependencies.
- Lockfile consistency.
- Python version compatibility.

### Stage 5: Container build

```bash
docker build -t langchain-api:${GIT_COMMIT} .
```

### Stage 6: Deployment

Deploy the immutable image to the target environment.

## 14.3 GitHub Actions example

`.github/workflows/ci.yml`:

```yaml
name: LangChain CI

on:
  push:
    branches:
      - main

  pull_request:
    branches:
      - main

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest ruff

      - name: Lint
        run: ruff check .

      - name: Test
        run: pytest -q
```

Pin third-party GitHub Actions to trusted immutable commit SHAs in security-sensitive pipelines. The version tags above are illustrative.

## 14.4 Container publishing

A deployment pipeline can:

1. Build the Docker image.
2. Run image scanning.
3. Tag the image with a commit SHA.
4. Push it to a container registry.
5. Deploy that exact image.
6. Record the deployed version.

Avoid deploying mutable `latest` tags as the only release identifier.

## 14.5 LangGraph deployment automation

LangGraph CLI can be used as part of a deployment workflow.

Example:

```bash
langgraph dev
```

For supported LangSmith environments:

```bash
langgraph deploy
```

Production automation should:

- Use protected credentials.
- Validate graph configuration.
- Run evaluation tests.
- Record the source commit.
- Target the intended environment.
- Verify deployment health.

See the [LangGraph CLI documentation](https://langchain-ai.github.io/langgraph/cloud/reference/cli/).

---

# 15. Configuration and Secrets in Production

## 15.1 Configuration versus secrets

Configuration includes:

- Application environment.
- Feature flags.
- Model identifiers.
- Timeouts.
- Logging levels.

Secrets include:

- API keys.
- Database passwords.
- OAuth client secrets.
- Signing keys.
- Access tokens.

Secrets require stronger access controls and handling.

## 15.2 Common secrets managers

Examples:

- AWS Secrets Manager.
- Azure Key Vault.
- Google Secret Manager.
- HashiCorp Vault.
- Kubernetes Secrets with appropriate encryption and RBAC.

## 15.3 Secret management rules

- Never commit secrets to Git.
- Never bake credentials into container images.
- Restrict secret access by service identity.
- Rotate credentials.
- Use different credentials for each environment.
- Avoid logging secrets.
- Remove unused credentials.
- Audit access where supported.

## 15.4 Secret rotation

```text
Create New Credential
        |
        v
Update Secret Store
        |
        v
Deploy / Refresh Application
        |
        v
Verify New Credential
        |
        v
Revoke Old Credential
```

Plan rotation so that the application does not lose access during the transition.

## 15.5 Least privilege

A RAG service should not automatically receive administrator permissions over every enterprise data source.

Grant only the access required for the service's function.

---

# 16. Database and Persistence Operations

## 16.1 Types of data

A LangChain application may use several storage systems.

| Data                          | Suitable storage                 |
| ----------------------------- | -------------------------------- |
| Users and application records | PostgreSQL                       |
| Conversation records          | Relational or document database  |
| Graph checkpoints             | LangGraph-compatible persistence |
| Semantic vectors              | Vector database                  |
| Temporary cache               | Redis                            |
| Documents and files           | Object storage                   |
| Audit events                  | Durable audit storage            |

## 16.2 Persistence design

Separate:

- Application business data.
- Conversation history.
- Graph checkpoint state.
- Long-term memory.
- Vector indexes.
- Temporary cache.

Do not treat all of these as one interchangeable database.

## 16.3 Database lifecycle

Production database operations include:

- Connection pooling.
- Backups.
- Restore testing.
- Index management.
- Query optimization.
- Schema migrations.
- Access control.
- Replication.
- Retention policies.

## 16.4 Database connection lifecycle

Use application startup and shutdown hooks to initialize and close shared resources.

Avoid opening a new connection for every model request if a supported connection pool is available.

## 16.5 Backups

Define:

- Backup frequency.
- Retention period.
- Encryption.
- Geographic storage.
- Restore procedure.
- Recovery objectives.

A backup is useful only if restoration has been tested.

## 16.6 LangGraph persistence

LangGraph persistence supports saving graph state through checkpoints.

This can enable:

- Resume after interruption.
- Thread-level state.
- Human-in-the-loop workflows.
- Time-travel debugging.
- Stateful execution.

For production, choose a durable persistence implementation appropriate to the deployment.

Do not assume an in-memory checkpointer provides production durability.

Reference: [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence).

---

# 17. Queue and Background Job Operations

## 17.1 Why background workers?

Some LangChain operations should not block an HTTP request.

Examples:

- Large document ingestion.
- Bulk embedding.
- Batch evaluation.
- Long-running agent execution.
- Scheduled summarization.
- Data synchronization.

## 17.2 Architecture

```text
              API REQUEST
                   |
                   v
              API SERVICE
                   |
                   v
                 QUEUE
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Worker 1 Worker 2 Worker 3
          |        |        |
          +--------+--------+
                   |
                   v
            PERSISTENT STORAGE
```

## 17.3 Queue technologies

Common choices:

- Redis-backed queues.
- Celery.
- Dramatiq.
- RabbitMQ.
- Kafka.
- Cloud-managed task queues.

Choose based on delivery guarantees, workload patterns, operational complexity, and ecosystem support.

## 17.4 Background job lifecycle

```text
Job Submitted
      |
      v
Queue
      |
      v
Worker Claims Job
      |
      v
Execute Workflow
      |
      +---- Success ----> Mark Complete
      |
      +---- Failure ----> Retry Policy
                              |
                       +------+------+
                       |             |
                       v             v
                    Retry        Dead Letter
```

## 17.5 Important queue controls

- Maximum retry count.
- Exponential backoff.
- Dead-letter queue.
- Job timeout.
- Idempotency.
- Worker concurrency.
- Queue visibility timeout.
- Job priority.
- Monitoring of queue depth.

## 17.6 Idempotency

A retried job should not accidentally perform the same external action multiple times.

Use:

- Idempotency keys.
- Unique job identifiers.
- Transactional status updates.
- Deduplication.
- Safe retry semantics.

For financial or irreversible operations, validate the business state before executing a retry.

---

# 18. Scaling and Capacity Management

## 18.1 Vertical scaling

Increase the resources of an existing instance.

Examples:

- More CPU.
- More memory.
- Faster storage.

Advantages:

- Simpler deployment topology.
- Less distributed coordination.

Disadvantages:

- Hardware limits.
- Higher cost at larger sizes.
- Single-instance failure risk.

## 18.2 Horizontal scaling

Add more application instances.

```text
             LOAD BALANCER
                   |
          +--------+--------+
          |        |        |
          v        v        v
        API 1    API 2    API 3
          |        |        |
          +--------+--------+
                   |
              SHARED DATA
```

Advantages:

- Higher capacity.
- Better fault isolation.
- Independent scaling.

Requirements:

- Shared persistent storage.
- Stateless request handling where possible.
- Distributed coordination where needed.
- Centralized observability.
- Correct session and tenant handling.

## 18.3 Scale API and worker pools independently

API traffic and background workload traffic have different resource profiles.

Example:

| Component         | Scaling signal                 |
| ----------------- | ------------------------------ |
| API               | Active requests, latency       |
| Workers           | Queue depth, job age           |
| Retrieval         | Query volume, database latency |
| Embedding workers | Ingestion backlog              |
| Agent workers     | Pending runs, execution time   |

## 18.4 Model-provider rate limits

Scaling application replicas does not increase the provider's API quota.

When multiple instances share one provider account, coordinate:

- Request limits.
- Token limits.
- Retry behavior.
- Concurrency.
- Per-tenant quotas.

Use centralized rate limiting or another coordinated policy where necessary.

## 18.5 Capacity planning

Estimate:

- Average request rate.
- Peak request rate.
- Average execution duration.
- Concurrent operations.
- Tokens per request.
- Provider quotas.
- Database connection requirements.
- Worker capacity.

Use load testing rather than relying only on theoretical estimates.

---

# 19. Health Checks and Readiness

## 19.1 Liveness

Liveness answers:

> Is the application process alive and able to continue running?

A liveness endpoint should generally be inexpensive and should not fail merely because a downstream provider is temporarily unavailable.

## 19.2 Readiness

Readiness answers:

> Can this instance safely receive new requests?

It may depend on:

- Configuration loaded.
- Required database connectivity.
- Required cache connectivity.
- Application initialization.
- Critical internal services.

Do not make a noncritical provider outage automatically remove every API instance from service unless the application truly cannot handle requests without it.

## 19.3 Startup checks

Startup checks allow applications time to initialize before liveness and readiness decisions are applied.

Useful when initialization includes:

- Loading local artifacts.
- Connecting to infrastructure.
- Initializing shared clients.
- Preparing application resources.

Avoid expensive model inference as a routine startup check.

## 19.4 Health endpoint design

A useful response:

```json
{
  "status": "ready",
  "service": "langchain-api",
  "version": "1.0.0"
}
```

An internal diagnostic endpoint may expose dependency status to authorized operators.

Do not expose internal credentials, connection strings, or detailed infrastructure information publicly.

---

# 20. Logging and Monitoring

## 20.1 Logging

Logs capture application events.

Important events:

- Application startup.
- Application shutdown.
- Request accepted.
- Model invocation.
- Tool execution.
- Retrieval completed.
- Retry attempted.
- Job failed.
- Database unavailable.
- Deployment version changed.

## 20.2 Structured logging

Prefer structured JSON logs over unstructured print statements.

Example:

```python
import logging

logger = logging.getLogger("langchain-api")

logger.info(
    "model_request_completed",
    extra={
        "request_id": "req-123",
        "model": "configured-model",
        "latency_ms": 850,
    },
)
```

The final JSON representation depends on the logging formatter.

Avoid logging complete prompts, model responses, credentials, or personal information by default.

## 20.3 Correlation IDs

A correlation ID links events belonging to one request.

```text
Request
  |
  +---- API Log
  |
  +---- Retrieval Log
  |
  +---- Model Log
  |
  +---- Tool Log
  |
  +---- Response Log
```

Generate or validate correlation IDs at the application boundary.

Do not trust arbitrary client-supplied values without validation.

## 20.4 Metrics

Important operational metrics:

| Metric          | Purpose                   |
| --------------- | ------------------------- |
| Request count   | Traffic volume            |
| Error rate      | Application reliability   |
| P95 latency     | Tail response performance |
| Active requests | Concurrency               |
| Queue depth     | Background workload       |
| Model failures  | Provider health           |
| Tool failures   | Integration reliability   |
| Token usage     | Model consumption         |
| Cost            | Financial operations      |
| Memory and CPU  | Infrastructure health     |

## 20.5 Alerting

Examples of alert conditions:

- Error rate exceeds threshold.
- P95 latency exceeds SLO.
- Queue age becomes excessive.
- Database connection pool is exhausted.
- Provider rate-limit errors increase.
- Worker restarts become frequent.
- Cost exceeds budget.

Alerts should be actionable and tied to a documented response procedure.

---

# 21. Distributed Tracing and Observability

## 21.1 Why distributed tracing?

A request may travel through multiple services.

Distributed tracing connects these operations into one execution trace.

```text
HTTP Request
    |
    +---- Authentication
    |
    +---- RAG Service
    |       |
    |       +---- Embedding
    |       |
    |       +---- Vector Search
    |
    +---- Model Call
    |
    +---- Tool Call
    |
    +---- Response
```

## 21.2 LangSmith tracing

Environment configuration:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_api_key
LANGSMITH_PROJECT=production-agent
```

LangChain integrations can produce traces for supported operations.

Review trace capture, retention, and data-sharing settings before enabling production tracing.

## 21.3 OpenTelemetry

OpenTelemetry provides vendor-neutral instrumentation for:

- Traces.
- Metrics.
- Logs.

It can complement LangSmith.

Use OpenTelemetry for application and infrastructure visibility, and LangSmith for LangChain-oriented execution traces and evaluation workflows where appropriate.

## 21.4 Observability architecture

```text
            LANGCHAIN APPLICATION
                     |
          +----------+----------+
          |          |          |
          v          v          v
        Logs       Metrics     Traces
          |          |          |
          +----------+----------+
                     |
                     v
             OBSERVABILITY STACK
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Dashboards  Alerts    Analysis
```

## 21.5 Trace metadata

Useful metadata:

```text
request_id
deployment_version
environment
tenant_id
workflow_name
model_name
prompt_version
tool_name
latency_ms
input_tokens
output_tokens
```

Only include metadata that is safe and necessary.

## 21.6 Production observability rules

- Avoid logging secrets.
- Redact sensitive input.
- Control trace sampling.
- Monitor telemetry pipeline failures.
- Set retention policies.
- Track application and provider latency separately.
- Keep audit records separate from ordinary debugging traces.

---

# 22. Error Handling and Incident Management

## 22.1 Failure categories

| Failure        | Example                  | Response                                |
| -------------- | ------------------------ | --------------------------------------- |
| Configuration  | Missing API key          | Fail startup                            |
| Authentication | Invalid credential       | Reject request                          |
| Provider       | Rate limit               | Controlled retry                        |
| Network        | Timeout                  | Bounded retry or fallback               |
| Database       | Connection failure       | Recover or degrade                      |
| Tool           | External API unavailable | Fallback or controlled failure          |
| Retrieval      | No relevant documents    | Return appropriate no-evidence response |
| Agent          | Execution limit reached  | Stop safely                             |
| Validation     | Invalid output           | Reject or repair within policy          |

## 22.2 Error classification

Separate:

- Retryable failures.
- Non-retryable failures.
- User input errors.
- Authorization failures.
- Infrastructure failures.
- Business-rule failures.

Do not retry every exception.

## 22.3 Global exception handling

Example:

```python
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


logger = logging.getLogger(__name__)

app = FastAPI()


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.exception(
        "unexpected_application_error",
        extra={
            "path": request.url.path,
        },
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred.",
        },
    )
```

A production implementation should also capture a validated correlation ID and avoid exposing exception details to clients.

## 22.4 Incident management lifecycle

```text
Incident Detected
       |
       v
Alert Triggered
       |
       v
Severity Assessment
       |
       v
Mitigation
       |
       v
Service Recovery
       |
       v
Root Cause Analysis
       |
       v
Corrective Actions
       |
       v
Post-Incident Review
```

## 22.5 Incident severity

An example classification:

| Severity | Description                                |
| -------- | ------------------------------------------ |
| SEV-1    | Critical outage or major security incident |
| SEV-2    | Significant production degradation         |
| SEV-3    | Limited functionality or partial failure   |
| SEV-4    | Minor issue with workaround                |

Define severity and escalation rules according to organizational policy.

---

# 23. Reliability and Disaster Recovery

## 23.1 Reliability engineering

Production reliability requires more than uptime.

Consider:

- Failure isolation.
- Data durability.
- Recoverability.
- Dependency availability.
- Retry safety.
- Backup integrity.
- Deployment rollback.
- Incident response.

## 23.2 Retry policy

A retry policy should define:

- Retryable errors.
- Maximum attempts.
- Backoff.
- Jitter.
- Overall deadline.
- Idempotency behavior.

Never retry irreversible tool actions without deduplication or explicit recovery logic.

## 23.3 Circuit breakers

Circuit breakers protect services from repeatedly calling unhealthy dependencies.

States:

```text
CLOSED
  |
  | Failure threshold exceeded
  v
OPEN
  |
  | Recovery timeout
  v
HALF-OPEN
  |
  +---- Success ----> CLOSED
  |
  +---- Failure ----> OPEN
```

## 23.4 Graceful shutdown

When a container or worker is stopped:

1. Stop accepting new work.
2. Allow in-flight requests to finish within a configured grace period.
3. Persist necessary state.
4. Release connections.
5. Stop background tasks safely.
6. Exit.

For queue workers, make sure jobs can be retried or resumed after interruption.

## 23.5 Backup and restore

Define:

- Recovery Point Objective (RPO).
- Recovery Time Objective (RTO).

RPO describes how much data loss is acceptable.

RTO describes how long recovery may take.

Example:

```text
RPO = 15 minutes
RTO = 60 minutes
```

These are illustrative targets.

## 23.6 Disaster recovery plan

A practical plan should cover:

- Database restoration.
- Vector index reconstruction.
- Object storage recovery.
- Secret restoration.
- Application redeployment.
- DNS or traffic rerouting.
- Credential rotation.
- Verification of restored data.

Vector indexes may be rebuildable from source documents, but the ingestion pipeline, source data, metadata, and embedding configuration must also be preserved.

---

# 24. Security Operations

## 24.1 Production security requirements

- Authentication.
- Authorization.
- TLS.
- Secret management.
- Network segmentation.
- Dependency scanning.
- Container scanning.
- Audit logging.
- Data retention.
- Access control.
- Rate limiting.

## 24.2 Protect model credentials

Do not expose provider keys to frontend applications.

Correct architecture:

```text
Frontend
   |
   v
Backend API
   |
   v
Secret Manager
   |
   v
Model Provider
```

The backend uses the credential.

## 24.3 Tool security

Every external tool should have:

- An explicit permission scope.
- Input validation.
- Timeout.
- Output limits.
- Audit events.
- Appropriate identity.
- Authorization checks.

An agent's ability to select a tool does not grant the user permission to execute that tool.

## 24.4 Prompt injection operations

Production controls should include:

- Treat retrieved documents as untrusted input.
- Separate instructions from external content.
- Restrict tools.
- Enforce authorization outside the model.
- Validate tool arguments.
- Require approval for high-impact actions.
- Monitor unusual tool execution.

Prompt instructions alone are not a complete security boundary.

## 24.5 Data protection

Apply:

- Encryption in transit.
- Encryption at rest.
- Data classification.
- PII redaction.
- Retention policies.
- Tenant isolation.
- Data residency controls.
- Secure deletion procedures.

## 24.6 Supply-chain security

- Pin dependencies.
- Scan packages.
- Verify container images.
- Restrict build permissions.
- Protect CI/CD credentials.
- Review third-party actions.
- Track software provenance.
- Patch vulnerable base images.

---

# 25. Deployment Strategies and Release Management

## 25.1 Rolling deployment

Gradually replace old application instances with new ones.

```text
Version 1:  API 1 | API 2 | API 3
                    |
                    v
Version 2:  API 1 | API 2 | API 3
```

Advantages:

- Reduced downtime.
- Gradual rollout.

Risks:

- Old and new versions may run simultaneously.
- Database and message compatibility must be maintained.

## 25.2 Blue-green deployment

Maintain two production environments.

```text
              TRAFFIC
                 |
                 v
           LOAD BALANCER
                 |
          +------+------+
          |             |
          v             v
      BLUE V1        GREEN V2
      CURRENT        NEW
```

After validation, route traffic to the new environment.

Advantages:

- Fast traffic switching.
- Clear rollback path.

## 25.3 Canary deployment

Release to a small percentage of traffic first.

```text
              TRAFFIC
                 |
          +------+------+
          |             |
          v             v
       VERSION 1     VERSION 2
         95%            5%
```

Monitor:

- Error rate.
- Latency.
- Cost.
- Model output quality.
- Tool success.
- Retrieval quality.

Increase traffic only when the new version passes the acceptance criteria.

## 25.4 Rollback

Rollback should restore a known-good application version.

Keep:

- Previous container images.
- Previous configuration versions.
- Compatible database migration plans.
- Prompt versions.
- Graph versions.
- Deployment metadata.

A rollback must account for irreversible data changes and external side effects.

## 25.5 Prompt and model release management

Application code is not the only thing that changes.

Track versions of:

- System prompts.
- Model identifiers.
- Model parameters.
- Retrieval configuration.
- Tool schemas.
- Agent graphs.
- Output schemas.
- Evaluation datasets.

A prompt change can materially alter application behavior without changing the application binary.

---

# 26. Database Migrations and Versioning

## 26.1 Why migrations matter

Production databases evolve over time.

Changes may include:

- New columns.
- New tables.
- Indexes.
- Constraints.
- Data transformations.
- Vector metadata changes.

## 26.2 Alembic

Alembic is commonly used for SQLAlchemy database migrations.

Example:

```bash
alembic init migrations
```

Generate a migration:

```bash
alembic revision --autogenerate -m "add conversation table"
```

Apply migrations:

```bash
alembic upgrade head
```

Review autogenerated migrations before applying them. They may not correctly infer every required data migration.

## 26.3 Expand-and-contract migration

A safer production pattern:

1. Add a backward-compatible schema change.
2. Deploy code that supports old and new schema.
3. Migrate existing data.
4. Switch application behavior.
5. Remove obsolete fields in a later release.

This reduces the risk of application and database version incompatibility during rolling deployment.

## 26.4 Vector index versioning

Record:

- Embedding model.
- Embedding dimensions.
- Chunking strategy.
- Text normalization version.
- Metadata schema.
- Source document version.

Changing embedding models or dimensions may require a new index and re-embedding.

Do not mix incompatible embedding spaces in one retrieval operation.

---

# 27. Production Cost and Resource Operations

## 27.1 Infrastructure cost categories

A LangChain deployment may incur:

- Model API costs.
- Embedding costs.
- Vector database costs.
- Relational database costs.
- Redis costs.
- Container compute costs.
- Network transfer.
- Object storage.
- Observability costs.

## 27.2 Cost monitoring

Track:

```text
Requests per day
Input tokens
Output tokens
Model cost
Embedding cost
Database cost
Worker cost
Cache hit ratio
Cost per successful task
```

## 27.3 Resource limits

Define limits for:

- CPU.
- Memory.
- Worker concurrency.
- Queue depth.
- Request duration.
- Model tokens.
- Tool calls.
- Database connections.

## 27.4 Autoscaling

Scale using workload-relevant signals.

Examples:

- API request rate.
- Active requests.
- Queue depth.
- Worker utilization.
- Pending agent runs.

Do not scale only from CPU when model inference is predominantly an external I/O operation.

## 27.5 Cost alerts

Define:

- Daily budget.
- Monthly budget.
- Per-tenant budget.
- Unusual usage alerts.
- Model cost thresholds.
- Queue and compute cost thresholds.

Budget enforcement should happen before unnecessary expensive operations are started.

---

# 28. Operational Runbooks

A runbook documents the exact steps operators should follow during common incidents.

## 28.1 Application unavailable

**Symptoms:**

- Health check fails.
- API returns errors.
- Requests time out.

**Investigation:**

```bash
docker ps
docker logs langchain-api
```

For Kubernetes:

```bash
kubectl get pods
kubectl describe pod <pod-name>
kubectl logs <pod-name>
```

**Actions:**

1. Check application process.
2. Inspect recent deployments.
3. Check environment configuration.
4. Verify database connectivity.
5. Verify model provider availability.
6. Roll back if the latest release caused the failure.

## 28.2 Model provider unavailable

**Symptoms:**

- Provider requests fail.
- Rate-limit errors increase.
- Model latency increases.

**Actions:**

1. Check provider status.
2. Inspect provider error codes.
3. Check quota and rate limits.
4. Verify credentials.
5. Apply bounded retry behavior.
6. Use an approved fallback if available.
7. Notify users of degraded functionality.

Do not automatically route sensitive data to an unapproved alternative provider.

## 28.3 Database unavailable

**Symptoms:**

- Connection errors.
- Failed persistence.
- Readiness failures.

**Actions:**

1. Check database health.
2. Check network connectivity.
3. Check connection pool usage.
4. Inspect recent migrations.
5. Restore connectivity.
6. Verify data consistency.

Do not delete persistent volumes as an incident recovery shortcut.

## 28.4 Queue backlog

**Symptoms:**

- Jobs remain pending.
- Job age increases.
- Worker utilization is high.

**Actions:**

1. Check queue depth.
2. Inspect worker health.
3. Check downstream provider latency.
4. Check retry volume.
5. Scale workers within provider quotas.
6. Identify poison jobs.
7. Move unrecoverable jobs to a dead-letter workflow.

## 28.5 Unexpected cost increase

**Symptoms:**

- Token consumption spikes.
- Provider bill increases.
- Agent execution becomes longer.

**Actions:**

1. Identify the affected model.
2. Inspect request volume.
3. Check average tokens per request.
4. Check agent iteration count.
5. Check retry frequency.
6. Identify cache hit-rate changes.
7. Apply budget controls.
8. Roll back problematic prompt or workflow changes if necessary.

---

# 29. Production Deployment Project

This section combines the deployment concepts into a practical project.

## 29.1 Project objective

Deploy a LangChain application with:

- FastAPI.
- LangChain model integration.
- Docker.
- PostgreSQL.
- Redis.
- Environment configuration.
- Health checks.
- Structured logging.
- CI testing.
- Production monitoring.

## 29.2 Project structure

```text
langchain-deployment/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── api/
│   │   └── routes/
│   │       ├── chat.py
│   │       └── health.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── services/
│   │   └── model_service.py
│   │
│   └── schemas/
│       └── chat.py
│
├── tests/
│   ├── test_health.py
│   └── test_chat.py
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

## 29.3 Deployment phases

### Phase 1: Application development

- Implement model service.
- Implement API endpoints.
- Add request validation.
- Add exception handling.
- Add tests.

### Phase 2: Containerization

- Create Dockerfile.
- Add `.dockerignore`.
- Build image.
- Run container locally.

### Phase 3: Infrastructure

- Configure PostgreSQL.
- Configure Redis.
- Configure persistent volumes.
- Configure secrets.
- Configure network access.

### Phase 4: CI/CD

- Run lint.
- Run tests.
- Build image.
- Scan image.
- Publish image.
- Deploy to staging.

### Phase 5: Production

- Configure health checks.
- Configure logging.
- Configure tracing.
- Configure alerts.
- Configure backups.
- Configure scaling.
- Test rollback.

## 29.4 Production acceptance criteria

The application should:

- Start using documented configuration.
- Reject invalid requests.
- Handle provider timeouts.
- Avoid leaking credentials.
- Return controlled errors.
- Expose health endpoints.
- Preserve required state.
- Recover from restart.
- Support controlled deployments.
- Produce useful operational telemetry.

---

# 30. Common Deployment Mistakes

## 30.1 Using development mode in production

Problem:

- Debugging features may be enabled.
- Reload behavior is not production-oriented.
- Process management is insufficient.

Solution:

Use a production server configuration and managed process lifecycle.

## 30.2 Hardcoding API keys

Problem:

- Credential leakage.
- Difficult rotation.
- Environment coupling.

Solution:

Use environment injection and a secrets manager.

## 30.3 Using in-memory persistence for durable state

Problem:

- State can disappear on restart.
- Multiple replicas do not share state.

Solution:

Use durable persistence appropriate to the application.

## 30.4 Running API and background jobs in one uncontrolled process

Problem:

- Long-running work can block request handling.
- Resource contention increases.
- Scaling becomes difficult.

Solution:

Separate API and worker processes where workloads justify it.

## 30.5 No health checks

Problem:

- Unhealthy instances may continue receiving traffic.
- Deployment failures are harder to detect.

Solution:

Implement meaningful liveness and readiness checks.

## 30.6 No dependency locking

Problem:

- Builds can resolve different package versions.
- Production behavior becomes unpredictable.

Solution:

Use a tested lockfile and reproducible build.

## 30.7 Logging complete prompts and responses

Problem:

- Sensitive information exposure.
- High storage cost.
- Compliance issues.

Solution:

Use structured, redacted, purpose-limited telemetry.

## 30.8 Scaling without considering provider quotas

Problem:

- More replicas can increase rate-limit errors.
- Retries can worsen provider congestion.

Solution:

Coordinate application concurrency with provider limits.

## 30.9 No rollback strategy

Problem:

- Failed releases remain active.
- Recovery takes longer.

Solution:

Preserve immutable images and versioned configuration.

## 30.10 Treating every LangChain application as an Agent Server application

Problem:

- Unnecessary infrastructure.
- More operational complexity.

Solution:

Choose the simplest deployment model that satisfies execution, persistence, and scaling requirements.

---

# 31. Interview Questions and Answers

## Beginner

### 1. What is deployment?

Deployment is the process of making an application available in a target environment for users or other services.

### 2. What is the difference between development and production?

Development prioritizes iteration and debugging. Production prioritizes reliability, security, scalability, observability, and controlled releases.

### 3. What is Docker?

Docker packages an application and its dependencies into a container image that can run consistently across supported environments.

### 4. Why use FastAPI with LangChain?

FastAPI provides an HTTP interface, request validation, API documentation, and asynchronous endpoint support for LangChain services.

### 5. What is environment configuration?

It is the practice of supplying environment-specific settings without hardcoding them into application code.

### 6. What is CI/CD?

CI/CD automates code validation, testing, building, and delivery or deployment.

### 7. What is a health check?

A health check allows infrastructure to determine whether an application is alive or ready to receive requests.

## Intermediate

### 8. What is the difference between liveness and readiness?

Liveness determines whether a process should continue running. Readiness determines whether it should receive traffic.

### 9. What is horizontal scaling?

Adding more application instances to distribute workload and increase capacity.

### 10. What is vertical scaling?

Increasing the CPU, memory, or other resources of an existing instance.

### 11. What is Docker Compose?

A tool for defining and running multi-container applications through a Compose configuration.

### 12. What is Kubernetes?

A container orchestration platform that manages scheduling, scaling, networking, and lifecycle operations.

### 13. What is a secrets manager?

A service that securely stores, controls access to, and often rotates sensitive credentials.

### 14. What is a rolling deployment?

A release strategy that gradually replaces existing instances with new instances.

### 15. What is a background worker?

A process that handles tasks outside the main request-response path.

## Advanced

### 16. What is LangGraph Agent Server?

A runtime for deploying and operating graph-based agent workloads with capabilities such as persistence, task execution, and streaming.

### 17. When would you use Agent Server instead of FastAPI?

Use Agent Server when its graph execution, persistence, threading, streaming, and runtime capabilities fit the application. Use FastAPI for conventional APIs or when custom service architecture is more appropriate.

### 18. What is the difference between LangChain, LangGraph, and LangSmith?

LangChain provides application abstractions, LangGraph provides stateful orchestration, and LangSmith provides observability and evaluation capabilities.

### 19. Why separate API and worker services?

They have different resource requirements and scaling behavior. Separating them prevents long-running jobs from consuming all API capacity.

### 20. What is graceful shutdown?

It is the controlled process of stopping new work, finishing or safely interrupting active work, persisting necessary state, and releasing resources.

### 21. How do you deploy a stateful LangGraph application?

Use an appropriate persistence backend and deployment runtime, ensure state is durable, and validate recovery and thread behavior.

### 22. How do you manage database migrations during rolling deployments?

Use backward-compatible expand-and-contract migrations so old and new application versions can operate during the transition.

### 23. What is blue-green deployment?

A release strategy using two environments, where traffic is switched from the old environment to a validated new environment.

### 24. What is a canary deployment?

A release strategy that sends a small percentage of traffic to a new version before increasing exposure.

### 25. Why is a container health check insufficient for a LangChain application?

A running process may still have failed database connectivity, broken configuration, or unavailable critical dependencies. Application readiness must reflect its actual ability to serve requests.

## Expert

### 26. How would you design a production LangChain architecture?

Separate API, orchestration, model access, retrieval, tools, persistence, and observability. Use managed or self-hosted infrastructure according to security and operational requirements.

### 27. How do you deploy LangChain applications across multiple cloud environments?

Use containerized services, infrastructure-as-code, environment-specific configuration, portable application interfaces, and cloud-specific managed services behind stable application boundaries.

### 28. How do you prevent deployment failures caused by package incompatibility?

Use tested dependency lockfiles, automated integration tests, controlled upgrades, reproducible builds, and staging deployments.

### 29. How would you design disaster recovery for a RAG application?

Back up source documents, relational data, metadata, persistence state, and configuration. Define RPO and RTO, test restoration, and validate that vector indexes can be reconstructed when needed.

### 30. How do you deploy long-running agents safely?

Use durable execution, bounded retries, checkpointing where appropriate, worker isolation, graceful shutdown, idempotent external actions, and observable queue operations.

### 31. How do you scale Agent Server?

Choose a deployment mode appropriate to the workload and scale API and worker capacity according to their independent bottlenecks. Monitor queue depth, request volume, and execution latency.

### 32. How do you handle a model provider outage?

Classify provider errors, apply bounded retries, use an approved fallback where available, enforce deadlines, and communicate degraded functionality.

### 33. What should trigger a production rollback?

A sustained breach of critical reliability or latency objectives, severe quality regression, security failure, or a release-related incident may justify rollback.

### 34. Why is observability necessary for LangChain production systems?

It connects model, retrieval, tool, and infrastructure behavior so teams can diagnose failures, latency, quality degradation, and cost changes.

### 35. What is the most important production deployment principle?

Deploy reproducibly, protect credentials, persist required state, monitor actual behavior, and maintain a tested recovery path.

---

# 32. Advanced Practical Exercises

## Exercise 1: FastAPI deployment

Build a LangChain API with:

- Request validation.
- Model integration.
- Async execution.
- Exception handling.
- Health endpoints.
- Unit tests.

## Exercise 2: Docker deployment

Containerize the application.

Requirements:

- Minimal base image.
- Non-root user.
- Dependency lockfile.
- `.dockerignore`.
- Environment-based configuration.
- Container health check.

## Exercise 3: Docker Compose infrastructure

Deploy:

- FastAPI.
- PostgreSQL.
- Redis.
- Vector database.

Test service dependencies, persistence, and restart behavior.

## Exercise 4: LangGraph Agent Server

Create a stateful graph and:

- Configure `langgraph.json`.
- Run `langgraph dev`.
- Test graph execution.
- Run a Docker-based local environment.
- Deploy to a supported Agent Server environment.

## Exercise 5: CI/CD

Build a GitHub Actions workflow that:

- Runs linting.
- Runs tests.
- Performs dependency checks.
- Builds a container.
- Scans the image.
- Publishes an immutable image.

## Exercise 6: Kubernetes deployment

Deploy the API with:

- Deployment.
- Service.
- Secrets.
- Readiness probe.
- Liveness probe.
- Resource requests and limits.
- Horizontal scaling.

## Exercise 7: Observability

Implement:

- Structured logs.
- Correlation IDs.
- LangSmith tracing.
- Request latency metrics.
- Token usage metrics.
- Error alerts.

## Exercise 8: Disaster recovery

Simulate:

- Database failure.
- Worker interruption.
- Provider outage.
- Application rollback.

Document recovery steps and measure actual recovery time.

## Exercise 9: Canary deployment

Deploy two application versions.

Measure:

- Error rates.
- Latency.
- Model quality.
- Cost.
- Tool success.

Define explicit promotion and rollback thresholds.

## Exercise 10: Enterprise deployment

Design and implement a complete system with:

- FastAPI API layer.
- LangChain services.
- LangGraph workflows.
- PostgreSQL persistence.
- Redis.
- Vector database.
- Background workers.
- Docker.
- Kubernetes or a managed container platform.
- CI/CD.
- Secret management.
- Monitoring.
- Disaster recovery.

---

# 33. Production Deployment Checklist

## Application

- [ ] Application logic is separated from API routes.
- [ ] Request and response schemas are validated.
- [ ] Exceptions are handled safely.
- [ ] Async execution is used where appropriate.
- [ ] Long-running work is isolated when necessary.
- [ ] Request deadlines are configured.

## Configuration

- [ ] Environment variables are documented.
- [ ] `.env.example` is available.
- [ ] Production secrets are managed securely.
- [ ] Environment configurations are separated.
- [ ] Configuration is validated during startup.

## Dependencies

- [ ] Python version is defined.
- [ ] Dependencies are locked.
- [ ] Breaking changes are reviewed.
- [ ] Security scans are performed.
- [ ] Builds are reproducible.

## Docker

- [ ] Dockerfile is production-oriented.
- [ ] Container runs as non-root.
- [ ] Secrets are not baked into the image.
- [ ] Base images are trusted and pinned.
- [ ] Image scanning is enabled.
- [ ] Resource limits are configured.

## Databases

- [ ] Persistent storage is configured.
- [ ] Connection pooling is appropriate.
- [ ] Database access is restricted.
- [ ] Backups are automated.
- [ ] Restore procedures are tested.
- [ ] Migrations are controlled.

## LangChain and LangGraph

- [ ] Model integrations are validated.
- [ ] Provider timeouts are configured.
- [ ] Agent execution limits exist.
- [ ] Required graph persistence is durable.
- [ ] Tool permissions are enforced.
- [ ] Prompt and graph versions are tracked.
- [ ] Provider fallbacks are controlled.

## CI/CD

- [ ] Linting runs automatically.
- [ ] Unit tests run automatically.
- [ ] Integration tests run automatically.
- [ ] Container builds are automated.
- [ ] Deployment credentials are protected.
- [ ] Staging is validated.
- [ ] Rollback is documented.

## Monitoring

- [ ] Liveness endpoint exists.
- [ ] Readiness endpoint exists.
- [ ] Structured logs are available.
- [ ] Correlation IDs are propagated.
- [ ] Latency is monitored.
- [ ] Provider errors are monitored.
- [ ] Queue depth is monitored.
- [ ] Token and cost usage are tracked.
- [ ] Alerts have owners and runbooks.

## Security and recovery

- [ ] Authentication is enabled.
- [ ] Authorization is enforced.
- [ ] TLS is configured.
- [ ] Secrets are rotated.
- [ ] Sensitive logs are redacted.
- [ ] Network access is restricted.
- [ ] Disaster recovery is documented.
- [ ] Restore procedures are tested.

---

# 34. Quick Revision

| Concept            | Key idea                                   |
| ------------------ | ------------------------------------------ |
| Deployment         | Making an application available            |
| Operations         | Maintaining application reliability        |
| FastAPI            | HTTP API framework                         |
| Docker             | Containerization                           |
| Docker Compose     | Multi-container development and deployment |
| Kubernetes         | Container orchestration                    |
| CI/CD              | Automated integration and release          |
| Secrets Manager    | Secure credential storage                  |
| Liveness           | Process is alive                           |
| Readiness          | Instance can receive traffic               |
| Horizontal scaling | Add instances                              |
| Vertical scaling   | Increase instance resources                |
| Worker             | Executes background jobs                   |
| Queue              | Coordinates asynchronous work              |
| LangGraph          | Stateful workflow orchestration            |
| Agent Server       | Runtime for agent workloads                |
| LangSmith          | Tracing, evaluation, and observability     |
| Rolling deployment | Gradual instance replacement               |
| Blue-green         | Switch between two environments            |
| Canary             | Gradual traffic exposure                   |
| Rollback           | Restore a known-good release               |
| RPO                | Acceptable data-loss window                |
| RTO                | Acceptable recovery duration               |
| Graceful shutdown  | Stop work safely                           |
| Health check       | Verify application condition               |
| Runbook            | Documented incident procedure              |

## Deployment maturity progression

```text
Level 1: Local Application
          |
Level 2: Environment Configuration
          |
Level 3: FastAPI Service
          |
Level 4: Docker Container
          |
Level 5: Persistent Infrastructure
          |
Level 6: CI/CD Pipeline
          |
Level 7: Production Monitoring
          |
Level 8: Scaling and Reliability
          |
Level 9: Security and Disaster Recovery
          |
Level 10: Enterprise Operations
```

**Core principle:** A LangChain application is not production-ready simply because its API responds successfully. Production readiness requires reproducible deployment, secure configuration, durable state where needed, controlled execution, operational visibility, and tested recovery procedures.

---

# 35. Official References

## LangChain

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)

## LangGraph

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangGraph CLI](https://langchain-ai.github.io/langgraph/cloud/reference/cli/)
- [LangGraph local development and server](https://langchain-ai.github.io/langgraph/tutorials/langgraph-platform/local-server/)
- [Agent Server runtime architecture](https://langchain-ai.github.io/langgraph/concepts/langgraph_server/)
- [Deployment options](https://docs.langchain.com/langsmith/deploy-overview)
- [Application setup with requirements.txt](https://langchain-ai.github.io/langgraph/cloud/deployment/setup/)

## LangSmith

- [LangSmith observability](https://docs.langchain.com/langsmith/observability)
- [Tracing with API](https://docs.langchain.com/langsmith/trace-with-api)
- [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)
- [LangSmith deployment](https://docs.langchain.com/langsmith/deploy-overview)

## FastAPI and Python

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [FastAPI deployment concepts](https://fastapi.tiangolo.com/deployment/)
- [Python documentation](https://docs.python.org/3/)
- [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)

## Infrastructure

- [Docker documentation](https://docs.docker.com/)
- [Docker Compose](https://docs.docker.com/compose/)
- [Kubernetes documentation](https://kubernetes.io/docs/)
- [GitHub Actions](https://docs.github.com/en/actions)
- [OpenTelemetry](https://opentelemetry.io/docs/)

---

**Chapter 30 complete — LangChain Deployment and Operations.**
