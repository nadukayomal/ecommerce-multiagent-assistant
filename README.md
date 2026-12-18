# E-Commerce Multi-Agent Customer Support Assistant

> **This project is still ongoing and under active development.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Core-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.0%2B-D71F00?logo=sqlalchemy&logoColor=white)](https://www.sqlalchemy.org/)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL%20%2B%20pgvector-3FCF8E?logo=supabase&logoColor=white)](https://supabase.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.9%2B-DC244C)](https://qdrant.tech/)
[![Pydantic](https://img.shields.io/badge/Pydantic-2.7%2B-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![LangFuse](https://img.shields.io/badge/LangFuse-3.0%2B-000000)](https://langfuse.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-Development-yellow.svg)](#project-status)

An in-development, multi-agent e-commerce customer support system built with Python, LangChain, LangGraph, Qdrant, Supabase PostgreSQL, pgvector, FastAPI, and LangFuse.

The system combines:

- Cache-Augmented Generation (CAG)
- Corrective Retrieval-Augmented Generation (CRAG)
- Semantic knowledge-base retrieval
- Short-term, long-term, episodic, and procedural memory
- CRM order, payment, shipment, ticket, and return operations
- Synthetic CRM data generation
- Structured AI/embedding/chat configuration
- Observability for LLM and tool operations

## Table of Contents

- [Problem and Solution](#problem-and-solution)
- [Features](#features)
- [Architecture](#architecture)
- [End-to-End Workflow](#end-to-end-workflow)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Knowledge-Base and Cache Setup](#knowledge-base-and-cache-setup)
- [Supabase Setup](#supabase-setup)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Project Status](#project-status)
- [Security Guidelines](#security-guidelines)
- [License](#license)

## Problem and Solution

### Problems Addressed

- Customers ask repeated support questions, causing avoidable LLM and retrieval costs.
- Standard RAG can return weak evidence and generate answers even when retrieval confidence is low.
- Customer history is distributed across chat turns, customer preferences, completed conversations, and live CRM records.
- Product availability and transactional information must come from CRM data, not cached knowledge.
- Static FAQ answers do not cover paraphrased or semantically similar questions.
- CRM, memory, vector retrieval, and LLM calls need consistent configuration and observability.
- Local and production database services require different setup and initialization steps.

### Implemented Solution

1. Embed a user query with the configured sentence-transformer model.
2. Check the Qdrant semantic CAG cache for a sufficiently similar answer.
3. On a cache hit, return the cached response immediately.
4. On a cache miss, run CRAG:
   - retrieve an initial set of documents;
   - calculate confidence;
   - expand retrieval if confidence is low;
   - generate an answer from the most relevant evidence.
5. Cache only confident CRAG answers.
6. Use the CRM tools and SQLAlchemy models for live customer, product, order, payment, shipment, ticket, and return data.
7. Store short-term and durable memory separately in Supabase PostgreSQL with pgvector.
8. Use LangFuse helpers for traces and observation updates.
9. Fall back to deterministic CRM fixtures when an external LLM or API is unavailable.

## Features

### Retrieval

- Parent-child and fixed knowledge-base chunking
- Sentence-transformer embeddings
- Qdrant semantic vector search
- Configurable retrieval `top_k` and similarity threshold
- Cache hit/miss handling
- Corrective retrieval with confidence thresholds
- Expanded retrieval after weak initial results
- FAQ-based CAG cache warming

### CRM and E-Commerce Operations

- Customer lookup by email, phone, customer ID, external ID, or name
- Product search by name, SKU, or category
- Order status, items, payments, and shipment tracking
- Support-ticket creation
- Return/refund request creation
- Product and customer terminal lookup utilities
- Read-only CRM serialization
- Synthetic CRM data generation with deterministic fallbacks

### Memory

- Conversation and conversation-turn schemas
- Short-term conversation history with TTL and turn limits
- Durable semantic memory facts
- Episodic conversation summaries
- Procedural support workflows
- Memory deduplication
- Memory decay, pruning, and soft deletion

### Reliability and Observability

- LLM and CRM generation fallbacks
- Database session cleanup
- Safe JSON parsing
- Cache availability checks
- LangFuse tracing helpers
- Loguru structured logging

## Architecture

```text
User query
    |
    v
RAGTool
    |
    +--> CAGCache -----------------> Similar cached answer found?
    |                                     |
    |                                     +--> Yes: return cached answer
    |                                     |
    |                                     +--> No
    v
CRAGService
    |
    +--> Initial Qdrant retrieval
    +--> Confidence calculation
    +--> Optional expanded retrieval
    +--> LLM answer generation
    |
    v
Cache confident response
    |
    v
CRM/Database tools or knowledge-base result
```

### Storage Responsibilities

| System | Responsibility |
|---|---|
| Qdrant | Knowledge-base embeddings and semantic CAG entries |
| Supabase PostgreSQL | CRM records and long-term memory |
| pgvector | Semantic memory and episodic/procedural embeddings |
| LangFuse | Traces, observations, metadata, and prompt retrieval |
| Local files | FAQ, policy, guide, and product knowledge sources |

## End-to-End Workflow

### Knowledge Question

1. Receive a user question.
2. Embed it with the configured sentence-transformer.
3. Search the CAG collection for a nearest cached answer.
4. Return it immediately when similarity meets the configured threshold.
5. If no cache entry exists, initialize CRAG.
6. Search the knowledge-base collection.
7. Calculate retrieval confidence.
8. Expand document retrieval when confidence is below the CRAG threshold.
9. Format the selected evidence.
10. Generate an answer with the configured chat model.
11. Store the answer only when confidence is acceptable.

### CRM Question

1. Route the request to the CRM tool.
2. Map the external user ID to the internal CRM customer ID.
3. Run the relevant SQLAlchemy join or lookup.
4. Serialize ORM records into JSON-safe dictionaries.
5. Return a plain-text summary to the agent.

### Cache Rebuild

1. Load FAQ `**Q:**` / `A:` pairs from configured Markdown files.
2. Validate RAG and CAG embedding model/dimension compatibility.
3. Initialize the chat model and embedder.
4. Clear the CAG collection.
5. Store explicit FAQ answers directly in the cache.
6. Verify the cache entry count.
7. Search the first FAQ as a smoke test.

## Project Structure

```text
ecommerce-multiagent-assistant/
├── config/
│   ├── model.yaml                 # Chat, router, extractor models and provider URLs
│   └── rag.yaml                   # Chunking, embedding, retrieval, Qdrant and CAG settings
├── data/
│   ├── faq/                       # FAQ Markdown knowledge sources
│   │   ├── customer_support_faq.md
│   │   └── product_faq.md
│   ├── guides/                    # Optional guide documents
│   ├── policies/                  # Optional policy documents
│   └── vector_store/              # Local Qdrant storage when configured
├── scripts/
│   ├── build_cag_cache.py         # Clear and warm the semantic CAG cache
│   └── ingest_to_qdrant.py        # Run or clean knowledge-base ingestion
├── src/
│   ├── agents/tools/
│   │   ├── crm_tool.py            # CRM lookup and action dispatcher
│   │   └── rag_tool.py            # CAG/CRAG and raw Qdrant search tool
│   ├── api/
│   │   ├── main.py                # FastAPI application entry (in development)
│   │   ├── run.py                 # API runner stub (in development)
│   │   ├── schema.py              # API request/response schemas
│   │   ├── utils.py               # API utilities
│   │   └── routers/
│   │       └── chat.py            # Database-name lookup/script utility
│   ├── infrastructure/
│   │   ├── db/
│   │   │   ├── crm_models.py      # SQLAlchemy CRM ORM models
│   │   │   ├── crm_init.py        # CRM table verification and DDL application
│   │   │   ├── sql_client.py      # SQLAlchemy engine, session, memory tables
│   │   │   ├── supabase_client.py # REST client and Supabase compatibility helpers
│   │   │   ├── supabase_schema.py # Dynamic PostgreSQL/pgvector DDL generator
│   │   │   └── qdrant_client.py   # Qdrant connection, collections and search
│   │   ├── llm/
│   │   │   └── llm_provider.py    # Chat, router and extractor LLM factories
│   │   └── observability.py       # LangFuse tracing and prompt helpers
│   ├── memory/
│   │   ├── memory_schemas.py      # Conversation, fact, episode and procedure dataclasses
│   │   ├── memory_policy.py       # Scoring, decay, pruning and deduplication
│   │   ├── memory_ops.py          # Distill, recall and forget operations
│   │   ├── short_term_store.py    # Recent turn storage
│   │   ├── long_term_store.py     # Durable semantic fact storage
│   │   ├── episodic_store.py      # Conversation episode storage
│   │   └── procedural_store.py    # Reusable workflow storage
│   ├── prompts/
│   │   ├── rag_template.py        # RAG answer-generation template
│   │   └── memory_prompt.py       # LangFuse memory distillation prompts
│   ├── services/
│   │   ├── chat_service/
│   │   │   ├── cag_cache.py       # Semantic Qdrant cache
│   │   │   ├── cag_service.py     # Cache-first pipeline
│   │   │   ├── crag_service.py    # Corrective retrieval pipeline
│   │   │   └── rag_service.py     # Qdrant retriever and RAG chain
│   │   ├── crm_service/
│   │   │   ├── crm_db_client.py   # Read-only CRM ORM query client
│   │   │   └── crm_llm_data_generation.py
│   │   │                           # Synthetic CRM data and fallback templates
│   │   └── ingest_service/
│   │       ├── chunkers.py        # Parent-child and fixed chunk strategies
│   │       ├── embedder.py        # OpenAI, Hugging Face, and hash embedders
│   │       └── pipeline.py        # Knowledge-source loading and ingestion
│   └── utils/
│       ├── config_utils.py         # YAML and environment configuration
│       ├── log_utils.py            # Logging helpers
│       └── rag_utils.py            # Document formatting, confidence and FAQ parsing
├── test/
│   ├── crm_service_test.py         # CRM and synthetic-data tests
│   ├── ingest_pipeline_test.py     # Ingestion and Qdrant tests
│   ├── llm_provider_test.py        # LLM provider interface tests
│   ├── memory_types_test.py        # Memory dataclass and short-term store tests
│   └── utils_test.py               # Configuration utility tests
├── pyproject.toml                   # Python package and dependencies
├── requirements.txt                 # Pinned runtime dependency groups
└── README.md
```

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI, Uvicorn, Pydantic |
| AI Orchestration | LangChain, LangGraph |
| Chat Models | OpenRouter/OpenAI-compatible chat providers |
| Embeddings | Hugging Face Sentence Transformers |
| Vector Store | Qdrant |
| CRM Database | Supabase PostgreSQL |
| SQL ORM | SQLAlchemy, psycopg |
| Vector PostgreSQL Type | pgvector |
| Database Migration | Alembic |
| REST/Supabase SDK | supabase-py |
| Observability | LangFuse |
| Logging | Loguru |
| Testing | pytest |
| Synthetic/ML Support | NumPy, scikit-learn, PyTorch, Pandas |

## Requirements

- Python 3.10 or later
- A virtual environment
- Supabase project credentials for CRM/memory database access
- Qdrant Cloud credentials or a local Qdrant persist directory
- OpenRouter or Groq credentials for configured chat models
- Hugging Face access if the configured sentence-transformer is not cached locally

## Configuration

### RAG and CAG

`config/rag.yaml` controls:

- Source directories
- Chunking strategy and sizes
- Sentence-transformer model
- Embedding dimension
- Retrieval count and threshold
- Vector-store collection
- Chat generation settings
- CRAG confidence and expanded retrieval
- CAG collection, TTL, similarity threshold, and cache size

### Models and Providers

`config/model.yaml` controls:

- Router model
- Extractor model
- Chat model
- OpenRouter base URL
- Groq base URL

### Environment Variables

Create a `.env` file in the repository root:

```dotenv
# Chat and model providers
OPENROUTER_API_KEY=your-openrouter-key
GROQ_API_KEY=your-groq-key

# Supabase REST API
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your-anon-key

# Supabase PostgreSQL SQLAlchemy connection
SUPABASE_DB_URL=postgresql+psycopg://postgres.your-project:your-password@aws-0-region.pooler.supabase.com:5432/postgres

# Qdrant
QDRANT_URL=https://your-qdrant-host
QDRANT_API_KEY=your-qdrant-key
QDRANT_COLLECTION_NAME=support_agent_kb

# LangFuse
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

For local Qdrant, omit `QDRANT_URL` and `QDRANT_API_KEY` and configure `rag.vector_store.persist_directory`.

Never commit `.env`, database passwords, API keys, Supabase service-role keys, or real user data.

## Installation

### Windows

```powershell
cd "D:\sample projects\agentic_customer"

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell script execution is disabled:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Editable installation is also available through `pyproject.toml`:

```powershell
python -m pip install -e .
```

## Running the Project

### Run the Memory Test File

```powershell
.\.venv\Scripts\python.exe -m pytest -q test/memory_types_test.py
```

### Ingest the Knowledge Base into Qdrant

```powershell
.\.venv\Scripts\python.exe scripts\ingest_to_qdrant.py
```

To delete a collection, uncomment or use the `delete_collection()` helper in the script and call it with the target collection name.

### Warm the CAG Cache

```powershell
.\.venv\Scripts\python.exe scripts\build_cag_cache.py
```

The script:

1. Parses FAQ Markdown.
2. Validates model/dimension compatibility.
3. Clears the existing CAG collection.
4. Stores FAQ answers.
5. Verifies the entry count.
6. Runs a smoke-test query.

### Run the Name Lookup Utility

```powershell
.\.venv\Scripts\python.exe -m src.api.routers.chat
```

This prints product names and customer names returned by Supabase.

### Run FastAPI

A FastAPI entry point is in development. Once `src/api/main.py` or `src/api/run.py` is completed, run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

## Knowledge-Base and Cache Setup

Place Markdown, text, or PDF content under `data/faq`, `data/policies`, or `data/guides`.

Then run:

```powershell
.\.venv\Scripts\python.exe scripts\ingest_to_qdrant.py
.\.venv\Scripts\python.exe scripts\build_cag_cache.py
```

FAQ entries should use this format:

```markdown
**Q: How can I return an item?**
A: Contact customer support within 30 days and provide the order number.
```

The FAQ parser accepts multiple Markdown lines after `A:` until the next `**Q:**`.

## Supabase Setup

1. Create a Supabase project.
2. Set `SUPABASE_DB_URL`, `SUPABASE_URL`, and `SUPABASE_ANON_KEY`.
3. Enable the `pgvector` extension in SQL Editor:

```sql
create extension if not exists vector;
```

4. Apply the generated CRM/memory schema using the initialization utilities.
5. Confirm the database can be reached:

```powershell
.\.venv\Scripts\python.exe -c "from src.infrastructure.db.sql_client import test_connection; print(test_connection())"
```

6. Verify CRM tables:

```powershell
.\.venv\Scripts\python.exe -c "from src.infrastructure.db.crm_init import check_crm_schema; print(check_crm_schema())"
```

## Testing

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run focused suites:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test/memory_types_test.py
.\.venv\Scripts\python.exe -m pytest -q test/crm_service_test.py
.\.venv\Scripts\python.exe -m pytest -q test/ingest_pipeline_test.py
.\.venv\Scripts\python.exe -m pytest -q test/utils_test.py
```

The CRM tests use in-memory SQLite and seed realistic CRM records. Memory tests use a fake SQLAlchemy session so they do not require live Supabase access.

## Troubleshooting

### `ModuleNotFoundError: No module named 'psycopg'`

Install the PostgreSQL driver:

```powershell
.\.venv\Scripts\python.exe -m pip install "psycopg[binary]>=3.1"
```

Supabase URLs should use the PostgreSQL SQLAlchemy dialect. This project can use:

```text
postgresql+psycopg://...
```

### `SUPABASE_DB_URL must be set`

Set `SUPABASE_DB_URL` in `.env`, including the URL-encoded database password.

### `OPENROUTER_API_KEY is required`

Set `OPENROUTER_API_KEY` before initializing chat-based CRAG or synthetic CRM generation.

### `QDRANT_URL and QDRANT_API_KEY are missing`

Either configure Qdrant Cloud credentials or set `rag.vector_store.persist_directory` for local Qdrant storage.

### Embedding dimension mismatch

Ensure `rag.embedding.dimensions` matches the CAG collection `cag.vector_size` and the existing Qdrant collection.

### FAQ cache is empty

Confirm:

- FAQ Markdown files exist under `data/faq`;
- entries use `**Q: ...**` and `A: ...`;
- `SUPABASE_DB_URL` and LLM configuration are valid;
- Qdrant collection initialization succeeds.

### Database password was exposed

Rotate the password immediately in Supabase and update `.env`. Never paste a database URL containing credentials into logs or Git commits.

## Project Status

### Implemented

- Knowledge-base chunking and ingestion
- Hugging Face/Sentence-Transformer embeddings
- Qdrant search and collections
- CAG cache implementation
- CRAG retrieval and confidence logic
- CRM ORM models
- CRM read and action tools
- Synthetic CRM data with fallbacks
- Supabase SQL/REST clients
- Dynamic Supabase schema generation
- Memory schemas, policies and stores
- Memory unit tests
- LangFuse observability helpers

### In Development

- Complete FastAPI application wiring
- Agent routing and orchestration entry points
- Full memory-store integration
- Production-safe authentication and RLS user-context handling
- API endpoint coverage
- End-to-end agent tests
- Deployment and container configuration

## Security Guidelines

- Use environment variables for credentials.
- Use Supabase RLS and server-side authorization.
- Never place the Supabase service-role key in browser or client code.
- Map authenticated identities to CRM `customer_id` values before database writes.
- Add SQL/ORM parameter binding for every dynamic database value.
- Sanitize rendered LLM output before returning it to a UI.
- Redact secrets and credentials from logs and traceback attachments.
- Rotate credentials after accidental exposure.
- Add rate limiting and request size limits to public endpoints.
- Keep cache entries free of sensitive authentication secrets.

## Contributing

1. Create a focused feature branch.
2. Follow the existing `src/...` absolute import convention.
3. Add or update docstrings for public functions and classes.
4. Add focused tests under `test/`.
5. Run compile checks and relevant pytest suites.
6. Do not commit `.env`, virtual environments, cache files, or credentials.

```powershell
.\.venv\Scripts\python.exe -m compileall -q src scripts test
.\.venv\Scripts\python.exe -m pytest -q
```

## License

MIT License. See [LICENSE](LICENSE) when the repository license file is present.
