# ShopAssist AI

### E-commerce Customer Support Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3FCF8E?logo=supabase&logoColor=white)](https://supabase.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Search-DC244C)](https://qdrant.tech/)

ShopAssist AI is an e-commerce customer-support assistant. It routes customer
questions to the right source, so live order information comes from CRM data,
store guidance comes from the knowledge base, and customer preferences can be
remembered across conversations.

> **Project status:** Active development. Protect customer-facing and
> maintenance endpoints with your application’s authentication and
> authorization layer before production use.

## Table of contents

- [Main problems and solutions](#main-problems-and-solutions)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Core technology](#core-technology)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
- [Main API routes](#main-api-routes)
- [Test](#test)
- [Security notes](#security-notes)

## Main problems and solutions

| Main problem | How ShopAssist AI addresses it |
|---|---|
| Support questions need different kinds of information. | The LangGraph agent routes requests to CRM, knowledge search, web search, or a direct response. |
| Answers about orders and customer records must be current. | CRM tools retrieve transactional information from Supabase PostgreSQL rather than relying on generated or cached answers. |
| Store policies and product guidance can be hard to find across documents. | The ingestion pipeline indexes configured FAQ, policy, and guide content in Qdrant for retrieval. |
| Similar policy questions can cause repeated retrieval and generation work. | A semantic answer cache can return a suitable cached answer; on a miss, corrective retrieval searches the knowledge base before answering. |
| A conversation may need customer context from earlier messages. | Short-term conversation history and durable customer facts are stored separately from live CRM data. |
| Support capabilities need to be accessible to applications and agent hosts. | FastAPI exposes REST endpoints, while MCP servers expose CRM, memory, retrieval, cache, and web-search tools. |

## What it does

- Answers product and store-policy questions using knowledge-base retrieval.
- Looks up customers, products, orders, payments, and shipments.
- Creates support tickets and return requests.
- Uses a semantic answer cache for repeated store-guidance questions.
- Stores recent conversation turns and durable customer facts.
- Provides REST and MCP tool interfaces for the support services.

## Architecture

```mermaid
flowchart TD
    Customer["Customer"] --> API["FastAPI"]
    API --> Agent["LangGraph support agent"]
    Agent --> Router{"Route request"}

    Router -->|Customer, product, order, ticket, return| CRM["CRM tools"]
    Router -->|Store policy or product guidance| RAG["Knowledge search"]
    Router -->|Current public information| Web["Web search"]
    Router -->|General conversation| Direct["Direct LLM response"]

    RAG --> Cache{"Semantic answer cache"}
    Cache -->|Hit| Answer["Support answer"]
    Cache -->|Miss| CRAG["Corrective retrieval and answer"]
    CRAG --> KB[("Qdrant knowledge base")]
    CRAG --> Cache
    CRM --> DB[("Supabase PostgreSQL")]
    Agent <--> Memory["Conversation and customer memory"]
    Memory --> DB
    Web --> Answer
    Direct --> Answer
    CRM --> Answer
    Cache --> Answer
    Answer --> API
    API --> Customer
```

**Data sources:** CRM tools are the source of truth for live customer and
order information. Qdrant contains indexed store content and cached stable
answers. Supabase PostgreSQL stores CRM data and customer memory.

## Project structure

```text
.
├── config/                     # Model, retrieval, embedding, and app settings
├── data/
│   ├── faq/                    # Frequently asked questions
│   ├── guides/                 # Store and product guides
│   └── policies/               # Store policies
├── scripts/
│   ├── ingest_to_qdrant.py     # Index knowledge sources
│   └── build_cag_cache.py     # Populate the FAQ answer cache
├── src/
│   ├── agents/                 # Routing, orchestration, state, and tool adapters
│   │   └── tools/              # CRM, knowledge search, and web search
│   ├── api/                    # FastAPI app, schemas, dependencies, and routers
│   ├── infrastructure/        # Database, Qdrant, LLM, and observability clients
│   ├── mcp/                    # CRM, memory, RAG, CAG, and web MCP servers
│   ├── memory/                 # Conversation, semantic, episodic, and procedural memory
│   ├── prompts/                # Agent and memory prompts
│   ├── services/
│   │   ├── chat_service/       # CAG, CRAG, and retrieval services
│   │   ├── crm_service/        # CRM access and data generation
│   │   └── ingest_service/     # Source loading, chunking, and embeddings
│   └── utils/                  # Configuration, logging, and retrieval helpers
├── test/                       # Focused unit and integration tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Core technology

| Purpose | Primary technology |
|---|---|
| API | FastAPI |
| Agent workflow | LangGraph |
| CRM and memory database | Supabase PostgreSQL |
| Knowledge retrieval and answer cache | Qdrant |
| Models and embeddings | Configured chat models and Sentence Transformers |

The project also uses SQLAlchemy for database access, Pydantic for API
validation, and pytest for tests.

## Requirements

- Python 3.10 or newer
- Supabase PostgreSQL for CRM and persistent memory
- Qdrant Cloud or a configured local Qdrant instance
- Model-provider credentials specified by `config/model.yaml`
- Tavily credentials if public web search is enabled

## Setup

From the repository root, create a virtual environment and install the
dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root. Set values for the providers and
services enabled in your configuration. Common variables include:

```dotenv
OPENROUTER_API_KEY=your-openrouter-key
GROQ_API_KEY=your-groq-key

SUPABASE_DB_URL=postgresql+psycopg://user:password@host:5432/postgres

QDRANT_URL=https://your-qdrant-host
QDRANT_API_KEY=your-qdrant-key

TAVILY_API_KEY=your-tavily-key
```

Keep real credentials and customer data out of source control. For local
Qdrant, configure its local storage in `config/rag.yaml` instead of setting
the hosted Qdrant credentials.

## Run

Start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.api.run
```

The default address is `http://127.0.0.1:8000`. Set `API_HOST`, `API_PORT`,
`API_RELOAD`, or `API_LOG_LEVEL` to change the server options. Interactive API
documentation is available at `/docs`; liveness and readiness endpoints are
available at `/health` and `/ready`.

Index the configured knowledge sources and build the FAQ answer cache when
needed:

```powershell
.\.venv\Scripts\python.exe scripts\ingest_to_qdrant.py
.\.venv\Scripts\python.exe scripts\build_cag_cache.py
```

Knowledge sources are read from the paths configured in `config/rag.yaml`.
Supported input types include Markdown, text, and PDF.

## Main API routes

| Route | Purpose |
|---|---|
| `POST /chat` | Send a customer message to the support agent |
| `POST /chat/stream` | Receive the final chat result over server-sent events |
| `/chat_sessions` | Create, list, update, and delete conversations |
| `/customers` | Customer lookup and profile operations |
| `/tools/crm/*` | Product, order, support-ticket, and return actions |
| `/tools/rag/*`, `/tools/cag/*` | Search the knowledge base and manage its answer cache |
| `/tools/memory/*` | Recall, list, store, and distill customer memory |
| `/tools/web_search` | Search public web sources |

See `/docs` for request schemas and the complete route list.

## Test

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run an individual test module:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test\memory_types_test.py
```

## Security notes

- Authenticate users in the application that calls this API; do not trust a
  client-supplied `user_id` as proof of identity.
- Enforce authorization and Supabase row-level security for customer and
  conversation data.
- Restrict cache clearing and other maintenance operations to authorized
  operators.
- Keep API keys, database URLs, and real customer data out of logs and Git.
