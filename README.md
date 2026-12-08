
# Secure Knowledge Assistant

A team-aware knowledge assistant that retrieves information from internal documents, enforces role-based access control, and generates grounded answers with source citations.

The solution supports both a REST API and an MCP (Model Context Protocol) interface. It uses a LangGraph workflow to retrieve relevant information, assess evidence, retry retrieval when necessary, and abstain when the available documents do not support an answer.

## Key Features

- **Document ingestion:** Loads Markdown documents, extracts metadata, and splits documents into section-aware chunks.
- **Semantic retrieval:** Uses Ollama embeddings and ChromaDB for vector-based document retrieval.
- **Team-based access control:** Restricts document visibility based on the authenticated user's team.
- **Version-aware retrieval:** Considers document versions when retrieving information.
- **Reranking:** Uses a Cross-Encoder model to improve the relevance of retrieved results.
- **Grounded responses:** Generates answers using retrieved document content and provides source citations.
- **Evidence validation:** Uses LangGraph to assess retrieved evidence, retry retrieval once when needed, and abstain when evidence is insufficient.
- **REST API:** Exposes a protected `POST /ask` endpoint through FastAPI.
- **MCP integration:** Exposes knowledge retrieval functionality through MCP tools.
- **Audit logging:** Records tool activity, team information, query details, and outcomes without logging raw API keys.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B{Interface}
    B --> C[FastAPI POST /ask]
    B --> D[MCP Server]

    C --> E[API Key Authentication]
    D --> F[MCP API Key Middleware]

    E --> G[LangGraph Workflow]
    F --> H[MCP Tools]

    H --> I[Access Control]
    I --> J[Knowledge Retrieval]
    G --> J

    J --> K[ChromaDB]
    K --> L[Cross-Encoder Reranking]
    L --> M[Evidence Assessment]

    M -->|Sufficient Evidence| N[Answer Generation]
    M -->|Insufficient Evidence| O[Rewrite Query and Retry Once]

    O --> J
    O --> P[Abstain if Evidence Remains Insufficient]

    N --> Q[Answer with Citations]
    P --> R[Do Not Guess]

    H --> S[Audit Logging]
    G --> S
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| API Framework | FastAPI |
| Agent Workflow | LangGraph |
| LLM | Ollama |
| Embedding Model | nomic-embed-text |
| Chat Model | qwen3:4b |
| Vector Database | ChromaDB |
| Reranking | Sentence Transformers Cross-Encoder |
| MCP | FastMCP |
| Interface | Gradio (separate FundAssist demo) |
| Containerization | Docker and Docker Compose |

## Project Structure

```text
fundassist_ai_milestone1/
│
├── data/
│   └── raw/
│       └── ttn-docs/             # Assignment knowledge documents
│
├── logs/                         # Application and audit logs
│
├── prompts/                      # LLM prompt templates
│
├── scripts/
│   ├── docker_ingest.py
│   ├── evaluate_assistant.py
│   ├── evaluate_retrieval.py
│   ├── evaluation_dataset.py
│   ├── inspect_ingestion.py
│   ├── run_ingestion.py
│   └── ...
│
├── src/
│   ├── agent/                    # LangGraph workflow
│   ├── api/                      # FastAPI application and authentication
│   ├── embeddings/               # Ollama embedding integration
│   ├── llm/                      # LLM client and prompt loading
│   ├── mcp/                      # MCP server and tools
│   ├── rag/                      # Loading, chunking, retrieval and generation
│   ├── security/                 # Access control and audit logging
│   └── vectorstore/              # ChromaDB integration
│
├── tests/                        # Test modules
│
├── .dockerignore
├── .env.example
├── .gitignore
├── app.py                        # Separate FundAssist Gradio demo
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Prerequisites

Install the following before running the application locally:

- Python 3.12
- Ollama
- Git
- Docker Desktop (for containerized execution)

Pull the required Ollama models:

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

The Cross-Encoder model is loaded through Sentence Transformers.

## Configuration

Create a `.env` file in the project root using `.env.example` as a reference.

Configure the following environment variables:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
CROSS_ENCODER=cross-encoder/ms-marco-MiniLM-L-6-v2

HR_API_KEY=your_hr_api_key
FINANCE_API_KEY=your_finance_api_key
ENGINEERING_API_KEY=your_engineering_api_key
```

Use unique, securely generated API keys for each team. Never commit the actual `.env` file or real API keys to the repository.

## Local Setup

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd fundassist_ai_milestone1
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Ensure Ollama is running and the required models are available.

## Document Ingestion

The assignment documents are stored in:

```text
data/raw/ttn-docs/
```

Run the ingestion script:

```bash
python scripts/docker_ingest.py
```

The ingestion pipeline:

1. Loads documents and extracts metadata.
2. Splits documents into section-aware chunks.
3. Generates embeddings using Ollama.
4. Stores document chunks and metadata in ChromaDB.

## Running the REST API

Start the FastAPI application:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Ask Endpoint

**Endpoint:**

```http
POST /ask
```

The endpoint requires a valid API key in the request headers.

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_TEAM_API_KEY" \
  -d "{\"question\":\"What is the leave policy?\"}"
```

The authenticated API key determines the user's team. The team is not accepted from the question or request body.

## Running the MCP Server

Start the MCP server:

```bash
uvicorn src.mcp.server:app --host 127.0.0.1 --port 8001
```

The MCP server exposes the following tools:

| Tool | Description |
|---|---|
| `search_knowledge` | Searches accessible knowledge documents |
| `get_document_section` | Retrieves a specific document section |
| `list_sources` | Lists documents accessible to the authenticated team |

MCP authentication uses the API key supplied through the request headers. The authenticated team determines which documents and sections can be accessed.

## Security and Access Control

The application implements team-based document access.

| Team | Document Access |
|---|---|
| HR | HR documents and documents marked for all teams |
| Finance | Finance documents and documents marked for all teams |
| Engineering | Documents marked for all teams |

Security measures include:

- API key authentication for REST API requests.
- API key authentication middleware for MCP requests.
- Server-side team identification and access enforcement.
- Restricted documents are not exposed to unauthorized teams.
- Generic not-found behavior for inaccessible and nonexistent document sections.
- Audit logging of tool calls and outcomes.
- API keys are not written to audit logs.

## Evaluation and Testing

Run the available unit tests:

```bash
python -m unittest discover -s tests -v
```

The repository also contains evaluation scripts:

- `scripts/evaluate_retrieval.py`
- `scripts/evaluate_assistant.py`
- `scripts/evaluation_dataset.py`

These support retrieval and answer-quality evaluation.

## Docker Setup

Build and start the services using Docker Compose:

```bash
docker compose up --build -d
```

Check running services:

```bash
docker compose ps
```

The configured services include:

| Service | Port |
|---|---|
| REST API | 8000 |
| MCP Server | 8001 |
| Ollama | 11434 |

The Docker Compose setup provisions the required Ollama models and prepares the knowledge collections before starting the API and MCP services.

Stop the services:

```bash
docker compose down
```

## Notes

- The Secure Knowledge Assistant uses the documents under `data/raw/ttn-docs/` as its assignment knowledge base.
- The `app.py` file is a separate FundAssist Gradio demonstration and is not the REST API entry point for this assignment.
- The REST API and MCP server use the same document access-control rules.
- The assistant is designed to avoid unsupported answers and provide citations grounded in retrieved documents.
