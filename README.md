# RAG Document Chat

A web application that lets users upload PDF documents and chat with them using RAG (Retrieval Augmented Generation). Built with FastAPI, Streamlit, ChromaDB, and OpenAI.

## Architecture

- **Backend**: FastAPI + LangChain
- **Frontend**: Streamlit
- **Vector DB**: ChromaDB (persistent, file-based)
- **Embeddings**: `text-embedding-3-small` (1536-dimensional) via OpenAI
- **Re-ranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` via HuggingFace CrossEncoder
- **LLM**: OpenAI GPT (configurable via `gpt-4o-mini`, `gpt-4o`, etc.)
- **Evaluation**: RAGAS (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)

## Data Flow

```
PDF Upload → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAI Embeddings → ChromaDB
User Question → ChromaDB Similarity Search (top-k × 2) → Cross-Encoder Re-ranking (top-k) → LLM → Streamed Answer + Sources
Test Run → (retrieve → answer) × 5 questions → RAGAS Evaluation → 4 metrics per question
```

## Chunking Strategy

### Approach: RecursiveCharacterTextSplitter

The chunking uses LangChain's `RecursiveCharacterTextSplitter`, which splits text hierarchically by trying separators in order:

```
["\n\n", "\n", ".", " ", ""]
```

- **chunk_size = 1000 characters**: Provides enough context (~150-250 words) for meaningful semantic retrieval while staying precise. Character-based, not word-based, which is language-agnostic and handles whitespace consistently.

- **chunk_overlap = 200 characters** (20%): Ensures continuity across chunk boundaries. When a concept or sentence spans two chunks, the overlap catches it.

- **Hierarchical separators**: The splitter first tries paragraph breaks (`\n\n`), then line breaks (`\n`), then sentences (`.`), then words (` `), and finally characters (``) as a fallback. This prioritizes natural language boundaries, keeping paragraphs and sentences intact within chunks.

### Impact on Retrieval Quality

| Factor | Effect |
|--------|--------|
| **Character-based** | More consistent than word-count across languages and document formats |
| **Hierarchical splitting** | Preserves paragraph and sentence integrity — chunks don't break mid-sentence unless necessary |
| **20% overlap** | Reduces information loss at boundaries; critical for questions spanning chunk edges |
| **Re-ranking** | Cross-encoder re-ranks initial top-10 results down to top-5, filtering out noise from the initial embedding search |

The strategy favors **recall in initial retrieval** (top-10 via embeddings) then **precision via re-ranking** (top-5 via cross-encoder), giving the LLM concise, relevant context.

## Setup

### Prerequisites

- Docker & Docker Compose
- OpenAI API key

### Running

```bash
# Set your API key
export OPENAI_API_KEY=sk-...

# Start both services
docker compose up --build
```

Visit http://localhost:8501

### Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key (required) |
| `OPENAI_BASE_URL` | — | Custom OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `EMBED_MODEL` | `text-embedding-3-small` | OpenAI embedding model |

## Usage

1. **Upload PDFs**: Use the sidebar file uploader to select one or more PDF files, then click "Process Uploaded Files"
2. **Chat**: Type questions in the chat input. Answers include source citations (filename + page number)
3. **Tests**: Click "Run Retrieval Tests" in the sidebar to evaluate retrieval quality with 5 predefined questions. Four RAGAS metrics are computed automatically: Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall

## Deployment

### Option A: Docker Compose (single server)

Build and run on any VPS (Hetzner, DigitalOcean, AWS EC2):

```bash
git clone <repo-url> && cd Document_RAG
export OPENAI_API_KEY=sk-...
docker compose up --build -d
```

The app is available at `http://<server-ip>:8501`. Use a reverse proxy (Caddy, Nginx) to add TLS.

### Option B: PaaS (Render / Railway / Fly.io)

Each service is a separate Docker image. Set build settings per platform:

**Backend service:**
| Field | Value |
|-------|-------|
| Build context | `/` |
| Dockerfile | `backend/Dockerfile` |
| Port | `8000` |
| Env vars | `OPENAI_API_KEY`, `LLM_MODEL` (optional), `EMBED_MODEL` (optional) |

**Frontend service:**
| Field | Value |
|-------|-------|
| Build context | `/` |
| Dockerfile | `frontend/Dockerfile` |
| Port | `8501` |
| Env vars | `API_BASE=http://backend:8000` (adjust to internal URL) |

### Option C: Fly.io with `fly launch`

```bash
# Backend
cd backend && fly launch --no-deploy
fly secrets set OPENAI_API_KEY=sk-...
fly deploy

# Frontend
cd frontend && fly launch --no-deploy
fly secrets set API_BASE=https://<backend-app>.fly.dev
fly deploy
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check with document count |
| POST | `/upload` | Upload PDF files (SSE streaming with progress) |
| GET | `/documents` | List indexed documents |
| POST | `/chat` | Chat with streaming response |
| GET | `/test-questions` | Get test questions with generated expected answers |
| POST | `/run-tests` | Run RAGAS evaluation (SSE streaming with progress) |
