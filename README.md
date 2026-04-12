# VisionDoc

**Multimodal Document Retrieval & Analysis System**

Upload invoices, contracts, receipts, or any document (images & PDFs), then search, chat, summarize, or ask questions — all powered by visual AI. No OCR needed. Supports Arabic and English.

> **100% Cloud-based** — zero local GPU/RAM required. All AI processing runs via Google Gemini APIs.

---

## Architecture

![VisionDoc Architecture](docs/architecture.png)

<details>
<summary>Text version</summary>

```
Document (Image/PDF)
      │
      ▼
┌─────────────────┐       ┌──────────────┐       ┌──────────────┐
│ Gemini Embedding │────▶│    Qdrant    │────▶  │  Grade Docs  │
│   2 (Embed)      │      │  (Cosine)    │       │   (CRAG)     │
└─────────────────┘       └──────────────┘       └──────┬───────┘
                                                        │
                                              ┌─────────┴─────────┐
                                              │                   │
                                         ✅ Relevant        ❌ Not Relevant
                                              │                   │
                                              ▼                   ▼
                                  ┌──────────────┐         ┌──────────────┐
                                  │ Gemini Flash  │        │ Rewrite Query│
                                  │  (Generate)   │        │  + Retry     │
                                  └──────┬───────┘         └──────────────┘
                                         │
                                         ▼
                                       Answer
```
</details>

### Technology Stack

| Technology | Role |
|-----------|------|
| **Gemini Embedding 2** | Multimodal vector embeddings (image + text in shared space) |
| **Gemini Flash** | Vision-Language Model for document analysis & generation |
| **Qdrant** | Vector database with cosine similarity search (in-memory) |
| **LangGraph** | CRAG agent: Retrieve → Grade → Rewrite → Generate |
| **FastAPI** | Async REST API with SSE streaming |
| **Streamlit** | Modern web UI with 3 workspace tabs |
| **PyMuPDF** | PDF to image conversion |

---

## Prerequisites

- **Python 3.10+**
- **Google Gemini API Key** — get one free at [Google AI Studio](https://aistudio.google.com/apikey)
- No GPU needed — everything runs in the cloud ☁️

---

## Quick Start

```bash
# 1. Clone & enter directory
git clone https://github.com/your-username/Multi-Rag.git
cd Multi-Rag

# 2. Create virtual environment
python -m venv multi-rag
multi-rag\Scripts\activate        # Windows
# source multi-rag/bin/activate   # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 5. Start Backend (Terminal 1)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 6. Start UI (Terminal 2)
streamlit run ui/streamlit_app.py --server.port 8501
```

Then open **http://localhost:8501** in your browser.

---

## Configuration

Create a `.env` file (or copy `.env.example`):

```env
# Qdrant Settings
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=invoices
QDRANT_USE_MEMORY=true

# Gemini API
GEMINI_API_KEY="your-api-key-here"

# Models
GEMINI_EMBEDDING_MODEL=gemini-embedding-2-preview
EMBEDDING_DIMENSIONS=768
GEMINI_VLM_MODEL=gemini-2.5-flash-lite

# Retrieval
TOP_K=3

# Data
DATA_DIR=data/invoices
```

---

## Features & Pipelines

The Streamlit UI provides **3 main tabs**, each designed for a specific multimodal document workflow.

### 📂 Tab 1 — Documents (Upload & Index)

Upload images or PDFs to build your searchable document library.

**Pipeline:**
1. User selects one or more files (images or PDFs)
2. PDFs are split into per-page images via PyMuPDF
3. Each image is embedded using **Gemini Embedding 2** (multimodal — captures text, tables, logos, stamps)
4. Vectors + metadata (filename, filepath) are stored in **Qdrant**

```mermaid
flowchart LR
    A["📄 Upload Files"] --> B["🔧 PDF → Images"]
    B --> C["🧠 Gemini Embedding 2"]
    C --> D["🗃️ Qdrant Vector DB"]
```

---

### 🔍 Tab 2 — Search (CRAG)

Ask a question across your entire indexed document library. The **CRAG** (Corrective RAG) pipeline retrieves documents, validates their relevance, and corrects retrieval before generating an answer.

**Pipeline (LangGraph Agent — 4 Nodes):**
1. **Retrieve:** Query is embedded with Gemini Embedding 2, cosine search finds top-K in Qdrant
2. **Grade Documents:** Two-tier relevance check — score-based (fast/free) + LLM-based (gray zone only)
3. **Rewrite Query:** If documents are not relevant, the query is rewritten and retrieval is retried (max 1 retry)
4. **Generate:** Retrieved document images + query are sent to Gemini Flash VLM

```mermaid
flowchart TD
    A["❓ Question"] --> B["🔍 Retrieve"]
    B --> C{"📋 Grade Docs"}
    C -->|"✅ Relevant"| D["✨ Generate"]
    C -->|"❌ Not Relevant"| E["✏️ Rewrite Query"]
    E -->|"🔄 Retry"| B
    E -->|"🛑 Give Up"| D
    D --> F["💡 Answer"]
```

---

### 🖼️ Tab 3 — Analyze & Chat

Upload a document and interact with it directly. Three modes available:

| Mode | Description |
|------|-------------|
| **💬 Ask a Question** | Upload a doc + ask a single question → get an instant answer |
| **📝 Summarize** | Upload a doc → get a comprehensive summary (multi-page PDF supported) |
| **🗨️ Multi-turn Chat** | Upload a doc once, then have a full conversation about it |

**Ask/Summarize Pipeline:**
```mermaid
flowchart LR
    A["📄 Upload Doc"] --> B["✨ Gemini Flash VLM"]
    B --> C["💡 Answer / Summary"]
```

**Chat Pipeline:**
```mermaid
flowchart LR
    A["📄 Doc + Message"] --> B["📝 Build Chat History"]
    B --> C["✨ Gemini Flash VLM"]
    C --> D["💬 Reply"]
    D --> E["🔄 Update History"]
```

---

## Resilience & Error Handling

The system includes multiple layers of resilience:

### CRAG Pipeline
- **Document Grading:** Two-tier relevance scoring (cosine threshold + LLM verification) filters out bad retrieval
- **Query Rewriting:** Auto-rewrites failed queries and retries retrieval (max 1 retry)
- **Safe Defaults:** All CRAG nodes default to safe behavior on failure (e.g., grading defaults to "relevant")

### VLM Service
- **Retry Logic:** Up to 4 retries with exponential backoff (2s → 4s → 8s → 16s) on quota/rate-limit errors
- **Model Fallback Chain:** If the primary model fails, automatically falls back through:
  ```
  gemini-2.5-flash-lite → gemini-2.0-flash → gemini-2.0-flash-lite → gemini-1.5-flash
  ```
- **Clear Error Messages:** API returns 503 with descriptive error instead of hanging on timeout

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check + document count |
| `POST` | `/api/upload` | Upload & index a single document |
| `POST` | `/api/upload/batch` | Upload & index multiple documents |
| `POST` | `/api/index` | Index all files in a server directory |
| `POST` | `/api/ask` | Upload document + question → answer |
| `POST` | `/api/chat` | Multi-turn conversation with document context |
| `POST` | `/api/summarize` | Generate document summary |
| `POST` | `/api/query` | RAG search across indexed documents |
| `POST` | `/api/query/stream` | RAG search with SSE streaming |

### Supported File Types

| Type | Extensions |
|------|-----------|
| Images | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp` |
| Documents | `.pdf` |

---

## Project Structure

```
Multi-Rag/
├── app/                              # Backend Application
│   ├── __init__.py
│   ├── main.py                       # FastAPI entry point + service lifespan
│   ├── core/
│   │   └── config.py                 # Pydantic settings (.env loader)
│   ├── models/
│   │   └── schema.py                 # API request/response schemas
│   ├── routers/
│   │   └── api.py                    # All REST endpoints
│   ├── services/
│   │   ├── embedding.py              # Gemini Embedding 2 (multimodal)
│   │   ├── vlm.py                    # Gemini Flash VLM (retry + fallback)
│   │   ├── vector_store.py           # Qdrant vector database operations
│   │   └── agent.py                  # LangGraph agent (Retrieve → Generate)
│   └── utils/
│       └── pdf_utils.py              # PDF → image conversion (PyMuPDF)
├── ui/
│   └── streamlit_app.py              # Streamlit frontend (3 tabs)
├── data/
│   └── invoices/                     # Document storage
├── .env                              # API keys & configuration
├── .env.example                      # Environment template
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## License

MIT
