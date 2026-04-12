"""
Multi-Rag: Multimodal Invoice & Document Retrieval System

FastAPI application entry point.
Initializes all services on startup and exposes API endpoints.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings

# Global service instances (initialized on startup)
embedding_service = None
vector_store = None
vlm_service = None
agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ML models and services on startup."""
    global embedding_service, vector_store, vlm_service, agent_graph

    print("=" * 60)
    print("  Multi-Rag System Starting...")
    print("=" * 60)

    # 1. Initialize Gemini Embedding Service (Cloud API — zero local RAM)
    from app.services.embedding import GeminiEmbeddingService
    embedding_service = GeminiEmbeddingService()

    # 2. Initialize Qdrant Vector Store
    from app.services.vector_store import VectorStoreService
    vector_store = VectorStoreService(embedding_service=embedding_service)

    # 3. Initialize Gemini 2.0 Flash VLM Service (Cloud API)
    from app.services.vlm import VLMService
    vlm_service = VLMService()

    # 4. Build LangGraph Agent
    from app.services.agent import build_agent_graph
    agent_graph = build_agent_graph(vector_store=vector_store, vlm_service=vlm_service)

    print("=" * 60)
    print("  All services initialized. System ready!")
    print("=" * 60)

    yield  # App runs here

    # Cleanup
    print("Multi-Rag System shutting down...")


# ─── Create FastAPI App ──────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Rag",
    description=(
        "Multimodal Invoice & Document Retrieval System. "
        "Uses Gemini Embedding 2 for visual embeddings, Qdrant for vector search, "
        "LangGraph for agent workflow, and Gemini 2.0 Flash for document analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS (allow all origins for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
from app.routers.api import router as api_router
app.include_router(api_router)


# ─── Root Endpoint ───────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": "Multi-Rag",
        "description": "Multimodal Invoice & Document Retrieval System",
        "docs": "/docs",
        "endpoints": {
            "health": "/api/health",
            "index": "/api/index",
            "query": "/api/query",
            "stream": "/api/query/stream",
        },
    }
