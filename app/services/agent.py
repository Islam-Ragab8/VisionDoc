"""
LangGraph Agent Workflow — CRAG (Corrective RAG).

Enhanced pipeline with document grading and query rewriting.

Graph:
  START → retrieve → grade_docs
    → [relevant]     → generate → END
    → [not_relevant] → rewrite_query
                        → [retry]   → retrieve (loop back)
                        → [give_up] → generate → END
"""

from typing import Any, TypedDict

from PIL import Image
from langgraph.graph import StateGraph, START, END

from app.services.vector_store import VectorStoreService
from app.services.vlm import VLMService


# ─── Agent State ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """State that flows through the CRAG graph."""
    question: str
    rewritten_question: str           # Question after rewriting (if needed)
    retrieved_docs: list[dict]        # [{filename, filepath, score}]
    retrieved_images: list[Any]       # List of PIL Images
    docs_relevant: bool               # Whether retrieved docs are relevant
    answer: str
    source_document: str
    retry_count: int                  # Number of query rewrites performed


# ─── Constants ───────────────────────────────────────────────────────────────

SCORE_HIGH = 0.60   # Above this → definitely relevant (skip LLM grading)
SCORE_LOW = 0.40    # Below this → definitely not relevant (skip LLM grading)
MAX_REWRITES = 1    # Maximum query rewrite attempts before giving up


# ─── Node: Retrieve ─────────────────────────────────────────────────────────

def make_retrieve_node(vector_store: VectorStoreService):
    """Create the retrieval node. Uses rewritten question if available."""

    def retrieve(state: AgentState) -> dict:
        # Use rewritten question if available, otherwise original
        question = state.get("rewritten_question") or state["question"]
        print(f"[CRAG:Retrieve] Searching for: '{question}'")

        results = vector_store.search(question)

        if not results:
            print("[CRAG:Retrieve] ⚠️ No results found.")
            return {
                "retrieved_docs": [],
                "retrieved_images": [],
                "source_document": "none",
            }

        # Load the top 3 matching images safely
        images = []
        source_names = []
        for r in results[:3]:
            try:
                images.append(Image.open(r["filepath"]).convert("RGB"))
                source_names.append(r["filename"])
            except Exception as e:
                print(f"[CRAG:Retrieve] ⚠️ Could not load {r['filepath']}: {e}")

        top_score = results[0]["score"] if results else 0
        print(f"[CRAG:Retrieve] Found {len(results)} docs. "
              f"Top score: {top_score:.3f}. Loaded {len(images)} images.")

        return {
            "retrieved_docs": results,
            "retrieved_images": images,
            "source_document": ", ".join(source_names),
        }

    return retrieve


# ─── Node: Grade Documents (CRAG Core) ──────────────────────────────────────

def make_grade_node(vlm_service: VLMService):
    """
    Create the document grading node — the core of CRAG.

    Uses a two-tier grading strategy to minimize API calls:
    1. Score-based: if cosine score is clearly high or low, decide immediately.
    2. LLM-based: only in the "gray zone" between SCORE_LOW and SCORE_HIGH.
    """

    async def grade_documents(state: AgentState) -> dict:
        docs = state.get("retrieved_docs", [])
        images = state.get("retrieved_images", [])
        question = state.get("rewritten_question") or state["question"]

        if not docs or not images:
            print("[CRAG:Grade] ⛔ No documents to grade.")
            return {"docs_relevant": False}

        top_score = docs[0]["score"]

        # Tier 1: High score → skip LLM (fast + free)
        if top_score >= SCORE_HIGH:
            print(f"[CRAG:Grade] ✅ High score ({top_score:.3f} ≥ {SCORE_HIGH}) "
                  f"→ Relevant (skipped LLM)")
            return {"docs_relevant": True}

        # Tier 2: Very low score → skip LLM (fast + free)
        if top_score < SCORE_LOW:
            print(f"[CRAG:Grade] ❌ Low score ({top_score:.3f} < {SCORE_LOW}) "
                  f"→ Not relevant (skipped LLM)")
            return {"docs_relevant": False}

        # Tier 3: Gray zone → ask LLM to decide
        print(f"[CRAG:Grade] 🔍 Gray zone ({top_score:.3f}). Asking LLM...")
        try:
            prompt = (
                f"Look at this document image. Does it contain information "
                f"relevant to answering the following question?\n\n"
                f"Question: {question}\n\n"
                f"Reply with ONLY 'yes' or 'no'."
            )
            verdict = await vlm_service.generate(prompt, images[0])
            is_relevant = "yes" in verdict.strip().lower()
            print(f"[CRAG:Grade] LLM verdict: "
                  f"{'✅ Relevant' if is_relevant else '❌ Not relevant'}")
            return {"docs_relevant": is_relevant}
        except Exception as e:
            # On failure, default to relevant (safer — avoids blocking the pipeline)
            print(f"[CRAG:Grade] ⚠️ LLM grading failed ({e}). "
                  f"Defaulting to relevant.")
            return {"docs_relevant": True}

    return grade_documents


# ─── Node: Rewrite Query ────────────────────────────────────────────────────

def make_rewrite_node(vlm_service: VLMService):
    """
    Create the query rewrite node.

    When retrieved documents are not relevant, this node asks the LLM
    to rephrase the question for better retrieval results.
    """

    async def rewrite_query(state: AgentState) -> dict:
        question = state["question"]
        retry_count = state.get("retry_count", 0)

        print(f"[CRAG:Rewrite] Rewriting query (attempt {retry_count + 1})...")

        try:
            prompt = (
                f"The following search query did not find relevant documents "
                f"in a document database. Rewrite it to improve search results. "
                f"Focus on key entities, numbers, dates, or proper nouns.\n\n"
                f"Original query: {question}\n\n"
                f"Return ONLY the rewritten query, nothing else."
            )
            rewritten = await vlm_service.generate_text(prompt)
            rewritten = rewritten.strip().strip('"').strip("'")

            print(f"[CRAG:Rewrite] '{question}' → '{rewritten}'")

            return {
                "rewritten_question": rewritten,
                "retry_count": retry_count + 1,
            }
        except Exception as e:
            # On failure, use original question and increment retry to avoid infinite loop
            print(f"[CRAG:Rewrite] ⚠️ Rewrite failed ({e}). Using original query.")
            return {
                "rewritten_question": question,
                "retry_count": retry_count + 1,
            }

    return rewrite_query


# ─── Node: Generate ─────────────────────────────────────────────────────────

def make_generate_node(vlm_service: VLMService):
    """Create the generation node. Uses rewritten question if available."""

    async def generate(state: AgentState) -> dict:
        question = state.get("rewritten_question") or state["question"]
        images = state.get("retrieved_images", [])

        if not images:
            return {
                "answer": (
                    "لم يتم العثور على مستندات مطابقة لاستفسارك. "
                    "حاول إعادة صياغة السؤال أو تحميل مستندات إضافية."
                )
            }

        print(f"[CRAG:Generate] Generating answer with {len(images)} image(s)...")

        prompt = (
            f"You are an expert multilingual document analyst. "
            f"You can read and understand Arabic, English, and mixed documents perfectly.\n\n"
            f"IMPORTANT: This document may contain Arabic text. "
            f"You MUST read and extract information from Arabic text. "
            f"Do NOT say you cannot read Arabic — you can.\n\n"
            f"Look at this document image carefully and answer:\n"
            f"Question: {question}\n\n"
            f"Rules:\n"
            f"- Extract exact values, numbers, and text from the document\n"
            f"- If the document is in Arabic, answer in Arabic\n"
            f"- If the document is in English, answer in English\n"
            f"- Never say you cannot read the language\n"
            f"- Base your answer ONLY on what you see in the image"
        )

        answer = await vlm_service.generate_multi(prompt, images)
        print(f"[CRAG:Generate] ✅ Answer generated ({len(answer)} chars).")

        return {"answer": answer}

    return generate


# ─── Conditional Edge Functions ──────────────────────────────────────────────

def grade_decision(state: AgentState) -> str:
    """Route based on document relevance: relevant → generate, not → rewrite."""
    if state.get("docs_relevant", True):
        return "relevant"
    return "not_relevant"


def retry_decision(state: AgentState) -> str:
    """Route based on retry count: under limit → retry retrieval, over → give up."""
    if state.get("retry_count", 0) <= MAX_REWRITES:
        return "retry"
    return "give_up"


# ─── Graph Builder ───────────────────────────────────────────────────────────

def build_agent_graph(
    vector_store: VectorStoreService,
    vlm_service: VLMService,
) -> StateGraph:
    """
    Build and compile the CRAG (Corrective RAG) agent.

    Graph:
      START → retrieve → grade_docs
        → [relevant]     → generate → END
        → [not_relevant] → rewrite_query
                            → [retry]   → retrieve (loop back)
                            → [give_up] → generate → END
    """
    graph = StateGraph(AgentState)

    # ── Add Nodes ────────────────────────────────────────────────────────
    graph.add_node("retrieve", make_retrieve_node(vector_store))
    graph.add_node("grade_docs", make_grade_node(vlm_service))
    graph.add_node("rewrite_query", make_rewrite_node(vlm_service))
    graph.add_node("generate", make_generate_node(vlm_service))

    # ── Define Edges ─────────────────────────────────────────────────────
    # START → Retrieve documents
    graph.add_edge(START, "retrieve")

    # Retrieve → Grade the retrieved documents
    graph.add_edge("retrieve", "grade_docs")

    # Grade → Generate (if relevant) OR Rewrite (if not)
    graph.add_conditional_edges(
        "grade_docs",
        grade_decision,
        {"relevant": "generate", "not_relevant": "rewrite_query"},
    )

    # Rewrite → Retry retrieval OR Give up and generate anyway
    graph.add_conditional_edges(
        "rewrite_query",
        retry_decision,
        {"retry": "retrieve", "give_up": "generate"},
    )

    # Generate → END
    graph.add_edge("generate", END)

    print("[Agent] ✅ CRAG graph compiled successfully.")
    print("[Agent]    retrieve → grade_docs → [generate | rewrite → retrieve] → END")

    return graph.compile()
