"""
LangGraph Agent Workflow.

Two-node graph: Retrieve → Generate
- Retrieve: embeds user query with Gemini Embedding 2, searches Qdrant for matching documents
- Generate: sends retrieved images + question to Gemini 2.0 Flash for answer generation
"""

from typing import Any, TypedDict

from PIL import Image
from langgraph.graph import StateGraph, START, END

from app.services.vector_store import VectorStoreService
from app.services.vlm import VLMService


# ─── Agent State ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """State that flows through the agent graph."""
    question: str
    retrieved_docs: list[dict]        # [{filename, filepath, score}]
    retrieved_images: list[Any]       # List of PIL Images (top 3)
    answer: str
    source_document: str


# ─── Node Functions ──────────────────────────────────────────────────────────

def make_retrieve_node(vector_store: VectorStoreService):
    """Create the retrieval node function."""

    def retrieve(state: AgentState) -> dict:
        """Embed the question and search Qdrant for matching invoices."""
        question = state["question"]
        print(f"[Agent:Retrieve] Searching for: {question}")

        results = vector_store.search(question)

        if not results:
            return {
                "retrieved_docs": [],
                "retrieved_image": None,
                "source_document": "none",
            }

        # Load the top 3 matching images
        images = []
        source_names = []
        for r in results[:3]:
            images.append(Image.open(r["filepath"]).convert("RGB"))
            source_names.append(r["filename"])

        return {
            "retrieved_docs": results,
            "retrieved_images": images,
            "source_document": ", ".join(source_names),
        }

    return retrieve


def make_generate_node(vlm_service: VLMService):
    """Create the generation node function."""

    async def generate(state: AgentState) -> dict:
        """Send the retrieved images + question to Gemini 2.0 Flash for analysis."""
        question = state["question"]
        images = state.get("retrieved_images", [])

        if not images:
            return {"answer": "No matching document found for your query."}

        print(f"[Agent:Generate] Analyzing document with Gemini 2.0 Flash...")

        # Build a clear prompt for the VLM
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
        print(f"[Agent:Generate] Answer generated ({len(answer)} chars).")

        return {"answer": answer}

    return generate


# ─── Graph Builder ───────────────────────────────────────────────────────────

def build_agent_graph(
    vector_store: VectorStoreService,
    vlm_service: VLMService,
) -> StateGraph:
    """
    Build and compile the LangGraph agent.

    Graph: START → retrieve → generate → END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieve", make_retrieve_node(vector_store))
    graph.add_node("generate", make_generate_node(vlm_service))

    # Define edges
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()
