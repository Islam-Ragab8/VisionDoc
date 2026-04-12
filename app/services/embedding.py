"""
Gemini Embedding Service.

Generates multimodal vector embeddings using Google's Gemini Embedding 2 API.
Supports both image and text embedding in a shared semantic space.
Runs entirely in the cloud — zero local RAM usage for embeddings.
"""

import io

from google import genai
from google.genai import types
from PIL import Image

from app.core.config import settings


class GeminiEmbeddingService:
    """Handles multimodal embeddings via Gemini Embedding 2 API."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_embedding_model
        self.vector_size = settings.embedding_dimensions
        print(
            f"[EmbeddingService] Gemini Embedding 2 ready "
            f"(model={self.model}, dim={self.vector_size})"
        )

    # ── Image Embedding ──────────────────────────────────────────────────

    def embed_image(self, image: Image.Image) -> list[float]:
        """
        Embed a single PIL Image using Gemini's multimodal embedding.

        The model reads every pixel (tables, stamps, logos, text)
        and encodes it into the shared text-image vector space.
        """
        # Convert PIL Image to PNG bytes
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

        result = self.client.models.embed_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                ),
            ],
            config=types.EmbedContentConfig(
                output_dimensionality=self.vector_size,
            ),
        )
        return result.embeddings[0].values

    # ── Text Embedding ───────────────────────────────────────────────────

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """
        Embed a single text string.

        Args:
            text: The text to embed.
            task_type: One of RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY,
                       SEMANTIC_SIMILARITY, CLASSIFICATION, CLUSTERING.
        """
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.vector_size,
            ),
        )
        return result.embeddings[0].values

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple text strings (batch)."""
        result = self.client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.vector_size,
            ),
        )
        return [e.values for e in result.embeddings]

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search query (optimized for retrieval)."""
        return self.embed_text(query, task_type="RETRIEVAL_QUERY")
