"""
Gemini Vision-Language Model Service.

Supports: single generation, streaming, chat (multi-turn), and summarization.
All processing runs in the cloud — zero local GPU/RAM usage.

Includes retry logic with exponential backoff for quota (429) errors.
"""

import asyncio
import io
from collections.abc import AsyncIterator
from typing import Optional

from google import genai
from google.genai import types
from PIL import Image

from app.core.config import settings

# Retry configuration
MAX_RETRIES = 4
BASE_DELAY = 2  # seconds
MAX_DELAY = 30  # seconds


class VLMService:
    """Handles interaction with Gemini VLM via Google GenAI API."""

    FALLBACK_MODELS = [
        settings.gemini_vlm_model,   # Primary (from .env)
        "gemini-2.0-flash",          # Fallback 1
        "gemini-2.0-flash-lite",     # Fallback 2
        "gemini-1.5-flash",          # Fallback 3
    ]

    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_vlm_model

        # De-duplicate fallback list while preserving order
        seen = set()
        self.fallback_models = []
        for m in self.FALLBACK_MODELS:
            if m not in seen:
                seen.add(m)
                self.fallback_models.append(m)

        print(f"[VLMService] Primary model: '{self.model}'")
        print(f"[VLMService] Fallback chain: {self.fallback_models}")

    # ── Internal: call with retry + model fallback ───────────────────────

    async def _call_with_retry(self, contents, *, temperature: float = 0.3):
        """
        Try generating content with retry + model fallback.
        On 429/5xx errors, retries with exponential backoff.
        If all retries fail for a model, falls back to the next model.
        """
        last_error = None

        for model_name in self.fallback_models:
            for attempt in range(MAX_RETRIES):
                try:
                    response = await self.client.aio.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            temperature=temperature,
                        ),
                    )
                    # Success — update current model if we fell back
                    if model_name != self.model:
                        print(f"[VLMService] ✅ Succeeded with fallback model '{model_name}'")
                    return response

                except Exception as e:
                    last_error = e
                    error_str = str(e).lower()
                    is_retryable = any(
                        kw in error_str
                        for kw in ["429", "quota", "rate", "resource exhausted",
                                   "500", "503", "unavailable", "overloaded",
                                   "deadline", "timeout"]
                    )

                    if is_retryable:
                        delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                        print(
                            f"[VLMService] ⚠️ {model_name} attempt {attempt + 1}/{MAX_RETRIES} "
                            f"failed ({type(e).__name__}). Retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        # Non-retryable error — raise immediately
                        print(f"[VLMService] ❌ Non-retryable error: {e}")
                        raise

            # All retries exhausted for this model
            print(f"[VLMService] ⛔ All retries exhausted for '{model_name}'. Trying next model...")

        # All models failed
        raise RuntimeError(
            f"All Gemini models failed after retries. Last error: {last_error}"
        )

    # ── Text-Only Generation ─────────────────────────────────────────────

    async def generate_text(self, prompt: str) -> str:
        """Text-only generation (no image). Used by CRAG nodes for query rewriting, grading, etc."""
        response = await self._call_with_retry([prompt])
        return response.text or ""

    # ── Single Question ──────────────────────────────────────────────────

    async def generate(self, question: str, image: Image.Image) -> str:
        """Send a single image + question, return full answer."""
        return await self.generate_multi(question, [image])

    async def generate_multi(self, question: str, images: list[Image.Image]) -> str:
        """Send multiple images + question, return full answer."""
        contents = list(images) + [question]
        response = await self._call_with_retry(contents)
        return response.text

    # ── Streaming ────────────────────────────────────────────────────────

    async def generate_stream(self, question: str, image: Image.Image) -> AsyncIterator[str]:
        """Stream the response token by token (no retry — streams are hard to retry)."""
        response_stream = await self.client.aio.models.generate_content_stream(
            model=self.model,
            contents=[image, question],
            config=types.GenerateContentConfig(
                temperature=0.3,
            ),
        )
        async for chunk in response_stream:
            if chunk.text:
                yield chunk.text

    # ── Chat (Multi-turn) ────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[dict],
        image: Optional[Image.Image] = None,
    ) -> str:
        """
        Multi-turn chat with optional image context.

        Args:
            messages: List of {"role": "user"/"assistant"/"system", "content": "..."}
            image: Optional image to include with the prompt.

        Returns:
            Assistant's reply.
        """
        gemini_contents = []

        for msg in messages:
            role = "user" if msg["role"] in ["user", "system"] else "model"
            content = msg["content"]

            if role == "user" and msg == messages[-1] and image:
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                image_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
                gemini_contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=content), image_part])
                )
            else:
                gemini_contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=content)])
                )

        response = await self._call_with_retry(gemini_contents)
        return response.text

    # ── Summarize ────────────────────────────────────────────────────────

    async def summarize(self, images: list[Image.Image]) -> str:
        """
        Summarize a multi-page document.

        With Gemini Flash's 1M+ token window, we can send all images at once.
        """
        if len(images) == 1:
            prompt = (
                "You are an expert document analyst. "
                "Summarize this document concisely, highlighting the key information. "
                "If the document is in Arabic, respond in Arabic. "
                "If in English, respond in English."
            )
            return await self.generate(prompt, images[0])

        prompt = (
            f"You are an expert document analyst. You are provided with a {len(images)}-page document. "
            f"Summarize the key information across all pages clearly and concisely. "
            f"Make sure to extract and summarize data from tables or charts if present. "
            f"If the document is in Arabic, respond in Arabic. If in English, respond in English."
        )

        return await self.generate_multi(prompt, images)
