"""
Application settings loaded from environment variables.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "invoices"
    qdrant_use_memory: bool = True  # Use in-memory mode (no server needed)

    # Gemini Embedding (Cloud API)
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-2-preview"
    embedding_dimensions: int = 768  # MRL: 768 / 1536 / 3072

    # Gemini VLM (Vision-Language Model)
    gemini_vlm_model: str = "gemini-2.0-flash"

    # Retrieval
    top_k: int = 3

    # Data
    data_dir: str = "data/invoices"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
