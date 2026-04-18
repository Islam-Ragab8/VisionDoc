"""
Qdrant Vector Store Service.

Manages the vector database for storing and searching
document embeddings. Uses Gemini Embedding 2 for direct
image-to-vector encoding — no information loss.
"""

import os
import uuid

from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from app.core.config import settings


class VectorStoreService:
    """Handles Qdrant operations for document indexing and retrieval."""

    def __init__(self, embedding_service):
        self.embedding_service = embedding_service
        self.collection_name = settings.qdrant_collection

        # Initialize Qdrant client (in-memory or server)
        if settings.qdrant_use_memory:
            print("[VectorStore] Using in-memory Qdrant (no server needed).")
            self.client = QdrantClient(":memory:")
        else:
            print(f"[VectorStore] Connecting to Qdrant at {settings.qdrant_url}")
            self.client = QdrantClient(url=settings.qdrant_url)

        self._ensure_collection()

    def _ensure_collection(self):
        """Create the collection if it doesn't exist."""
        collections = [c.name for c in self.client.get_collections().collections]

        if self.collection_name not in collections:
            emb_dim = self.embedding_service.vector_size

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=emb_dim,
                    distance=Distance.COSINE
                )
            )
            print(
                f"[VectorStore] Created collection '{self.collection_name}' "
                f"(dim={emb_dim}, Cosine)."
            )
        else:
            print(f"[VectorStore] Collection '{self.collection_name}' already exists.")

    def index_documents(self, image_dir: str) -> int:
        """
        Index all images and PDFs in the given directory using Gemini Embedding 2.

        Each page/image is embedded directly (no text description step needed).

        Args:
            image_dir: Path to a folder containing invoice/document images or PDFs.

        Returns:
            Number of documents indexed.
        """
        supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".pdf"}
        files_to_process = [
            f for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in supported_exts
        ]

        if not files_to_process:
            print(f"[VectorStore] No supported documents found in {image_dir}")
            return 0

        print(f"[VectorStore] Found {len(files_to_process)} files. Indexing with Gemini...")

        total_indexed = 0
        from app.utils.pdf_utils import save_pdf_pages

        for fname in files_to_process:
            fpath = os.path.join(image_dir, fname)
            ext = os.path.splitext(fname)[1].lower()
            
            # If PDF, convert to images first
            if ext == ".pdf":
                print(f"[VectorStore] Extracting pages from PDF: {fname}")
                try:
                    image_paths = save_pdf_pages(fpath, output_dir=image_dir)
                    # We will index these extracted images in the next iterations
                    # or we can index them immediately:
                    for img_path in image_paths:
                        try:
                            img = Image.open(img_path).convert("RGB")
                            embedding = self.embedding_service.embed_image(img)
                            img_fname = os.path.basename(img_path)
                            
                            point = PointStruct(
                                id=str(uuid.uuid4()),
                                vector=embedding,
                                payload={
                                    "filename": img_fname,
                                    "filepath": os.path.abspath(img_path),
                                }
                            )
                            self.client.upsert(
                                collection_name=self.collection_name,
                                points=[point],
                            )
                            total_indexed += 1
                            print(f"[VectorStore] Indexed PDF page: {img_fname}")
                        except Exception as e:
                            print(f"[VectorStore] Skipping PDF page {img_path}: {e}")
                except Exception as e:
                    print(f"[VectorStore] Failed to process PDF {fname}: {e}")
                continue

            # Standard Image
            try:
                img = Image.open(fpath).convert("RGB")

                # Direct image embedding via Gemini — no information loss
                embedding = self.embedding_service.embed_image(img)

                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={
                        "filename": fname,
                        "filepath": os.path.abspath(fpath),
                    },
                )

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[point],
                )
                total_indexed += 1
                print(f"[VectorStore] Indexed: {fname}")

            except Exception as e:
                print(f"[VectorStore] Skipping {fname}: {e}")

        print(f"[VectorStore] Total indexed: {total_indexed} documents.")
        return total_indexed

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Search the indexed documents using a text query."""
        if not self.client.collection_exists(self.collection_name):
            return []

        #  Text query embedding via Gemini (same semantic space as images)
        query_embedding = self.embedding_service.embed_query(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
        )

        return [
            {
                "filename": r.payload["filename"],
                "filepath": r.payload["filepath"],
                "score": r.score,
            }
            for r in results.points
        ]
