"""
Pydantic models for API request/response schemas.
"""

from pydantic import BaseModel , Field


class QueryRequest(BaseModel):
    """Request body for querying the system."""
    question: str = Field(
        ...,
        description="Question about an invoice or document",
        examples=["What is the total amount?", "كم إجمالي الضريبة في هذه الفاتورة؟"],
    )


class QueryResponse(BaseModel):
    """Response body for a query result."""
    answer: str = Field(..., description="Generated answer from Gemini 2.0 Flash")
    source_document: str = Field(..., description="Filename of the matched document")
    retrieved_count: int = Field(..., description="Number of documents retrieved")


class UploadResponse(BaseModel):
    """Response body for uploading and indexing a single document."""
    filename: str = Field(..., description="Saved filename")
    message: str


class IndexRequest(BaseModel):
    """Request body for indexing documents."""
    image_dir: str = Field(
        ...,
        description="Path to directory containing invoice/document images",
        examples=["data/invoices"],
    )


class IndexResponse(BaseModel):
    """Response body for indexing result."""
    indexed_count: int = Field(..., description="Number of documents indexed")
    message: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    collection: str = ""
    documents_count: int = 0
