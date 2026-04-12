"""
API Router – all HTTP endpoints.
"""

import io
import json
import os
import uuid

from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image

from app.core.config import settings
from app.models.schema import (
    HealthResponse,
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

router = APIRouter(prefix="/api", tags=["Multi-Rag"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
PDF_EXTENSION = ".pdf"
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | {PDF_EXTENSION}


def _index_single_image(image: Image.Image, filename: str, filepath: str):
    """Embed and insert a single image into Qdrant."""
    from app.main import vector_store
    from qdrant_client.models import PointStruct

    embedding = vector_store.embedding_service.embed_image(image)
    point = PointStruct(
        id=str(uuid.uuid4()),
        vector=embedding,
        payload={"filename": filename, "filepath": os.path.abspath(filepath)},
    )
    vector_store.client.upsert(collection_name=vector_store.collection_name, points=[point])


def _process_upload(contents: bytes, original_name: str) -> list[str]:
    """Save and index an uploaded file (image or PDF). Returns saved paths."""
    ext = os.path.splitext(original_name)[1].lower()
    os.makedirs(settings.data_dir, exist_ok=True)
    saved_paths = []

    if ext == PDF_EXTENSION:
        temp_pdf = os.path.join(settings.data_dir, f"_temp_{uuid.uuid4().hex[:6]}.pdf")
        with open(temp_pdf, "wb") as f:
            f.write(contents)

        from app.utils.pdf_utils import pdf_to_images
        images = pdf_to_images(temp_pdf)
        base = os.path.splitext(original_name)[0]

        for i, img in enumerate(images):
            fname = f"{uuid.uuid4().hex[:8]}_{base}_p{i + 1}.png"
            fpath = os.path.join(settings.data_dir, fname)
            img.save(fpath, "PNG")
            _index_single_image(img, fname, fpath)
            saved_paths.append(fpath)

        os.remove(temp_pdf)
    else:
        fname = f"{uuid.uuid4().hex[:8]}_{original_name}"
        fpath = os.path.join(settings.data_dir, fname)
        with open(fpath, "wb") as f:
            f.write(contents)
        img = Image.open(fpath).convert("RGB")
        _index_single_image(img, fname, fpath)
        saved_paths.append(fpath)

    return saved_paths


def _pdf_from_bytes(pdf_bytes: bytes) -> list[Image.Image]:
    """Convert PDF bytes to list of PIL Images using a temporary file."""
    import fitz
    import tempfile
    
    # Write to a proper temp file to avoid MuPDF stream errors
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_pdf.write(pdf_bytes)
        temp_path = temp_pdf.name
        
    images = []
    try:
        doc = fitz.open(temp_path)
        matrix = fitz.Matrix(200 / 72, 200 / 72)
        for page in doc:
            pix = page.get_pixmap(matrix=matrix)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        doc.close()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return images


# ─── Health ──────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check():
    from app.main import vector_store
    try:
        info = vector_store.client.get_collection(vector_store.collection_name)
        return HealthResponse(status="ok", collection=vector_store.collection_name, documents_count=info.points_count)
    except Exception as e:
        return HealthResponse(status=f"error: {e}")


# ─── Upload ──────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a single image or PDF."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported: {ext}")
    contents = await file.read()
    paths = _process_upload(contents, file.filename)
    return UploadResponse(filename=file.filename, message=f"Indexed {len(paths)} page(s).")


@router.post("/upload/batch")
async def upload_batch(files: list[UploadFile] = File(...)):
    """Upload and index multiple documents."""
    results = []
    total = 0
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            results.append({"filename": file.filename, "status": "skipped"})
            continue
        try:
            contents = await file.read()
            paths = _process_upload(contents, file.filename)
            total += len(paths)
            results.append({"filename": file.filename, "status": "indexed", "pages": len(paths)})
        except Exception as e:
            results.append({"filename": file.filename, "status": "failed", "reason": str(e)})
    return {"total_pages_indexed": total, "details": results}


# ─── Ask (upload + question) ────────────────────────────────────────────────

@router.post("/ask")
async def ask_with_image(question: str = Form(...), file: UploadFile = File(...)):
    """Upload a document and ask a question in one request."""
    from app.main import vlm_service

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported: {ext}")

    contents = await file.read()
    img = _pdf_from_bytes(contents)[0] if ext == PDF_EXTENSION else Image.open(io.BytesIO(contents)).convert("RGB")

    try:
        _process_upload(contents, file.filename)
    except Exception:
        pass

    prompt = (
        f"You are an expert document analyst. Answer this question accurately.\n\n"
        f"Question: {question}\n\n"
        f"Answer based ONLY on the image. Match the document's language."
    )
    try:
        answer = await vlm_service.generate(prompt, img)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gemini API error: {e}")
    return {"answer": answer, "source_document": file.filename}


# ─── Chat (multi-turn) ──────────────────────────────────────────────────────

@router.post("/chat")
async def chat_with_document(
    message: str = Form(...),
    history: str = Form(default="[]"),
    file: Optional[UploadFile] = File(default=None),
):
    """
    Multi-turn chat about a document.
    Send 'history' as JSON string of previous messages.
    Send 'file' with the first message only.
    """
    from app.main import vlm_service

    # Parse history
    try:
        chat_history = json.loads(history)
    except json.JSONDecodeError:
        chat_history = []

    print(f"[API:Chat] Received message: '{message}'. History length: {len(chat_history)}")

    # Load image if provided
    image = None
    if file:
        print(f"[API:Chat] Received file: {file.filename}")
        ext = os.path.splitext(file.filename)[1].lower()
        contents = await file.read()
        if ext == PDF_EXTENSION:
            images = _pdf_from_bytes(contents)
            image = images[0] if images else None
        else:
            image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Index it
        try:
            _process_upload(contents, file.filename)
        except Exception:
            pass

    # Build messages
    system_msg = {
        "role": "system",
        "content": (
            "You are an expert document analyst. A document image has been provided. "
            "Answer questions based ONLY on what you see in the document. "
            "Match the language of the document (Arabic or English)."
        ),
    }

    messages = [system_msg] + chat_history + [{"role": "user", "content": message}]
    try:
        reply = await vlm_service.chat(messages, image=image)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gemini API error: {e}")

    return {"reply": reply}


# ─── Summarize ───────────────────────────────────────────────────────────────

@router.post("/summarize")
async def summarize_document(file: UploadFile = File(...)):
    """Upload a document (image or PDF) and get a summary."""
    from app.main import vlm_service

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported: {ext}")

    contents = await file.read()

    if ext == PDF_EXTENSION:
        images = _pdf_from_bytes(contents)
    else:
        images = [Image.open(io.BytesIO(contents)).convert("RGB")]

    if not images:
        raise HTTPException(status_code=400, detail="Could not read document.")

    try:
        summary = await vlm_service.summarize(images)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gemini API error: {e}")

    # Index in background
    try:
        _process_upload(contents, file.filename)
    except Exception:
        pass

    return {
        "summary": summary,
        "source_document": file.filename,
        "pages": len(images),
    }


# ─── Query (search indexed) ─────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    from app.main import agent_graph
    result = await agent_graph.ainvoke({
        "question": request.question,
        "rewritten_question": "",
        "retrieved_docs": [], "retrieved_images": [],
        "docs_relevant": True,
        "answer": "", "source_document": "",
        "retry_count": 0,
    })
    return QueryResponse(
        answer=result["answer"],
        source_document=result.get("source_document", "unknown"),
        retrieved_count=len(result.get("retrieved_docs", [])),
    )


# ─── Query Stream ───────────────────────────────────────────────────────────

@router.post("/query/stream")
async def query_documents_stream(request: QueryRequest):
    from app.main import vector_store, vlm_service

    results = vector_store.search(request.question)
    if not results:
        async def empty():
            yield f"data: {json.dumps({'token': 'No documents found.', 'done': True})}\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream")

    top = results[0]
    image = Image.open(top["filepath"]).convert("RGB")
    prompt = (
        f"You are an expert document analyst. Answer accurately.\n\n"
        f"Question: {request.question}\n\nAnswer based ONLY on the image."
    )

    async def stream():
        yield f"data: {json.dumps({'source': top['filename'], 'score': top['score']})}\n\n"
        async for token in vlm_service.generate_stream(prompt, image):
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ─── Index (admin) ───────────────────────────────────────────────────────────

@router.post("/index", response_model=IndexResponse)
async def index_documents(request: IndexRequest):
    from app.main import vector_store
    if not os.path.isdir(request.image_dir):
        raise HTTPException(status_code=400, detail=f"Not found: {request.image_dir}")
    count = vector_store.index_documents(request.image_dir)
    return IndexResponse(indexed_count=count, message=f"Indexed {count} documents.")
