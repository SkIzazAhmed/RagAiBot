"""HTTP layer: validate input, call the modules, turn failures into clear status codes."""

import tempfile
import threading
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import chunker, extract, images, llm, rag, store
from . import config as C

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")
IMAGES = images.ImageIndex()
_upload_lock = threading.Lock()


def _topic(topic_id: str):
    try:
        topic = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


# Plain 'def' (not async): FastAPI then runs it in a worker thread, so embedding a PDF or waiting
# for the LLM does not freeze the server for everyone else.
@app.post("/upload")
def upload(file: Annotated[UploadFile, File()], topicId: Annotated[str | None, Form()] = None):
    """Index a PDF. Send an existing topicId to add another chapter to that topic."""
    old = _topic(topicId) if topicId else None
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The PDF is larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a real PDF")

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        pages = extract.extract_pages(tmp.name)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)

    chunks = chunker.chunk_pages(pages, C.CHUNK_WORDS, C.OVERLAP_WORDS, source=name)
    if not chunks:
        raise HTTPException(422, "No usable text found in this PDF")
    try:
        vectors = llm.embed_docs([chunker.embed_text(c) for c in chunks])
    except llm.ModelError as e:
        raise HTTPException(503, str(e)) from e

    with _upload_lock:
        if old:
            old_chunks, old_vectors = _topic(topicId)
            if any(c["source"] == name for c in old_chunks):
                raise HTTPException(409, f"{name} is already in this topic")
            for n, c in enumerate(chunks, start=len(old_chunks)):
                c["id"] = f"c{n:03d}"
            chunks, vectors = old_chunks + chunks, np.vstack([old_vectors, vectors])
        topic_id = topicId or uuid.uuid4().hex[:12]
        store.save(topic_id, chunks, vectors)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks),
            "files": list(dict.fromkeys(c["source"] for c in chunks))}


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]
    previousQuestion: Annotated[str | None, StringConstraints(max_length=500)] = None


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors = _topic(body.topicId)
    try:
        res = rag.answer(body.question, chunks, vectors, IMAGES, body.previousQuestion)
    except llm.ModelError as e:
        raise HTTPException(503, str(e)) from e
    return {
        "answer": res["answer"],
        "image": res["image"],
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3), "refused_by": res["refused_by"], "support": res["support"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    _topic(topic_id)
    return IMAGES.items
