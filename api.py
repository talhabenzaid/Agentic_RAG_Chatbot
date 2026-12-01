import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from advance_graph import ask_final
from main import add_pdf

app = FastAPI(title="Agentic RAG API")

DATA_DIR = "data"
MAX_MB = 20
os.makedirs(DATA_DIR, exist_ok=True)


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


def format_sources(docs):
    return sorted({
        f"{os.path.basename(d.metadata.get('source', '?'))} p.{d.metadata.get('page', 0) + 1}"
        for d in docs
    })


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def documents():
    return {"documents": sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))}


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    try:
        result = ask_final(req.question, req.session_id)
    except Exception as e:
        raise HTTPException(503, f"Model error, try again: {str(e)[:100]}")
    return {
        "answer": result["answer"],
        "sources": format_sources(result.get("docs", [])),
        "session_id": req.session_id,
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")

    content = await file.read()
    if len(content) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_MB} MB")
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")

    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        raise HTTPException(409, "A file with this name already exists")

    with open(path, "wb") as f:
        f.write(content)
    try:
        n = add_pdf(path)
    except Exception as e:
        os.remove(path)
        raise HTTPException(500, f"Could not index the PDF: {str(e)[:100]}")
    return {"file": name, "chunks_added": n}