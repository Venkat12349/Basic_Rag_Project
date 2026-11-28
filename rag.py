"""Minimal RAG pipeline: ingest -> embed -> retrieve -> answer with citations."""
import json
import sys
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
INDEX_DIR = Path("index")
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
TOP_K = 4
LLM_MODEL = "llama3.2"  # any model you have pulled in Ollama, e.g. qwen2.5, mistral, gemma2
OLLAMA_URL = "http://localhost:11434"

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


# ---------- 1. Load documents ----------
def load_pages(path: Path):
    """Yield (page_number, text) for a file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, start=1):
            yield i, page.extract_text() or ""
    elif path.suffix.lower() in {".txt", ".md"}:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


# ---------- 2. Chunk ----------
def chunk_text(text: str):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if len(piece) > 20:  # skip tiny fragments
            yield " ".join(piece)


# ---------- 3. Ingest (build index) ----------
def ingest():
    chunks = []
    for path in sorted(DATA_DIR.glob("*")):
        for page_no, text in load_pages(path):
            for piece in chunk_text(text):
                chunks.append({"source": path.name, "page": page_no, "text": piece})

    if not chunks:
        sys.exit("No documents found in data/. Add PDF, TXT or MD files first.")

    print(f"Embedding {len(chunks)} chunks...")
    vectors = get_embedder().encode(
        [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True
    )
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks))
    print(f"Done. Indexed {len(chunks)} chunks from {DATA_DIR}/")


# ---------- 4. Retrieve ----------
def retrieve(question: str, k: int = TOP_K):
    vectors = np.load(INDEX_DIR / "vectors.npy")
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text())
    q = get_embedder().encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q  # cosine similarity (vectors are normalized)
    top = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top]


# ---------- 5. Generate ----------
PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
Cite sources like [file.pdf p.3] after each claim.
If the answer is not in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""


def answer(question: str):
    hits = retrieve(question)
    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits
    )
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "stream": False,
                "options": {"temperature": 0.2},
                "messages": [
                    {"role": "user", "content": PROMPT.format(context=context, question=question)}
                ],
            },
            timeout=300,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit("Cannot reach Ollama. Install it from https://ollama.com and make sure it is running.")
    except requests.exceptions.HTTPError:
        sys.exit(f"Ollama error: {resp.text}\nDid you run: ollama pull {LLM_MODEL} ?")
    return resp.json()["message"]["content"], hits


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "ingest":
        ingest()
    elif len(sys.argv) >= 3 and sys.argv[1] == "ask":
        text, hits = answer(" ".join(sys.argv[2:]))
        print("\n" + text + "\n\nSources retrieved:")
        for h in hits:
            print(f"  - {h['source']} p.{h['page']} (score {h['score']:.2f})")
    else:
        print('Usage:\n  python rag.py ingest\n  python rag.py ask "your question"')
