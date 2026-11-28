# Basic RAG Project

A small Retrieval-Augmented Generation app: ingest PDFs/text files, retrieve the most relevant
chunks with local embeddings, and answer with source citations using a local LLM via Ollama.
Everything runs on your machine, with no API key and no internet needed after the first model download.

## How it works

1. `rag.py ingest` reads files in `data/` (PDF, TXT, MD), splits them into overlapping chunks,
   embeds them with `all-MiniLM-L6-v2`, and saves the index to `index/`.
2. `rag.py ask "..."` embeds your question, finds the top 4 chunks by cosine similarity,
   and asks the local model (via Ollama) to answer using only that context, with `[file p.N]` citations.
3. `app.py` is a Streamlit UI on top of the same functions.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com), then download a model (once):

```bash
ollama pull llama3.2      # ~2 GB, runs on most laptops. Alternatives: qwen2.5:3b, mistral, gemma2:2b
```

Ollama runs in the background after install. To use a different model, change `LLM_MODEL` at the top of `rag.py`.

## Run

```bash
# 1. Put your PDFs / .txt / .md files in data/  (a sample.txt is included)
python rag.py ingest

# 2a. Ask from the terminal
python rag.py ask "What are the steps in a RAG pipeline?"

# 2b. Or use the web UI
streamlit run app.py
```

Re-run `python rag.py ingest` whenever you add or change files in `data/`.

## Ideas to extend it

- Hybrid search: add BM25 (`rank-bm25`) and merge with embedding scores.
- Reranking with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- An evaluation script: 20 questions with expected answers, measure hit rate@k.
- Swap the numpy index for FAISS or Chroma when your data grows.
- Chunk by headings or sections instead of fixed word counts.
# Basic_Rag_Project
# Basic_Rag_Project
