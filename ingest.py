"""Step 1 of RAG: load documents, split them into chunks, embed them, save an index.

Run:  python ingest.py
"""
import json
import os
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types
from pypdf import PdfReader

import config


def load_documents(docs_dir: str) -> list[dict]:
    """Return a list of {source, page, text}. PDFs keep page numbers for citations."""
    pages = []
    for path in sorted(Path(docs_dir).iterdir()):
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append({"source": path.name, "page": i, "text": text})
        elif path.suffix.lower() in (".md", ".txt"):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                pages.append({"source": path.name, "page": None, "text": text})
    return pages


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring to cut at paragraph or sentence ends."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Look back for a natural break so we don't cut words/sentences in half
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed_texts(client, texts: list[str], task_type: str, batch_size: int = 50) -> np.ndarray:
    """Embed texts in batches and L2-normalise them (so dot product = cosine similarity)."""
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = config.with_retry(
            client.models.embed_content,
            model=config.EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def main():
    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    pages = load_documents(config.DOCS_DIR)
    if not pages:
        raise SystemExit(f"No .pdf/.md/.txt files found in '{config.DOCS_DIR}/'")

    chunks = []
    for p in pages:
        for c in chunk_text(p["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            chunks.append({"source": p["source"], "page": p["page"], "text": c})

    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks. Embedding...")
    vectors = embed_texts(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")

    os.makedirs(config.INDEX_DIR, exist_ok=True)
    np.save(os.path.join(config.INDEX_DIR, "vectors.npy"), vectors)
    with open(os.path.join(config.INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    print(f"Index saved to '{config.INDEX_DIR}/' ({vectors.shape[0]} vectors, dim {vectors.shape[1]}).")


if __name__ == "__main__":
    main()
