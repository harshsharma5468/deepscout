"""
RAG (Retrieval-Augmented Generation) module.
Handles document ingestion, chunking, embedding, and context retrieval.
Supports PDF, DOCX, TXT, and HTML files.
"""

import logging
import os
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings

from core.config import config
from core.embeddings import get_embedding_provider
from core.memory import MemoryStore

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Text chunking
# ------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """
    Split text into overlapping chunks by sentence boundaries.
    Falls back to character-level splitting if needed.
    """
    chunk_size = chunk_size or config.chunk_size
    overlap = overlap or config.chunk_overlap

    # Split on sentence endings
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            # If a single sentence exceeds chunk_size, hard-split it
            if len(sentence) > chunk_size:
                for i in range(0, len(sentence), chunk_size - overlap):
                    chunks.append(sentence[i : i + chunk_size])
            else:
                current = sentence

    if current:
        chunks.append(current)

    # Add overlap by prepending tail of previous chunk
    overlapped: list[str] = []
    for i, chunk in enumerate(chunks):
        if i > 0 and overlap > 0:
            prev_tail = chunks[i - 1][-overlap:]
            chunk = prev_tail + " " + chunk
        overlapped.append(chunk.strip())

    return [c for c in overlapped if c]


# ------------------------------------------------------------------
# Document parsers
# ------------------------------------------------------------------

def parse_pdf(path: str) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        logger.error("pypdf not installed.")
        return ""
    except Exception as e:
        logger.error("PDF parse error: %s", e)
        return ""


def parse_docx(path: str) -> str:
    try:
        import docx
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        logger.error("python-docx not installed.")
        return ""
    except Exception as e:
        logger.error("DOCX parse error: %s", e)
        return ""


def parse_html(path: str) -> str:
    try:
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        return soup.get_text(separator="\n")
    except Exception as e:
        logger.error("HTML parse error: %s", e)
        return ""


def parse_txt(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        logger.error("TXT parse error: %s", e)
        return ""


def parse_document(path: str) -> str:
    """Auto-detect file type and extract text."""
    ext = Path(path).suffix.lower()
    parsers = {
        ".pdf": parse_pdf,
        ".docx": parse_docx,
        ".doc": parse_docx,
        ".html": parse_html,
        ".htm": parse_html,
        ".txt": parse_txt,
        ".md": parse_txt,
    }
    parser = parsers.get(ext, parse_txt)
    return parser(path)


# ------------------------------------------------------------------
# Document store (ChromaDB collection)
# ------------------------------------------------------------------

class DocumentStore:
    """
    Stores document chunks as embeddings in a dedicated ChromaDB collection.
    Supports multi-document ingestion and semantic retrieval.
    """

    def __init__(self):
        self._embedder = get_embedding_provider()
        self._client = chromadb.PersistentClient(
            path=config.vectorstore_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=config.docs_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest(self, path: str) -> int:
        """
        Parse, chunk, embed, and store a document.
        Returns the number of chunks stored.
        """
        path = os.path.abspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        text = parse_document(path)
        if not text.strip():
            raise ValueError(f"No text extracted from: {path}")

        chunks = chunk_text(text)
        filename = os.path.basename(path)

        metadatas = [
            {"source": filename, "path": path, "chunk_index": i}
            for i in range(len(chunks))
        ]

        # Use MemoryStore batch-add logic but on our doc collection
        embeddings = self._embedder.embed_batch(chunks)
        valid = [
            (f"{filename}_{i}", emb, chunk, meta)
            for i, (emb, chunk, meta) in enumerate(zip(embeddings, chunks, metadatas))
            if emb
        ]
        if not valid:
            return 0

        ids, embs, docs, metas = zip(*valid)
        self._collection.add(
            ids=list(ids),
            embeddings=list(embs),
            documents=list(docs),
            metadatas=list(metas),
        )
        logger.info("Ingested %d chunks from '%s'.", len(valid), filename)
        return len(valid)

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """Retrieve top-k relevant chunks for a query."""
        top_k = top_k or config.top_k_retrieval
        if self._collection.count() == 0:
            return []

        embedding = self._embedder.embed(query)
        if not embedding:
            return []

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({"text": doc, "metadata": meta, "distance": dist})
        return output

    def list_documents(self) -> list[str]:
        """Return unique source filenames stored."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in results["metadatas"]}
        return sorted(sources)

    def count(self) -> int:
        return self._collection.count()

    def build_context(self, query: str, top_k: int = None) -> str:
        """Build a formatted context string from retrieved chunks."""
        chunks = self.search(query, top_k)
        if not chunks:
            return ""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            src = chunk["metadata"].get("source", "unknown")
            parts.append(f"[Source {i}: {src}]\n{chunk['text']}")
        return "\n\n---\n\n".join(parts)
