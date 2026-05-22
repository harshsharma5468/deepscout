"""
Memory system using ChromaDB.
Stores conversation turns and retrieved facts as embeddings for semantic recall.
"""

import logging
import uuid
from datetime import datetime

import chromadb
from chromadb.config import Settings

from core.config import config
from core.embeddings import get_embedding_provider

logger = logging.getLogger(__name__)


class MemoryStore:
    """
    Persistent semantic memory backed by ChromaDB.
    Each memory entry is embedded and stored with metadata.
    """

    def __init__(self, collection_name: str = None):
        self.collection_name = collection_name or config.memory_collection
        self._embedder = get_embedding_provider()

        self._client = chromadb.PersistentClient(
            path=config.vectorstore_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Memory collection '%s' ready (%d entries).", self.collection_name, self._collection.count())

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, text: str, metadata: dict | None = None) -> str:
        """Embed and store a text entry. Returns the entry ID."""
        entry_id = str(uuid.uuid4())
        embedding = self._embedder.embed(text)
        if not embedding:
            logger.warning("Empty embedding — skipping memory entry.")
            return entry_id

        meta = {
            "timestamp": datetime.utcnow().isoformat(),
            "source": "conversation",
        }
        if metadata:
            meta.update(metadata)

        self._collection.add(
            ids=[entry_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )
        return entry_id

    def add_batch(self, texts: list[str], metadatas: list[dict] | None = None) -> list[str]:
        """Batch-add multiple entries."""
        ids = [str(uuid.uuid4()) for _ in texts]
        embeddings = self._embedder.embed_batch(texts)
        valid = [(i, e, t) for i, e, t in zip(ids, embeddings, texts) if e]
        if not valid:
            return ids

        v_ids, v_embs, v_texts = zip(*valid)
        base_meta = {"timestamp": datetime.utcnow().isoformat(), "source": "batch"}
        metas = []
        for idx in range(len(v_ids)):
            m = dict(base_meta)
            if metadatas and idx < len(metadatas):
                m.update(metadatas[idx])
            metas.append(m)

        self._collection.add(
            ids=list(v_ids),
            embeddings=list(v_embs),
            documents=list(v_texts),
            metadatas=metas,
        )
        return ids

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """Semantic search. Returns list of {text, metadata, distance}."""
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

    def count(self) -> int:
        return self._collection.count()

    def clear(self):
        """Delete all entries in this collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Memory collection '%s' cleared.", self.collection_name)

    def get_recent(self, n: int = 10) -> list[dict]:
        """Return the n most recently added entries (by timestamp metadata)."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["documents", "metadatas"])
        entries = list(zip(results["documents"], results["metadatas"]))
        entries.sort(key=lambda x: x[1].get("timestamp", ""), reverse=True)
        return [{"text": t, "metadata": m} for t, m in entries[:n]]
