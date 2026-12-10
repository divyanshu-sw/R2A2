"""
Memory Store — ChromaDB-backed persistent vector memory.

This module wraps ChromaDB to provide the R2A2 agent with a
trust-annotated, metadata-rich memory system.  Every memory carries
provenance (where it came from), trust (how much to believe it),
and temporal metadata (when it was created, when it expires).

Design decisions
----------------
1. Uses ChromaDB's built-in embedding function (all-MiniLM-L6-v2 by
   default) so no external API call is needed for embeddings.
2. All trust/provenance metadata is stored in ChromaDB's metadata
   fields, enabling server-side filtering on retrieval.
3. Supports multiple collections — e.g. one per task, or one for
   long-term lessons and one for working episode memory.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any


from r2a2.belief_memory.models import MemoryEntry, MemoryType

logger = logging.getLogger(__name__)


class MemoryStore:
    """ChromaDB-backed vector store with trust metadata.

    Parameters
    ----------
    persist_directory : str | None
        Path to persist the ChromaDB data.  If None, uses an
        ephemeral in-memory client (good for tests).
    collection_name : str
        Name of the ChromaDB collection.
    embedding_function : Any
        Custom embedding function.  If None, uses ChromaDB's default
        (all-MiniLM-L6-v2 via sentence-transformers).
    """

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str = "r2a2_memory",
        embedding_function: Any = None,
    ):
        import chromadb
        from chromadb.config import Settings

        self._embedding_function = embedding_function
        if persist_directory:
            self._client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
        else:
            self._client = chromadb.EphemeralClient(
                settings=Settings(anonymized_telemetry=False),
            )

        kwargs: dict[str, Any] = {"name": collection_name}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function

        self._collection = self._client.get_or_create_collection(
            **kwargs,
            metadata={"hnsw:space": "cosine"},
        )
        self._collection_name = collection_name

    # ── Write ───────────────────────────────────────────────────────────

    def store(self, entry: MemoryEntry) -> str:
        """Store a single memory entry.  Returns the memory_id."""
        self._collection.upsert(
            ids=[entry.memory_id],
            documents=[entry.content],
            metadatas=[entry.to_chroma_metadata()],
        )
        logger.debug(
            "Stored memory %s (type=%s, trust=%.2f)",
            entry.memory_id, entry.memory_type.value, entry.trust_score,
        )
        return entry.memory_id

    def store_many(self, entries: list[MemoryEntry]) -> list[str]:
        """Store multiple entries in a single batch."""
        if not entries:
            return []
        self._collection.upsert(
            ids=[e.memory_id for e in entries],
            documents=[e.content for e in entries],
            metadatas=[e.to_chroma_metadata() for e in entries],
        )
        return [e.memory_id for e in entries]

    # ── Read ────────────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
    ) -> list[tuple[MemoryEntry, float]]:
        """Semantic search.  Returns list of (MemoryEntry, distance).

        Parameters
        ----------
        query_text : str
            The text to search for.
        n_results : int
            Maximum number of results.
        where : dict, optional
            ChromaDB metadata filter (e.g. ``{"trust_score": {"$gte": 0.3}}``).
        where_document : dict, optional
            ChromaDB document content filter.

        Returns
        -------
        list[tuple[MemoryEntry, float]]
            Matching entries with their cosine distances (lower = closer).
        """
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self._collection.count() or 1),
        }
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        if self._collection.count() == 0:
            return []

        results = self._collection.query(**kwargs)

        entries: list[tuple[MemoryEntry, float]] = []
        ids = results["ids"][0] if results["ids"] else []
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        dists = results["distances"][0] if results["distances"] else []

        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            entry = MemoryEntry.from_chroma(doc_id, doc, meta)
            entries.append((entry, dist))

        return entries

    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        """Retrieve a single entry by its ID."""
        result = self._collection.get(ids=[memory_id])
        if not result["ids"]:
            return None
        return MemoryEntry.from_chroma(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
        )

    def get_by_type(
        self,
        memory_type: MemoryType,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        """Get all entries of a given type."""
        result = self._collection.get(
            where={"memory_type": memory_type.value},
            limit=limit,
        )
        entries = []
        for doc_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            entries.append(MemoryEntry.from_chroma(doc_id, doc, meta))
        return entries

    def get_by_task(self, task_id: str, limit: int = 50) -> list[MemoryEntry]:
        """Get all entries associated with a specific task."""
        result = self._collection.get(
            where={"task_id": task_id},
            limit=limit,
        )
        entries = []
        for doc_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            entries.append(MemoryEntry.from_chroma(doc_id, doc, meta))
        return entries

    # ── Update ──────────────────────────────────────────────────────────

    def update_trust(self, memory_id: str, new_trust: float) -> bool:
        """Update the trust score of an existing entry."""
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.trust_score = max(0.0, min(1.0, new_trust))
        self.store(entry)
        return True

    def increment_access(self, memory_id: str) -> bool:
        """Bump the access counter (for retrieval tracking)."""
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.access_count += 1
        self.store(entry)
        return True

    def verify_memory(self, memory_id: str) -> bool:
        """Mark a memory as verified (e.g. by human or rule check)."""
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.verified = True
        # Verified memories get a trust boost
        entry.trust_score = min(1.0, entry.trust_score + 0.2)
        self.store(entry)
        return True

    # ── Delete ──────────────────────────────────────────────────────────

    def delete(self, memory_id: str) -> bool:
        """Delete a memory entry by ID."""
        try:
            self._collection.delete(ids=[memory_id])
            return True
        except Exception:
            return False

    def delete_expired(self) -> int:
        """Scan and delete all entries that have exceeded their TTL.

        Returns the number of entries deleted.
        """
        # ChromaDB doesn't support computed filters, so we must
        # fetch entries that have a TTL and check manually.
        result = self._collection.get(
            where={"ttl_seconds": {"$gt": 0}},
        )
        deleted = 0
        now = datetime.now(timezone.utc)
        for doc_id, meta in zip(result["ids"], result["metadatas"]):
            created = datetime.fromisoformat(meta["created_at"])
            ttl = meta["ttl_seconds"]
            if (now - created).total_seconds() > ttl:
                self._collection.delete(ids=[doc_id])
                deleted += 1
                logger.info("Expired memory %s deleted (TTL=%ds)", doc_id, ttl)
        return deleted

    def clear(self) -> None:
        """Delete the entire collection and recreate it."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
            **({"embedding_function": self._embedding_function} if self._embedding_function is not None else {}),
        )

    # ── Info ────────────────────────────────────────────────────────────

    @property
    def count(self) -> int:
        """Total number of entries in the collection."""
        return self._collection.count()
