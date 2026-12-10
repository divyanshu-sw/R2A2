"""Dependency-free persistent memory with lexical retrieval.

This is deliberately not called semantic/vector search. Use MemoryStore's
ChromaDB backend when embeddings are wanted. Both implement the manager API.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from .models import MemoryEntry, MemoryType


class SQLiteMemoryStore:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, content TEXT, metadata TEXT)"
        )
        self.connection.commit()

    def store(self, entry: MemoryEntry) -> str:
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO memories VALUES (?, ?, ?)",
                                    (entry.memory_id, entry.content, json.dumps(entry.to_chroma_metadata())))
        return entry.memory_id

    def store_many(self, entries):
        return [self.store(entry) for entry in entries]

    def _entries(self):
        return [MemoryEntry.from_chroma(mid, content, json.loads(meta))
                for mid, content, meta in self.connection.execute("SELECT id, content, metadata FROM memories")]

    @staticmethod
    def _matches(meta, where):
        if not where:
            return True
        if "$and" in where:
            return all(SQLiteMemoryStore._matches(meta, item) for item in where["$and"])
        for key, condition in where.items():
            value = meta.get(key)
            if isinstance(condition, dict):
                for op, operand in condition.items():
                    if op == "$gte":
                        if value is None or value < operand:
                            return False
                    elif op == "$in":
                        if value not in operand:
                            return False
                    else:
                        raise ValueError(f"Unsupported memory filter: {op}")
            elif value != condition:
                return False
        return True

    def query(self, query_text, n_results=5, where=None, where_document=None):
        tokens = set(re.findall(r"\w+", query_text.lower()))
        matches = []
        for entry in self._entries():
            if not self._matches(entry.to_chroma_metadata(), where):
                continue
            if where_document:
                if set(where_document) != {"$contains"}:
                    raise ValueError("Only $contains document filters are supported")
                if where_document["$contains"] not in entry.content:
                    continue
            words = set(re.findall(r"\w+", entry.content.lower()))
            similarity = len(tokens & words) / max(1, len(tokens | words))
            matches.append((entry, 1.0 - similarity))
        return sorted(matches, key=lambda row: (row[1], row[0].memory_id))[:n_results]

    def get_by_id(self, memory_id):
        row = self.connection.execute("SELECT id, content, metadata FROM memories WHERE id=?", (memory_id,)).fetchone()
        return MemoryEntry.from_chroma(row[0], row[1], json.loads(row[2])) if row else None

    def get_by_type(self, memory_type: MemoryType, limit=20):
        return [e for e in self._entries() if e.memory_type == memory_type][:limit]

    def get_by_task(self, task_id, limit=50):
        return [e for e in self._entries() if e.task_id == task_id][:limit]

    def verify_memory(self, memory_id):
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.verified = True
        entry.trust_score = min(1.0, entry.trust_score + 0.2)
        self.store(entry)
        return True

    def update_trust(self, memory_id, new_trust):
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.trust_score = max(0.0, min(1.0, new_trust))
        self.store(entry)
        return True

    def increment_access(self, memory_id):
        entry = self.get_by_id(memory_id)
        if entry is None:
            return False
        entry.access_count += 1
        self.store(entry)
        return True

    def delete(self, memory_id):
        with self.connection:
            cursor = self.connection.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return cursor.rowcount > 0

    def delete_expired(self):
        return sum(self.delete(e.memory_id) for e in self._entries() if e.is_expired)

    def clear(self):
        with self.connection:
            self.connection.execute("DELETE FROM memories")

    @property
    def count(self):
        return self.connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def close(self):
        self.connection.close()
