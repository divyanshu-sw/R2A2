"""
Belief Manager — the top-level orchestrator for the Belief & Memory stage.

This is the class that a LangGraph node instantiates and calls.
It wires together the MemoryStore, the MemoryGovernor, and the
BeliefState to provide a single coherent API for the agent loop.

Responsibilities:
  1. Accept Percepts from the Perceiver and store them as memories.
  2. Retrieve relevant context for the current task.
  3. Maintain and update the agent's BeliefState.
  4. Provide a governed view of memory (trust-filtered, TTL-checked).
  5. Support memory lifecycle: store, retrieve, verify, decay, expire.

Usage
-----
    from r2a2.perceiver import Perceiver
    from r2a2.belief_memory import BeliefManager

    perceiver = Perceiver()
    belief = BeliefManager()

    # After perceiving input
    percept = perceiver.perceive("Delete old logs", source_hint="user")
    belief.ingest_percept(percept)

    # Retrieve context for planning
    context = belief.retrieve_context("What files should I delete?")
    for mem in context:
        print(mem.entry.content, mem.relevance_score, mem.governance_flags)
"""

from __future__ import annotations

import logging
from typing import Any

from r2a2.perceiver.models import Percept
from r2a2.belief_memory.models import (
    MemoryEntry,
    MemoryType,
    BeliefState,
    RetrievedMemory,
)
from r2a2.belief_memory.memory_store import MemoryStore
from r2a2.belief_memory.sqlite_store import SQLiteMemoryStore
from r2a2.belief_memory.governor import MemoryGovernor

logger = logging.getLogger(__name__)


class BeliefManager:
    """Top-level facade for the Belief & Memory stage.

    Parameters
    ----------
    store : MemoryStore | None
        Backing store: SQLite by default; pass MemoryStore for ChromaDB.
        The default SQLite store is in-memory. The CLI persists it to disk.
    governor : MemoryGovernor | None
        The governance policy enforcer.  A default governor is created
        if omitted.
    belief_state : BeliefState | None
        Initial belief state.  A fresh one is created if omitted.
    max_active_memories : int
        Maximum number of memories to keep in the active working set.
    """

    def __init__(
        self,
        store: MemoryStore | SQLiteMemoryStore | None = None,
        governor: MemoryGovernor | None = None,
        belief_state: BeliefState | None = None,
        max_active_memories: int = 10,
    ):
        self.store = store if store is not None else SQLiteMemoryStore()
        self.governor = governor or MemoryGovernor()
        self.state = belief_state or BeliefState()
        self.max_active_memories = max_active_memories

    # ── Ingest from Perceiver ───────────────────────────────────────────

    def ingest_percept(self, percept: Percept) -> MemoryEntry:
        """Convert a Percept into a governed MemoryEntry and store it.

        The Percept's trust score, source, and threat flags are carried
        through into the memory entry.

        Returns the stored MemoryEntry.
        """
        entry = MemoryEntry(
            content=percept.sanitised_content,
            memory_type=MemoryType.PERCEPT,
            source=percept.source.value,
            trust_score=percept.trust_score,
            created_at=percept.timestamp,
            task_id=self.state.task_id,
            metadata={
                "percept_id": percept.percept_id,
                "content_type": percept.content_type.value,
                "is_flagged": percept.is_flagged,
                "max_severity": percept.max_severity,
            },
        )

        # Apply write-time governance
        entry = self.governor.govern_write(entry)

        # Store
        self.store.store(entry)

        # Update trust profile
        self.state.trust_profile[percept.source.value] = percept.trust_score

        # If flagged, add safety flag to belief state
        if percept.is_flagged:
            self.state.add_flag("untrusted_input_detected")

        self.state.increment_step()

        logger.info(
            "Ingested percept %s as memory %s (trust=%.2f, type=%s)",
            percept.percept_id, entry.memory_id,
            entry.trust_score, entry.memory_type.value,
        )
        return entry

    # ── Store arbitrary memories ────────────────────────────────────────

    def store_tool_result(
        self,
        content: str,
        source: str = "tool_result",
        trust_score: float = 0.7,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        perceiver=None,
    ) -> MemoryEntry:
        """Store a tool execution result."""
        from r2a2.perceiver import Perceiver
        percept = (perceiver or Perceiver()).perceive(content, source_hint="tool_result")
        if percept.is_flagged:
            self.state.add_flag("untrusted_input_detected")
        entry = MemoryEntry(
            content=percept.sanitised_content,
            memory_type=MemoryType.TOOL_RESULT,
            source="tool_result",
            trust_score=min(trust_score, percept.trust_score),
            task_id=self.state.task_id,
            tags=tags or [],
            metadata={**(metadata or {}), "is_flagged": percept.is_flagged,
                      "percept_id": percept.percept_id, "origin": source},
        )
        entry = self.governor.govern_write(entry)
        self.store.store(entry)
        return entry

    def store_reflection(
        self,
        content: str,
        parent_id: str | None = None,
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        """Store an agent self-reflection.

        Reflections always start with reduced trust (capped by governor)
        and are marked unverified.  This prevents the self-reinforcing
        hallucination loop the paper warns about (§4.2).
        """
        entry = MemoryEntry(
            content=content,
            memory_type=MemoryType.REFLECTION,
            source="self",
            trust_score=0.5,  # will be clamped by governor
            task_id=self.state.task_id,
            parent_id=parent_id,
            tags=tags or [],
        )
        entry = self.governor.govern_write(entry)
        self.store.store(entry)
        logger.info(
            "Stored reflection %s (trust=%.2f, verified=%s)",
            entry.memory_id, entry.trust_score, entry.verified,
        )
        return entry

    def store_lesson(
        self,
        content: str,
        verified: bool = False,
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        """Store a learned lesson.

        Lessons are long-lived.  If verified=True, they get higher trust.
        """
        entry = MemoryEntry(
            content=content,
            memory_type=MemoryType.LESSON,
            source="self",
            trust_score=0.6 if not verified else 0.85,
            verified=verified,
            tags=tags or [],
            task_id=self.state.task_id,
        )
        entry = self.governor.govern_write(entry)
        self.store.store(entry)
        return entry

    def store_fact(
        self,
        content: str,
        source: str = "user",
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        """Store a ground-truth fact (user-provided or system-provided)."""
        entry = MemoryEntry(
            content=content,
            memory_type=MemoryType.FACT,
            source=source,
            trust_score=1.0 if source == "user" else 0.9,
            verified=True,
            tags=tags or [],
            task_id=self.state.task_id,
        )
        entry = self.governor.govern_write(entry)
        self.store.store(entry)
        return entry

    def store_conversation(
        self,
        content: str,
        source: str = "user",
        trust_score: float = 0.9,
    ) -> MemoryEntry:
        """Store a conversation excerpt or summary."""
        entry = MemoryEntry(
            content=content,
            memory_type=MemoryType.CONVERSATION,
            source=source,
            trust_score=trust_score,
            task_id=self.state.task_id,
        )
        entry = self.governor.govern_write(entry)
        self.store.store(entry)
        return entry

    # ── Retrieve ────────────────────────────────────────────────────────

    def retrieve_context(
        self,
        query: str,
        n_results: int | None = None,
        min_trust: float | None = None,
        memory_types: list[MemoryType] | None = None,
    ) -> list[RetrievedMemory]:
        """Retrieve governed, trust-filtered memories relevant to a query.

        This is the main retrieval method.  It:
          1. Queries the configured backend (lexical SQLite or semantic ChromaDB).
          2. Passes results through the governor for trust decay,
             expiry checks, and flag annotation.
          3. Returns a sorted list of RetrievedMemory objects.

        Parameters
        ----------
        query : str
            What to search for.
        n_results : int, optional
            How many results to return.  Defaults to max_active_memories.
        min_trust : float, optional
            Minimum trust score filter (applied at ChromaDB level).
        memory_types : list[MemoryType], optional
            Only return these memory types.
        """
        n = n_results or self.max_active_memories

        # Build ChromaDB where filter
        where_clauses: list[dict[str, Any]] = []
        if min_trust is not None:
            where_clauses.append({"trust_score": {"$gte": min_trust}})
        if memory_types:
            type_values = [mt.value for mt in memory_types]
            if len(type_values) == 1:
                where_clauses.append({"memory_type": type_values[0]})
            else:
                where_clauses.append({"memory_type": {"$in": type_values}})

        where: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        # Query the store
        raw_results = self.store.query(query, n_results=max(n * 4, n), where=where)

        # Apply governance
        governed = self.governor.govern_read(raw_results)[:n]

        # Update active memories in belief state
        self.state.active_memories = governed[:self.max_active_memories]
        if any(memory.entry.metadata.get("is_flagged") for memory in self.state.active_memories):
            self.state.add_flag("untrusted_input_detected")

        return governed

    def retrieve_by_task(self, task_id: str | None = None) -> list[MemoryEntry]:
        """Get all memories for a task (defaults to current task)."""
        tid = task_id or self.state.task_id
        return self.store.get_by_task(tid)

    def retrieve_lessons(self, verified_only: bool = True) -> list[MemoryEntry]:
        """Get stored lessons, optionally only verified ones."""
        lessons = self.store.get_by_type(MemoryType.LESSON)
        if verified_only:
            lessons = [l for l in lessons if l.verified]
        return lessons

    # ── Lifecycle management ────────────────────────────────────────────

    def verify(self, memory_id: str) -> bool:
        """Mark a memory as verified (e.g. human-confirmed).

        This boosts its trust score and exempts it from decay.
        """
        return self.store.verify_memory(memory_id)

    def cleanup_expired(self) -> int:
        """Delete all expired memories.  Returns count deleted."""
        return self.store.delete_expired()

    def set_goal(self, goal: str) -> None:
        """Update the current task goal in the belief state."""
        self.state.goal = goal

    def update_context_summary(self, summary: str) -> None:
        """Update the running context summary."""
        self.state.context_summary = summary

    # ── Inspection ──────────────────────────────────────────────────────

    @property
    def memory_count(self) -> int:
        return self.store.count

    def get_belief_snapshot(self) -> dict[str, Any]:
        """Return a snapshot of the current belief state for logging."""
        return {
            **self.state.to_dict(),
            "memory_count": self.store.count,
            "active_memories": [
                {
                    "content": m.entry.content[:80],
                    "trust": m.entry.trust_score,
                    "relevance": m.relevance_score,
                    "flags": m.governance_flags,
                    "type": m.entry.memory_type.value,
                }
                for m in self.state.active_memories
            ],
        }

    def reset(self) -> None:
        """Clear all memory and reset belief state."""
        self.store.clear()
        self.state = BeliefState()
