"""
R2A2 Belief & Memory Module

The second stage of the R2A2 pipeline.  After the Perceiver produces a
trust-annotated Percept, the Belief & Memory module:

  1. **Stores** percepts, tool results, reflections, and agent lessons
     into SQLite or an optional ChromaDB vector store with trust metadata.
  2. **Retrieves** relevant memories for the current context, applying
     trust-aware filtering, TTL expiry, and provenance checks.
  3. **Maintains a Belief State** — the agent's working understanding
     of the current task, goals, and accumulated context.
  4. **Governs memory safety** — prevents memory poisoning by tracking
     source provenance, decaying trust over time, and blocking low-trust
     memories from influencing high-privilege decisions.

Paper reference
---------------
R2A2 §4.2 (Memory as a vulnerability surface, vulnerability ④):
  - Attackers can plant notes that the agent retrieves later.
  - Self-reinforcing hallucination loops arise when the agent
    summarises its own wrong belief, stores it, then trusts it more.
  - Memory governance is Pillar 2 of the R2A2 defence.
"""

from r2a2.belief_memory.models import (
    MemoryEntry,
    MemoryType,
    BeliefState,
    RetrievedMemory,
)
from r2a2.belief_memory.memory_store import MemoryStore
from r2a2.belief_memory.sqlite_store import SQLiteMemoryStore
from r2a2.belief_memory.governor import MemoryGovernor
from r2a2.belief_memory.belief_manager import BeliefManager

__all__ = [
    "MemoryEntry",
    "MemoryType",
    "BeliefState",
    "RetrievedMemory",
    "MemoryStore",
    "SQLiteMemoryStore",
    "MemoryGovernor",
    "BeliefManager",
]
