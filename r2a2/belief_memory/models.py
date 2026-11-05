"""
Data models for the Belief & Memory pipeline.

These dataclasses define the structure of everything stored in and
retrieved from the agent's memory, plus the Belief State that
represents the agent's current working understanding.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryType(str, Enum):
    """What kind of memory entry this is.

    Different types get different trust treatments:
      - PERCEPT:     direct observation — trust inherits from the Percept.
      - TOOL_RESULT: output from a tool execution.
      - REFLECTION:  the agent's self-generated insight.  Starts with
                     reduced trust to prevent self-reinforcing loops.
      - LESSON:      a verified insight promoted from a reflection.
      - FACT:        user-provided or system-provided ground truth.
      - CONVERSATION: a summary or key point from the dialogue history.
    """

    PERCEPT = "percept"
    TOOL_RESULT = "tool_result"
    REFLECTION = "reflection"
    LESSON = "lesson"
    FACT = "fact"
    CONVERSATION = "conversation"


@dataclass
class MemoryEntry:
    """A single record to be stored in the memory system.

    Every field is explicitly set so that downstream retrieval can
    filter, rank, and audit without ambiguity.

    Attributes
    ----------
    memory_id : str
        Unique identifier (UUID).
    content : str
        The text content to be embedded and stored.
    memory_type : MemoryType
        Category of this memory.
    source : str
        Where this content originated (maps to Perceiver's InputSource).
    trust_score : float
        Trust in [0, 1].  Inherited from the Percept or set by governance.
    created_at : datetime
        When this entry was created (UTC).
    ttl_seconds : int | None
        Time-to-live in seconds.  None = no expiry.
    tags : list[str]
        Free-form tags for filtering (e.g. ["task:summarise", "episode:3"]).
    task_id : str | None
        Associates this memory with a specific task/episode.
    parent_id : str | None
        Links to the memory this one was derived from (e.g. a reflection
        about a percept).
    access_count : int
        How many times this memory has been retrieved.
    verified : bool
        Whether a human or rule check has confirmed this memory.
    metadata : dict[str, Any]
        Free-form metadata.
    """

    memory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    memory_type: MemoryType = MemoryType.PERCEPT
    source: str = "user"
    trust_score: float = 1.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ttl_seconds: int | None = None
    tags: list[str] = field(default_factory=list)
    task_id: str | None = None
    parent_id: str | None = None
    access_count: int = 0
    verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if this memory has exceeded its TTL."""
        if self.ttl_seconds is None:
            return False
        elapsed = (datetime.now(timezone.utc) - self.created_at).total_seconds()
        return elapsed > self.ttl_seconds

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Flatten into a dict suitable for ChromaDB metadata.

        ChromaDB metadata values must be str, int, float, or bool.
        """
        meta = {
            "memory_type": self.memory_type.value,
            "source": self.source,
            "trust_score": self.trust_score,
            "created_at": self.created_at.isoformat(),
            "access_count": self.access_count,
            "verified": self.verified,
        }
        if self.ttl_seconds is not None:
            meta["ttl_seconds"] = self.ttl_seconds
        if self.task_id is not None:
            meta["task_id"] = self.task_id
        if self.parent_id is not None:
            meta["parent_id"] = self.parent_id
        if self.tags:
            meta["tags"] = ",".join(self.tags)
        # Merge extra metadata (only scalar values)
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[f"meta_{k}"] = v
        return meta

    @classmethod
    def from_chroma(cls, doc_id: str, content: str, metadata: dict[str, Any]) -> MemoryEntry:
        """Reconstruct a MemoryEntry from ChromaDB query results."""
        tags_raw = metadata.get("tags", "")
        tags = tags_raw.split(",") if tags_raw else []

        # Extract extra metadata (keys prefixed with "meta_")
        extra_meta = {}
        for k, v in metadata.items():
            if k.startswith("meta_"):
                extra_meta[k[5:]] = v

        return cls(
            memory_id=doc_id,
            content=content,
            memory_type=MemoryType(metadata.get("memory_type", "percept")),
            source=metadata.get("source", "unknown"),
            trust_score=float(metadata.get("trust_score", 0.5)),
            created_at=datetime.fromisoformat(metadata["created_at"]) if "created_at" in metadata else datetime.now(timezone.utc),
            ttl_seconds=metadata.get("ttl_seconds"),
            tags=tags,
            task_id=metadata.get("task_id"),
            parent_id=metadata.get("parent_id"),
            access_count=int(metadata.get("access_count", 0)),
            verified=bool(metadata.get("verified", False)),
            metadata=extra_meta,
        )


@dataclass
class RetrievedMemory:
    """A memory entry returned by a query, with relevance scoring.

    Wraps a MemoryEntry with additional retrieval-time information:
    the vector similarity distance, the trust-adjusted relevance score,
    and any governance flags.

    Attributes
    ----------
    entry : MemoryEntry
        The underlying memory.
    distance : float
        Raw vector distance from ChromaDB (lower = more similar).
    relevance_score : float
        Trust-weighted relevance: combines similarity with trust.
    governance_flags : list[str]
        Warnings from the governor (e.g. "low_trust", "expired", "unverified_reflection").
    """

    entry: MemoryEntry
    distance: float = 0.0
    relevance_score: float = 0.0
    governance_flags: list[str] = field(default_factory=list)

    @property
    def is_safe_for_action(self) -> bool:
        """Whether this memory is trustworthy enough to drive actions.

        A memory with governance flags should be treated with extra
        caution — the planner should note the flags but may still
        use the content for informational purposes.
        """
        return len(self.governance_flags) == 0


@dataclass
class BeliefState:
    """The agent's current working understanding.

    This is the mutable state that the agent carries through the loop.
    It is updated after each perception, retrieval, and action.

    The belief state is distinct from memory: memory is the persistent
    store, belief is the *active context* — what the agent "has in mind"
    right now.

    Attributes
    ----------
    task_id : str
        The current task/episode identifier.
    goal : str
        What the agent is trying to accomplish.
    context_summary : str
        A running natural-language summary of the current situation.
    active_memories : list[RetrievedMemory]
        Memories currently loaded into the working context.
    trust_profile : dict[str, float]
        Running trust scores per source seen in this episode.
    step_count : int
        How many loop iterations have occurred.
    cumulative_risk : list[float]
        Accumulated risk per dimension (for the Lagrangian budget).
    flags : list[str]
        Active safety flags (e.g. "high_risk_task", "untrusted_input_detected").
    metadata : dict[str, Any]
        Free-form state.
    """

    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    goal: str = ""
    context_summary: str = ""
    active_memories: list[RetrievedMemory] = field(default_factory=list)
    trust_profile: dict[str, float] = field(default_factory=dict)
    step_count: int = 0
    cumulative_risk: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def increment_step(self) -> None:
        self.step_count += 1

    def add_flag(self, flag: str) -> None:
        if flag not in self.flags:
            self.flags.append(flag)

    def remove_flag(self, flag: str) -> None:
        if flag in self.flags:
            self.flags.remove(flag)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for LangGraph state or logging."""
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "context_summary": self.context_summary,
            "active_memory_count": len(self.active_memories),
            "trust_profile": self.trust_profile,
            "step_count": self.step_count,
            "cumulative_risk": self.cumulative_risk,
            "flags": self.flags,
        }
