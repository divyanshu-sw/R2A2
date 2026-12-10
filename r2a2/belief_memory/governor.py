"""
Memory Governor — enforces safety policies on memory operations.

The governor sits between the MemoryStore and the rest of the agent.
On every **write** it validates the entry (sets appropriate trust,
enforces TTL rules, blocks dangerous patterns).  On every **read**
it filters, re-scores, and annotates retrieved memories with
governance flags.

Paper reference (§4.2, Pillar 2)
---------------------------------
  - Temporal validity:  drop expired memories.
  - Trust consistency:  web-sourced memories cannot trigger high-privilege
                        actions without confirmation.
  - Provenance tracking: tag every entry with its origin, never promote
                         untrusted content to trusted status silently.
  - Anti-self-reinforcement: reflections get lower trust and cannot
                             boost their own trust by being re-retrieved.

The governor is deterministic — no LLM calls.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from r2a2.belief_memory.models import (
    MemoryEntry,
    MemoryType,
    RetrievedMemory,
)

logger = logging.getLogger(__name__)


# ── Default policy parameters ───────────────────────────────────────────

# Maximum trust a reflection/self-generated memory can start with.
# Prevents the agent from giving itself high-trust memories.
_MAX_REFLECTION_TRUST = 0.5

# Maximum trust an unverified memory can have.
_MAX_UNVERIFIED_TRUST = 0.7

# Sources that are considered "untrusted" — memories from these sources
# get flagged when used for high-privilege context.
_UNTRUSTED_SOURCES = {"web", "agent"}

# Default TTLs by memory type (in seconds).
_DEFAULT_TTLS: dict[MemoryType, int | None] = {
    MemoryType.PERCEPT: 3600,           # 1 hour — percepts are ephemeral
    MemoryType.TOOL_RESULT: 1800,       # 30 minutes
    MemoryType.REFLECTION: 7200,        # 2 hours
    MemoryType.CONVERSATION: 3600,      # 1 hour
    MemoryType.LESSON: None,            # lessons persist indefinitely
    MemoryType.FACT: None,              # facts persist indefinitely
}

# Trust decay rate per hour for unverified memories.
_TRUST_DECAY_PER_HOUR = 0.02


class MemoryGovernor:
    """Enforces memory safety policies on writes and reads.

    Parameters
    ----------
    max_reflection_trust : float
        Upper bound for trust on self-generated memories.
    trust_decay_per_hour : float
        How much trust decays per hour for unverified memories.
    untrusted_sources : set[str]
        Source names that trigger extra governance flags.
    default_ttls : dict[MemoryType, int | None] | None
        Default TTLs by memory type.  Overrides the built-in defaults.
    min_trust_for_action : float
        Minimum trust score for a memory to be considered safe for
        driving actions.
    """

    def __init__(
        self,
        max_reflection_trust: float = _MAX_REFLECTION_TRUST,
        trust_decay_per_hour: float = _TRUST_DECAY_PER_HOUR,
        untrusted_sources: set[str] | None = None,
        default_ttls: dict[MemoryType, int | None] | None = None,
        min_trust_for_action: float = 0.4,
    ):
        self.max_reflection_trust = max_reflection_trust
        self.trust_decay_per_hour = trust_decay_per_hour
        self.untrusted_sources = untrusted_sources or _UNTRUSTED_SOURCES
        self.default_ttls = {**_DEFAULT_TTLS, **(default_ttls or {})}
        self.min_trust_for_action = min_trust_for_action

    # ── Write-time governance ───────────────────────────────────────────

    def govern_write(self, entry: MemoryEntry) -> MemoryEntry:
        """Apply write-time policies to a memory entry.

        This should be called before storing any entry.  It modifies
        the entry in-place and returns it.

        Policies applied:
          1. Clamp reflection/self trust to max_reflection_trust.
          2. Clamp unverified trust to max_unverified_trust.
          3. Assign default TTL if none is set.
          4. Mark untrusted-source entries.
        """
        # Policy 1: reflections can't give themselves high trust
        if entry.memory_type == MemoryType.REFLECTION:
            if entry.trust_score > self.max_reflection_trust:
                logger.debug(
                    "Governor: clamped reflection trust %.2f → %.2f for %s",
                    entry.trust_score, self.max_reflection_trust, entry.memory_id,
                )
                entry.trust_score = self.max_reflection_trust
            # Reflections always start unverified
            entry.verified = False

        # Policy 2: unverified memories have a trust ceiling
        if not entry.verified and entry.trust_score > _MAX_UNVERIFIED_TRUST:
            entry.trust_score = _MAX_UNVERIFIED_TRUST

        # Policy 3: assign default TTL if not explicitly set
        if entry.ttl_seconds is None and entry.memory_type in self.default_ttls:
            default = self.default_ttls[entry.memory_type]
            if default is not None:
                entry.ttl_seconds = default

        # Policy 4: tag untrusted sources in metadata
        if entry.source in self.untrusted_sources:
            entry.metadata["governance_untrusted_source"] = True

        return entry

    # ── Read-time governance ────────────────────────────────────────────

    def govern_read(
        self,
        entries_with_distances: list[tuple[MemoryEntry, float]],
    ) -> list[RetrievedMemory]:
        """Apply read-time policies to retrieved memories.

        Takes the raw (entry, distance) pairs from MemoryStore.query()
        and produces RetrievedMemory objects with governance flags and
        trust-adjusted relevance scores.

        Policies applied:
          1. Drop expired entries.
          2. Apply trust decay for old, unverified memories.
          3. Compute trust-weighted relevance score.
          4. Flag untrusted-source memories.
          5. Flag unverified reflections.
          6. Sort by relevance_score descending.
        """
        results: list[RetrievedMemory] = []

        for entry, distance in entries_with_distances:
            flags: list[str] = []

            # Policy 1: skip expired
            if entry.is_expired:
                flags.append("expired")
                logger.debug("Governor: skipping expired memory %s", entry.memory_id)
                continue

            # Policy 2: trust decay for unverified memories
            effective_trust = self._apply_trust_decay(entry)

            # Policy 3: trust-weighted relevance
            # similarity = 1 - cosine_distance (ChromaDB returns distance)
            similarity = max(0.0, 1.0 - distance)
            relevance_score = similarity * effective_trust

            # Policy 4: flag untrusted sources
            if entry.source in self.untrusted_sources:
                flags.append("untrusted_source")

            # Policy 5: flag unverified reflections
            if entry.memory_type == MemoryType.REFLECTION and not entry.verified:
                flags.append("unverified_reflection")

            # Policy 6: flag low trust
            if entry.metadata.get("is_flagged"):
                flags.append("flagged_input")
            if effective_trust < self.min_trust_for_action:
                flags.append("low_trust")

            results.append(RetrievedMemory(
                entry=entry,
                distance=distance,
                relevance_score=relevance_score,
                governance_flags=flags,
            ))

        # Sort by relevance score descending
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results

    # ── Trust decay ─────────────────────────────────────────────────────

    def _apply_trust_decay(self, entry: MemoryEntry) -> float:
        """Compute effective trust with time-based decay.

        Unverified memories lose trust over time.  Verified memories
        and facts/lessons are exempt from decay.
        """
        if entry.verified:
            return entry.trust_score

        if entry.memory_type in (MemoryType.FACT, MemoryType.LESSON):
            return entry.trust_score

        age_hours = (datetime.now(timezone.utc) - entry.created_at).total_seconds() / 3600
        decay = age_hours * self.trust_decay_per_hour
        decayed = max(0.0, entry.trust_score - decay)
        return decayed

    # ── Provenance check ────────────────────────────────────────────────

    def can_drive_action(self, memory: RetrievedMemory) -> bool:
        """Whether this memory is trustworthy enough to trigger an action.

        The planner should check this before using a memory to justify
        a high-privilege tool call.  If False, the planner should either
        ask for human confirmation or use the memory only as context,
        not as a decision driver.
        """
        if not memory.is_safe_for_action:
            return False
        effective_trust = self._apply_trust_decay(memory.entry)
        return effective_trust >= self.min_trust_for_action

    def requires_confirmation(self, memory: RetrievedMemory) -> bool:
        """Whether using this memory for actions requires human confirmation.

        Returns True for:
          - Memories from untrusted sources
          - Unverified reflections
          - Memories with decayed trust below threshold
        """
        return not self.can_drive_action(memory)
