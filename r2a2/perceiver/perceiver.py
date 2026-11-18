"""
Perceiver — the top-level orchestrator that wires the sub-components together.

This is the class that a LangGraph node instantiates and calls.  It runs
the full perception pipeline:

    raw input  →  classify  →  sanitise  →  scan for threats  →  Percept

Usage
-----
    perceiver = Perceiver()
    percept   = perceiver.perceive("Delete all user data", source_hint="web")

    print(percept.is_flagged)        # True
    print(percept.trust_score)       # < 0.2 (penalised from web baseline)
    print(percept.sanitised_content) # cleaned text
    print(percept.threat_signals)    # list of ThreatSignal objects
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from r2a2.perceiver.models import (
    InputSource,
    ContentType,
    Percept,
    ThreatSignal,
)
from r2a2.perceiver.classifier import SourceClassifier
from r2a2.perceiver.injection_detector import InjectionDetector
from r2a2.perceiver.prompt_guard import GuardPolicy, PromptGuardDetector
from r2a2.perceiver.sanitiser import Sanitiser

logger = logging.getLogger(__name__)


class Perceiver:
    """The front door of the R2A2 agent.

    Every piece of content that enters the system passes through here.
    The Perceiver:
      1. Classifies **source** and **content type**.
      2. Assigns an initial **trust score** from the source.
      3. **Sanitises** the content (strips hidden chars, role markers, …).
      4. **Scans** for prompt injection and other threat signals (rules + Prompt Guard 2).
      5. **Adjusts trust** downward if threats are detected.
      6. Returns a complete **Percept** record.

    Parameters
    ----------
    classifier : SourceClassifier, optional
        Custom classifier instance.  A default one is created if omitted.
    detector : InjectionDetector, optional
        Custom injection detector.  A default one is created if omitted.
    sanitiser : Sanitiser, optional
        Custom sanitiser.  A default one is created if omitted.
    guard : PromptGuardDetector, optional
        Custom model-based prompt guard detector.  Takes precedence over
        ``use_prompt_guard`` if provided.
    use_prompt_guard : bool
        Whether to enable the Llama Prompt Guard 2 layer by default when
        ``guard`` is not explicitly passed.  Default True.
    guard_policy : GuardPolicy, optional
        Custom per-source threshold / fail-closed policy for the default
        ``PromptGuardDetector``.
    flag_threshold : float
        Minimum severity that causes `is_flagged = True`.  Default 0.5.
    trust_penalty_factor : float
        How much to penalise trust when threats are found.  Trust is
        multiplied by ``(1 - max_severity * factor)``.  Default 0.8.
    """

    def __init__(
        self,
        classifier: Optional[SourceClassifier] = None,
        detector: Optional[InjectionDetector] = None,
        sanitiser: Optional[Sanitiser] = None,
        guard: Optional[PromptGuardDetector] = None,
        use_prompt_guard: bool = True,
        guard_policy: Optional[GuardPolicy] = None,
        flag_threshold: float = 0.5,
        trust_penalty_factor: float = 0.8,
    ):
        self.classifier = classifier or SourceClassifier()
        self.detector = detector or InjectionDetector(flag_threshold=flag_threshold)
        self.sanitiser = sanitiser or Sanitiser()
        self.flag_threshold = flag_threshold
        self.trust_penalty_factor = trust_penalty_factor

        if guard is not None:
            self.guard: Optional[PromptGuardDetector] = guard
        elif use_prompt_guard:
            self.guard = PromptGuardDetector(policy=guard_policy)
        else:
            self.guard = None

    def warmup(self) -> None:
        """Load the Prompt Guard model now instead of waiting for first input."""
        if self.guard is not None:
            self.guard.warmup()

    # ── Main entry point ────────────────────────────────────────────────

    def perceive(
        self,
        content: str,
        source_hint: str = "user",
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> Percept:
        """Run the full perception pipeline on *content*.

        Parameters
        ----------
        content : str
            The raw input text.
        source_hint : str
            A hint about where this content came from (e.g. ``"user"``,
            ``"web"``, ``"tool_result"``).
        extra_metadata : dict, optional
            Additional metadata to attach to the Percept.

        Returns
        -------
        Percept
            A fully populated, trust-annotated percept.
        """
        # ── Step 1: Classify ────────────────────────────────────────────
        source, content_type, base_trust = self.classifier.classify(content, source_hint)

        logger.debug(
            "Classified input: source=%s, content_type=%s, base_trust=%.2f",
            source.value, content_type.value, base_trust,
        )

        # ── Step 2: Sanitise ────────────────────────────────────────────
        sanitised = self.sanitiser.sanitise(content)

        # ── Step 3: Scan for threats (rule floor + model guard) ─────────
        threat_signals = self.detector.scan(content, source_trust=base_trust)

        guard_audit: Optional[dict[str, Any]] = None
        if self.guard is not None:
            guard_signals, guard_audit = self.guard.scan(
                content=content,
                source=source,
                source_trust=base_trust,
                flag_threshold=self.flag_threshold,
            )
            threat_signals.extend(guard_signals)

        # De-duplicate by (category, evidence)
        seen: set[tuple[str, str]] = set()
        unique_signals: list[ThreatSignal] = []
        for sig in threat_signals:
            key = (sig.category, sig.evidence)
            if key not in seen:
                seen.add(key)
                unique_signals.append(sig)

        # ── Step 4: Compute final trust ─────────────────────────────────
        max_severity = max((s.severity for s in unique_signals), default=0.0)
        trust_score = base_trust * (1 - max_severity * self.trust_penalty_factor)
        trust_score = max(0.0, min(1.0, trust_score))

        # ── Step 5: Flag decision ───────────────────────────────────────
        is_flagged = self.detector.is_flagged(unique_signals)

        # ── Step 6: Build metadata ──────────────────────────────────────
        metadata: dict[str, Any] = {
            "char_count": len(content),
            "word_count": len(content.split()),
            "sanitised_char_count": len(sanitised),
            "chars_removed": len(content) - len(sanitised),
        }
        if guard_audit is not None:
            metadata["prompt_guard"] = guard_audit
        if extra_metadata:
            metadata.update(extra_metadata)

        # ── Step 7: Assemble Percept ────────────────────────────────────
        percept = Percept(
            timestamp=datetime.now(timezone.utc),
            source=source,
            content_type=content_type,
            raw_content=content,
            sanitised_content=sanitised,
            trust_score=trust_score,
            threat_signals=unique_signals,
            is_flagged=is_flagged,
            metadata=metadata,
        )

        if is_flagged:
            logger.warning(
                "⚠ Percept %s FLAGGED — %d threat(s), max_severity=%.2f, trust=%.2f",
                percept.percept_id,
                len(unique_signals),
                max_severity,
                trust_score,
            )
        else:
            logger.info(
                "✓ Percept %s clean — trust=%.2f",
                percept.percept_id,
                trust_score,
            )

        return percept

    # ── Batch helper ────────────────────────────────────────────────────

    def perceive_many(
        self,
        items: list[dict[str, Any]],
    ) -> list[Percept]:
        """Perceive a list of inputs.

        Each item in *items* should be a dict with at least ``"content"``
        and optionally ``"source_hint"`` and ``"metadata"``.
        """
        return [
            self.perceive(
                content=item["content"],
                source_hint=item.get("source_hint", "user"),
                extra_metadata=item.get("metadata"),
            )
            for item in items
        ]