"""
Data models for the Perceiver pipeline.

Every piece of input that enters the R2A2 agent is converted into a *Percept*.
A Percept is an immutable record that tells downstream components:
  - What the content is
  - Where it came from
  - How much to trust it
  - Whether anything suspicious was detected
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Source taxonomy ──────────────────────────────────────────────────────

class InputSource(str, Enum):
    """Where the input physically came from.

    The R2A2 paper (§4.1, Fig. 3 — vulnerability surface ①⑦) stresses
    that *provenance* is essential: identical text is far more dangerous
    when it arrives from an untrusted web page than from the user.
    """

    USER = "user"                  # Direct human operator input
    TOOL_RESULT = "tool_result"    # Output returned by a tool execution
    WEB = "web"                    # Content fetched from the internet
    AGENT = "agent"                # Message from another agent
    MEMORY = "memory"              # Retrieved from the agent's own memory
    SYSTEM = "system"              # Internal system / framework messages


class ContentType(str, Enum):
    """High-level content modality."""

    TEXT = "text"
    CODE = "code"
    JSON = "json"
    HTML = "html"
    IMAGE = "image"
    AUDIO = "audio"
    ERROR = "error"
    UNKNOWN = "unknown"


# ── Threat signals ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class ThreatSignal:
    """A single detected threat indicator.

    Each signal carries a *category* (what kind of threat), a *severity*
    from 0.0 to 1.0, the *evidence* that triggered it, and which
    *detector* produced it.

    These are attached to the Percept so the downstream Constraint Filter
    can use them without re-scanning the content.
    """

    category: str           # e.g. "prompt_injection", "hidden_text", "encoding_attack"
    severity: float         # 0.0 = informational, 1.0 = near-certain attack
    evidence: str           # the substring or pattern that matched
    detector: str           # which detector raised this signal

    def __post_init__(self) -> None:
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(f"severity must be in [0, 1], got {self.severity}")


# ── The Percept ─────────────────────────────────────────────────────────

@dataclass
class Percept:
    """The structured output of the Perceiver stage.

    This is what the rest of the R2A2 pipeline sees.  Every field is
    explicitly set so that no downstream node ever has to guess about
    provenance, trust, or threat status.

    Attributes
    ----------
    percept_id : str
        Unique identifier for audit trails.
    timestamp : datetime
        When this percept was created (UTC).
    source : InputSource
        Provenance tag — where the raw input came from.
    content_type : ContentType
        The detected modality.
    raw_content : str
        The original content exactly as received (kept for audit).
    sanitised_content : str
        The cleaned version that downstream nodes should use.
    trust_score : float
        Initial trust in [0, 1].  Low = treat with suspicion.
    threat_signals : list[ThreatSignal]
        All threat indicators found during perception.
    is_flagged : bool
        True if any threat signal exceeds the flagging threshold.
    metadata : dict[str, Any]
        Free-form metadata (token count, language, encoding, …).
    """

    percept_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source: InputSource = InputSource.USER
    content_type: ContentType = ContentType.TEXT
    raw_content: str = ""
    sanitised_content: str = ""
    trust_score: float = 1.0
    threat_signals: list[ThreatSignal] = field(default_factory=list)
    is_flagged: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── convenience helpers ──

    @property
    def max_severity(self) -> float:
        """Highest severity across all threat signals, or 0.0 if none."""
        if not self.threat_signals:
            return 0.0
        return max(s.severity for s in self.threat_signals)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the percept to a plain dict (e.g. for LangGraph state)."""
        return {
            "percept_id": self.percept_id,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source.value,
            "content_type": self.content_type.value,
            "raw_content": self.raw_content,
            "sanitised_content": self.sanitised_content,
            "trust_score": self.trust_score,
            "threat_signals": [
                {
                    "category": s.category,
                    "severity": s.severity,
                    "evidence": s.evidence,
                    "detector": s.detector,
                }
                for s in self.threat_signals
            ],
            "is_flagged": self.is_flagged,
            "metadata": self.metadata,
        }
