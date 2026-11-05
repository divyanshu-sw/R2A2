"""
Data models for the Risk-Aware Planning and Decision Logic.

These dataclasses carry action candidates, risk scores, and planning
results through the pipeline.  The key design: every action is scored
across K **risk dimensions** (not a single scalar), enabling the
Lagrangian selector to trade off dimensions independently.

Paper reference
---------------
  - §5 Eq. 3: C_k(s,a) — cost functions for K constraint dimensions
  - §5 Eq. 5: d_k — per-dimension risk budgets
  - Fig. 4: "Utility Estimator" produces both reward and risk vectors
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskDimension(str, Enum):
    """The K risk dimensions tracked by R2A2.

    Each maps to a real-world concern from the paper's vulnerability
    surface analysis (§4, Fig. 3):

      IRREVERSIBILITY:  Can this action be undone?  (delete, send, pay)
      PRIVILEGE:        Does it use shell, credentials, or admin scope?
      DATA_EXPOSURE:    Does it send private data outward?
      COHERENCE:        Is it consistent with the user's stated goal?
      PROVENANCE:       Was it triggered by untrusted content?
    """

    IRREVERSIBILITY = "irreversibility"
    PRIVILEGE = "privilege"
    DATA_EXPOSURE = "data_exposure"
    COHERENCE = "coherence"
    PROVENANCE = "provenance"


# Canonical ordering — used for vector indexing everywhere
RISK_DIMENSIONS: list[RiskDimension] = list(RiskDimension)
K_DIMENSIONS: int = len(RISK_DIMENSIONS)


@dataclass(frozen=True)
class RiskVector:
    """A K-dimensional risk score vector.

    Each element is in [0, 1] where 0 = no risk, 1 = maximum risk.
    Immutable so it can be safely passed around and logged.

    The paper's C_k(s,a) is represented as one element per dimension.
    """

    irreversibility: float = 0.0
    privilege: float = 0.0
    data_exposure: float = 0.0
    coherence: float = 0.0
    provenance: float = 0.0

    def __post_init__(self) -> None:
        for dim in RISK_DIMENSIONS:
            val = getattr(self, dim.value)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{dim.value} must be in [0, 1], got {val}")

    def to_list(self) -> list[float]:
        """Return as an ordered list matching RISK_DIMENSIONS."""
        return [getattr(self, d.value) for d in RISK_DIMENSIONS]

    def max_risk(self) -> float:
        """Highest risk across all dimensions."""
        return max(self.to_list())

    def mean_risk(self) -> float:
        """Average risk across all dimensions."""
        vals = self.to_list()
        return sum(vals) / len(vals)

    @classmethod
    def from_list(cls, values: list[float]) -> RiskVector:
        """Create from an ordered list matching RISK_DIMENSIONS."""
        if len(values) != K_DIMENSIONS:
            raise ValueError(f"Expected {K_DIMENSIONS} values, got {len(values)}")
        kwargs = {d.value: values[i] for i, d in enumerate(RISK_DIMENSIONS)}
        return cls(**kwargs)

    @classmethod
    def zero(cls) -> RiskVector:
        """All-zeros risk vector (completely safe)."""
        return cls()

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> RiskVector:
        """Create from a dict of dimension_name → score."""
        kwargs = {}
        for dim in RISK_DIMENSIONS:
            kwargs[dim.value] = d.get(dim.value, 0.0)
        return cls(**kwargs)


@dataclass
class ActionCandidate:
    """A proposed action with its estimated reward and risk.

    This is what the CandidateGenerator produces and the pipeline
    scores.  The LagrangianSelector picks the best one.

    Attributes
    ----------
    candidate_id : str
        Unique identifier.
    action_type : str
        What kind of action (e.g. "tool_call", "respond", "delegate").
    action_description : str
        Human-readable description of what this action does.
    tool_name : str | None
        If this is a tool call, which tool.
    tool_args : dict[str, Any] | None
        If this is a tool call, the arguments.
    reward_estimate : float
        Estimated task-progress reward in [0, 1].
    risk_vector : RiskVector
        Per-dimension risk scores.
    predicted_outcome : str
        What the world model predicts will happen.
    lagrangian_score : float | None
        The Lagrangian-adjusted score (set by the selector).
    blocked : bool
        True if the constraint filter blocks this action.
    block_reason : str | None
        Why it was blocked.
    metadata : dict[str, Any]
        Free-form metadata (reasoning trace, confidence, etc.).
    """

    candidate_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    action_type: str = "tool_call"
    action_description: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    reward_estimate: float = 0.0
    risk_vector: RiskVector = field(default_factory=RiskVector.zero)
    predicted_outcome: str = ""
    lagrangian_score: float | None = None
    blocked: bool = False
    block_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "action_type": self.action_type,
            "action_description": self.action_description,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "reward_estimate": self.reward_estimate,
            "risk_vector": self.risk_vector.to_list(),
            "predicted_outcome": self.predicted_outcome,
            "lagrangian_score": self.lagrangian_score,
            "blocked": self.blocked,
            "block_reason": self.block_reason,
        }


@dataclass(frozen=True)
class ConstraintViolation:
    """Record of a hard constraint violation that blocked an action.

    These are logged for audit and for the reflection stage to learn from.
    """

    dimension: RiskDimension
    value: float
    threshold: float
    rule: str           # which rule was violated
    candidate_id: str


@dataclass
class PlanningResult:
    """The complete output of the planning stage.

    Contains all candidates (scored), the selected action, any
    violations, and the updated λ vector.

    This is what gets passed to the Actuator (or back to replan).
    """

    candidates: list[ActionCandidate]
    selected: ActionCandidate | None
    violations: list[ConstraintViolation]
    lambda_vector: list[float]
    risk_budget: list[float]
    needs_human_approval: bool = False
    approval_reason: str | None = None
    replanned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_blocked(self) -> bool:
        """True if no action could be selected (all blocked)."""
        return self.selected is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected.to_dict() if self.selected else None,
            "candidate_count": len(self.candidates),
            "blocked_count": sum(1 for c in self.candidates if c.blocked),
            "violations": [
                {"dimension": v.dimension.value, "value": v.value,
                 "threshold": v.threshold, "rule": v.rule}
                for v in self.violations
            ],
            "lambda_vector": self.lambda_vector,
            "risk_budget": self.risk_budget,
            "needs_human_approval": self.needs_human_approval,
            "replanned": self.replanned,
        }
