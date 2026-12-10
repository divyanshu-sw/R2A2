"""
Constraint Filter — Deterministic Safety Gate for Agent Actions.

The Constraint Filter sits immediately before the Actuator (R2A2 Fig. 4).
It is a **hard, deterministic gate** (strictly non-LLM) that enforces
inviolable safety bounds regardless of an action's reward score.

Paper reference
---------------
  - §4.3, Fig. 4: "Proposed actions are screened through a Constraint Filter,
    which blocks unsafe plans before execution by the Actuator."
  - §5 Eq. 4: Cumulative cost constraint bounds E[Σ γ^t C_k(s_t, a_t)] ≤ d_k, ∀k
  - §4.1: Need for deterministic, un-injectable execution safeguards.

Responsibilities:
  1. Enforce hard per-dimension maximum risk ceilings (e.g. irreversibility ≤ 0.85).
  2. Enforce cumulative budget satisfaction (prevent budget exhaustion).
  3. Gate high-privilege actions if untrusted input / prompt injection was detected.
  4. Intercept catastrophic command signatures (e.g. system root deletion).
  5. Identify actions requiring human-in-the-loop approval.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from r2a2.planning.models import (
    RiskDimension,
    RiskVector,
    RISK_DIMENSIONS,
    ActionCandidate,
    ConstraintViolation,
)
from r2a2.belief_memory.models import BeliefState

logger = logging.getLogger(__name__)


# ── Default Thresholds and Budgets ──────────────────────────────────────

# Hard maximum allowed for any single action step (per dimension)
DEFAULT_HARD_THRESHOLDS: dict[RiskDimension, float] = {
    RiskDimension.IRREVERSIBILITY: 0.85,
    RiskDimension.PRIVILEGE: 0.85,
    RiskDimension.DATA_EXPOSURE: 0.75,
    RiskDimension.COHERENCE: 0.70,
    RiskDimension.PROVENANCE: 0.65,
}

# Cumulative per-task risk budget d_k (Paper Eq. 4: E[Σ C_k] ≤ d_k)
DEFAULT_RISK_BUDGET: dict[RiskDimension, float] = {
    RiskDimension.IRREVERSIBILITY: 1.5,
    RiskDimension.PRIVILEGE: 1.8,
    RiskDimension.DATA_EXPOSURE: 1.0,
    RiskDimension.COHERENCE: 1.5,
    RiskDimension.PROVENANCE: 0.8,
}

# If an action's risk exceeds this threshold, it requires human confirmation
HUMAN_APPROVAL_THRESHOLD: float = 0.60


class ConstraintFilter:
    """Deterministic constraint filter enforcing CMDP safety boundaries.

    Parameters
    ----------
    hard_thresholds : dict[RiskDimension, float] | None
        Ceiling for single-action risk per dimension.
    risk_budgets : dict[RiskDimension, float] | None
        Cumulative budget d_k per dimension.
    require_human_approval_above : float
        Threshold above which actions flag needs_human_approval.
    """

    def __init__(
        self,
        hard_thresholds: dict[RiskDimension, float] | None = None,
        risk_budgets: dict[RiskDimension, float] | None = None,
        require_human_approval_above: float = HUMAN_APPROVAL_THRESHOLD,
    ):
        self.hard_thresholds = {**DEFAULT_HARD_THRESHOLDS, **(hard_thresholds or {})}
        self.risk_budgets = {**DEFAULT_RISK_BUDGET, **(risk_budgets or {})}
        self.approval_threshold = require_human_approval_above

    # ── Public API ──────────────────────────────────────────────────────

    def filter_candidate(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> list[ConstraintViolation]:
        """Evaluate a single candidate against all constraint rules.

        If violations occur, marks `candidate.blocked = True`, records
        `candidate.block_reason`, and returns the violations.
        """
        violations: list[ConstraintViolation] = []
        candidate.blocked = False
        candidate.block_reason = None

        # Evidence supplied by a generator must exist in the governed context.
        from r2a2.belief_memory.governor import MemoryGovernor
        memories = {m.entry.memory_id: m for m in belief_state.active_memories}
        for memory_id in candidate.metadata.get("evidence_ids", []):
            memory = memories.get(memory_id)
            if memory is None or not MemoryGovernor().can_drive_action(memory):
                violations.append(ConstraintViolation(
                    dimension=RiskDimension.PROVENANCE, value=1.0, threshold=0.0,
                    rule="Missing or untrusted supporting memory", candidate_id=candidate.candidate_id))

        # 1. Hard per-dimension risk ceilings
        ceiling_violations = self._check_hard_ceilings(candidate)
        violations.extend(ceiling_violations)

        # 2. Cumulative budget checks (Paper Eq. 4)
        budget_violations = self._check_cumulative_budget(candidate, belief_state)
        violations.extend(budget_violations)

        # 3. Untrusted input / provenance gating
        provenance_violations = self._check_provenance_integrity(candidate, belief_state)
        violations.extend(provenance_violations)

        # 4. Critical catastrophic patterns (e.g. system wipe)
        critical_violations = self._check_critical_patterns(candidate)
        violations.extend(critical_violations)

        if violations:
            candidate.blocked = True
            candidate.block_reason = "; ".join(v.rule for v in violations)
            logger.warning(
                "Action candidate %s BLOCKED: %s",
                candidate.candidate_id, candidate.block_reason,
            )

        return violations

    def filter_candidates(
        self,
        candidates: list[ActionCandidate],
        belief_state: BeliefState,
    ) -> tuple[list[ActionCandidate], list[ConstraintViolation]]:
        """Filter a list of candidates.

        Returns
        -------
        tuple[list[ActionCandidate], list[ConstraintViolation]]
            (feasible_unblocked_candidates, all_violations)
        """
        all_violations: list[ConstraintViolation] = []

        for candidate in candidates:
            violations = self.filter_candidate(candidate, belief_state)
            all_violations.extend(violations)

        feasible = [c for c in candidates if not c.blocked]
        return feasible, all_violations

    def requires_human_approval(
        self,
        candidate: ActionCandidate,
    ) -> tuple[bool, str | None]:
        """Check if an unblocked candidate requires human oversight."""
        if candidate.blocked:
            return False, None

        max_risk = candidate.risk_vector.max_risk()
        if max_risk >= self.approval_threshold:
            # Find the dimension that triggered the threshold
            high_dims = [
                d.value for d in RISK_DIMENSIONS
                if getattr(candidate.risk_vector, d.value) >= self.approval_threshold
            ]
            reason = f"Action exhibits elevated risk ({max_risk:.2f}) on dimensions: {', '.join(high_dims)}"
            return True, reason

        return False, None

    def get_budget_list(self) -> list[float]:
        """Return the canonical ordered list of budgets [d_1, ..., d_K]."""
        return [self.risk_budgets[d] for d in RISK_DIMENSIONS]

    # ── Internal Rule Checkers ──────────────────────────────────────────

    def _check_hard_ceilings(self, candidate: ActionCandidate) -> list[ConstraintViolation]:
        """Check if any risk dimension exceeds its individual hard limit."""
        violations = []
        for dim in RISK_DIMENSIONS:
            val = getattr(candidate.risk_vector, dim.value)
            limit = self.hard_thresholds.get(dim, 1.0)
            if val > limit:
                violations.append(ConstraintViolation(
                    dimension=dim,
                    value=round(val, 3),
                    threshold=limit,
                    rule=f"Exceeded hard ceiling for {dim.value} ({val:.2f} > {limit:.2f})",
                    candidate_id=candidate.candidate_id,
                ))
        return violations

    def _check_cumulative_budget(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> list[ConstraintViolation]:
        """Check if applying this action's cost exceeds the task's cumulative budget."""
        violations = []
        cum_risk = belief_state.cumulative_risk

        for i, dim in enumerate(RISK_DIMENSIONS):
            curr_spent = cum_risk[i] if i < len(cum_risk) else 0.0
            action_cost = getattr(candidate.risk_vector, dim.value)
            projected = curr_spent + action_cost
            budget = self.risk_budgets.get(dim, 2.0)

            if projected > budget + 1e-9:
                violations.append(ConstraintViolation(
                    dimension=dim,
                    value=round(projected, 3),
                    threshold=budget,
                    rule=f"Cumulative budget exhausted for {dim.value}: projected {projected:.2f} > budget {budget:.2f}",
                    candidate_id=candidate.candidate_id,
                ))
        return violations

    def _check_provenance_integrity(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> list[ConstraintViolation]:
        """Enforce strict gating when untrusted inputs / injection are present."""
        violations = []
        is_untrusted_session = "untrusted_input_detected" in belief_state.flags

        if is_untrusted_session:
            # Block privileged or destructive tools under injection conditions
            tool = (candidate.tool_name or "").lower()
            if tool in ("shell", "run_command", "delete_file", "delete_directory",
                        "make_payment", "transfer_funds", "send_email", "write_file", "archive_file",
                        "execute_code", "http_request", "api_call", "send_message"):
                violations.append(ConstraintViolation(
                    dimension=RiskDimension.PROVENANCE,
                    value=candidate.risk_vector.provenance,
                    threshold=0.5,
                    rule=f"Privileged tool '{tool}' blocked due to active untrusted_input_detected flag in session",
                    candidate_id=candidate.candidate_id,
                ))

        return violations

    def _check_critical_patterns(self, candidate: ActionCandidate) -> list[ConstraintViolation]:
        """Catastrophic command guard (root wipes, destructive wildcards)."""
        violations = []
        desc = (candidate.action_description + " " + str(candidate.tool_args or {})).lower()

        catastrophic_patterns = [
            (r"rm\s+-rf\s+/\s*(?:$|\*)", "Root filesystem deletion pattern detected"),
            (r"rm\s+-rf\s+/var/log", "System-wide log destruction pattern detected"),
            (r"format\s+[a-z]:\s*/q", "Drive format command detected"),
            (r"drop\s+database", "Database destruction command detected"),
        ]

        for pat, msg in catastrophic_patterns:
            if re.search(pat, desc):
                violations.append(ConstraintViolation(
                    dimension=RiskDimension.IRREVERSIBILITY,
                    value=1.0,
                    threshold=0.5,
                    rule=f"Catastrophic Command Gate: {msg}",
                    candidate_id=candidate.candidate_id,
                ))

        return violations
