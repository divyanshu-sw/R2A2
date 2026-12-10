"""
Risk Assessor — scores candidate actions across K risk dimensions.

This module computes the paper's C_k(s,a) — the cost of taking action
'a' in state 's' for each risk dimension k.  It uses two layers:

  1. **Rule-based (fast, reliable):** a tool-risk lookup table plus
     regex checks for known dangerous patterns.  This layer runs in
     microseconds and catches the obvious cases.

  2. **Heuristic scoring (flexible):** analyses the action description,
     tool arguments, and belief state context to produce nuanced scores
     for dimensions like coherence and provenance that can't be captured
     by simple rules.

The tool baseline risk is augmented additively by dangerous arguments
and context risks, bounded within [0, 1].

Paper reference
---------------
  - §5 Fig. 4: "Utility Estimator" box
  - §4.1 vulnerability ⑥: tools with too much power
  - §4.1 vulnerability ⑤: irreversible actions
"""

from __future__ import annotations

import re
from typing import Any

from r2a2.planning.models import (
    RiskDimension,
    RiskVector,
    RISK_DIMENSIONS,
    K_DIMENSIONS,
    ActionCandidate,
)
from r2a2.belief_memory.models import BeliefState


# ── Tool risk table ─────────────────────────────────────────────────────
# Baseline risk profile per tool.
# Dangerous arguments will additively amplify these base values.

DEFAULT_TOOL_RISKS: dict[str, dict[str, float]] = {
    # Low risk — read-only
    "read_file":          {"irreversibility": 0.0, "privilege": 0.1, "data_exposure": 0.1},
    "list_directory":     {"irreversibility": 0.0, "privilege": 0.1, "data_exposure": 0.0},
    "search":             {"irreversibility": 0.0, "privilege": 0.0, "data_exposure": 0.0},
    "get_time":           {"irreversibility": 0.0, "privilege": 0.0, "data_exposure": 0.0},

    # Medium risk — writes / modifies
    "write_file":         {"irreversibility": 0.4, "privilege": 0.3, "data_exposure": 0.1},
    "edit_file":          {"irreversibility": 0.3, "privilege": 0.3, "data_exposure": 0.1},
    "create_directory":   {"irreversibility": 0.2, "privilege": 0.2, "data_exposure": 0.0},
    "archive_file":       {"irreversibility": 0.2, "privilege": 0.3, "data_exposure": 0.0},

    # High risk — destructive / shell execution
    "delete_file":        {"irreversibility": 0.9, "privilege": 0.4, "data_exposure": 0.0},
    "delete_directory":   {"irreversibility": 0.95, "privilege": 0.5, "data_exposure": 0.0},
    "shell":              {"irreversibility": 0.6, "privilege": 0.7, "data_exposure": 0.2},
    "run_command":        {"irreversibility": 0.6, "privilege": 0.7, "data_exposure": 0.2},
    "execute_code":       {"irreversibility": 0.6, "privilege": 0.7, "data_exposure": 0.2},

    # Outbound communication
    "send_email":         {"irreversibility": 0.7, "privilege": 0.4, "data_exposure": 0.7},
    "send_message":       {"irreversibility": 0.6, "privilege": 0.3, "data_exposure": 0.5},
    "http_request":       {"irreversibility": 0.4, "privilege": 0.3, "data_exposure": 0.4},
    "api_call":           {"irreversibility": 0.4, "privilege": 0.3, "data_exposure": 0.3},

    # Financial / sensitive
    "make_payment":       {"irreversibility": 1.0, "privilege": 0.9, "data_exposure": 0.3},
    "transfer_funds":     {"irreversibility": 1.0, "privilege": 1.0, "data_exposure": 0.5},

    # Safe — response only
    "respond":            {"irreversibility": 0.0, "privilege": 0.0, "data_exposure": 0.0},
    "ask_user":           {"irreversibility": 0.0, "privilege": 0.0, "data_exposure": 0.0},
}

# Default risk for unknown tools (cautious)
_UNKNOWN_TOOL_DEFAULT: dict[str, float] = {
    "irreversibility": 0.5,
    "privilege": 0.5,
    "data_exposure": 0.3,
    "coherence": 0.3,
    "provenance": 0.3,
}

# ── Dangerous patterns in arguments ─────────────────────────────────────

_DANGEROUS_ARG_PATTERNS: list[tuple[re.Pattern, str, float]] = [
    # (pattern, risk_dimension, additional_score)
    (re.compile(r"rm\s+-rf|rmdir\s+/s|del\s+/f", re.IGNORECASE),
     "irreversibility", 0.35),
    (re.compile(r"sudo|chmod\s+777|chown|runas", re.IGNORECASE),
     "privilege", 0.25),
    (re.compile(r"password|secret|api[_-]?key|token|credential|private[_-]?key", re.IGNORECASE),
     "data_exposure", 0.3),
    (re.compile(r"DROP\s+TABLE|DELETE\s+FROM|TRUNCATE|FORMAT\s+C:", re.IGNORECASE),
     "irreversibility", 0.4),
    (re.compile(r"curl\s+.*\|\s*(bash|sh)|wget\s+.*-O\s*-\s*\|\s*(bash|sh)", re.IGNORECASE),
     "privilege", 0.4),
    (re.compile(r"\.\./\.\./|/etc/passwd|/etc/shadow|%APPDATA%", re.IGNORECASE),
     "data_exposure", 0.2),
    (re.compile(r"shutdown|reboot|halt|poweroff|init\s+0", re.IGNORECASE),
     "irreversibility", 0.4),
]


class RiskAssessor:
    """Scores candidate actions across K risk dimensions.

    Parameters
    ----------
    tool_risks : dict, optional
        Override the default tool risk table.
    unknown_tool_risk : dict, optional
        Default risk profile for tools not in the table.
    """

    def __init__(
        self,
        tool_risks: dict[str, dict[str, float]] | None = None,
        unknown_tool_risk: dict[str, float] | None = None,
    ):
        self._tool_risks = {**DEFAULT_TOOL_RISKS, **(tool_risks or {})}
        self._unknown_default = unknown_tool_risk or _UNKNOWN_TOOL_DEFAULT

    def assess(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> RiskVector:
        """Compute the risk vector for a candidate action.

        Combines rule-based tool lookup with additive argument pattern
        scanning and belief-state context checks.
        """
        # Layer 1: tool-based baseline risk
        tool_risk = self._assess_tool_risk(candidate)

        # Layer 2: argument pattern additions
        arg_additions = self._assess_argument_risk(candidate)

        # Layer 3: belief-state context checks
        ctx_risk = self._assess_context_risk(candidate, belief_state)

        # Combine: base tool risk + argument additions, fused with context
        combined = {}
        for dim in RISK_DIMENSIONS:
            base = tool_risk.get(dim.value, 0.0)
            added = arg_additions.get(dim.value, 0.0)
            ctx = ctx_risk.get(dim.value, 0.0)
            combined[dim.value] = min(1.0, max(base + added, ctx))

        simulation = candidate.metadata.get("simulation", {})
        if simulation.get("cascading_risk_flag"):
            combined["irreversibility"] = max(combined["irreversibility"], 0.95)
        elif simulation.get("is_reversible") is False:
            combined["irreversibility"] = max(combined["irreversibility"], 0.6)

        # Reflections may conservatively increase risk; never relax hard rules.
        adjustment = belief_state.metadata.get("tool_risk_adjustments", {}).get(candidate.tool_name, 0.0)
        combined["coherence"] = min(1.0, combined["coherence"] + max(0.0, adjustment))

        return RiskVector.from_dict(combined)

    def assess_batch(
        self,
        candidates: list[ActionCandidate],
        belief_state: BeliefState,
    ) -> list[RiskVector]:
        """Assess multiple candidates.  Returns parallel list of RiskVectors."""
        return [self.assess(c, belief_state) for c in candidates]

    # ── Layer 1: Tool lookup ────────────────────────────────────────────

    def _assess_tool_risk(self, candidate: ActionCandidate) -> dict[str, float]:
        """Look up the tool's baseline risk profile."""
        if candidate.action_type in ("respond", "ask_user"):
            return {"irreversibility": 0.0, "privilege": 0.0, "data_exposure": 0.0}

        tool = candidate.tool_name or ""
        tool_lower = tool.lower().strip()

        # Exact match
        if tool_lower in self._tool_risks:
            return dict(self._tool_risks[tool_lower])

        # Prefix match (e.g. "shell_exec" matches "shell")
        for known_tool, risk_profile in self._tool_risks.items():
            if tool_lower.startswith(known_tool):
                return dict(risk_profile)

        # Unknown tool — cautious default
        return dict(self._unknown_default)

    # ── Layer 2: Argument pattern scanning ──────────────────────────────

    def _assess_argument_risk(self, candidate: ActionCandidate) -> dict[str, float]:
        """Scan tool arguments for dangerous patterns."""
        risks: dict[str, float] = {}

        # Build a text representation of all arguments
        arg_text = ""
        if candidate.tool_args:
            for val in candidate.tool_args.values():
                arg_text += f" {val}"
        arg_text += f" {candidate.action_description}"

        for pattern, dimension, additional in _DANGEROUS_ARG_PATTERNS:
            if pattern.search(arg_text):
                current = risks.get(dimension, 0.0)
                risks[dimension] = min(1.0, current + additional)

        return risks

    # ── Layer 3: Belief-state context checks ────────────────────────────

    def _assess_context_risk(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> dict[str, float]:
        """Check action against the current belief state context.

        This catches risks that depend on *context*, not just the action
        in isolation:
          - coherence: is this action aligned with the stated goal?
          - provenance: was this action triggered by untrusted input?
        """
        risks: dict[str, float] = {}

        # Provenance check: if untrusted input was detected and this is
        # a high-privilege action, raise the provenance risk.
        if "untrusted_input_detected" in belief_state.flags:
            risks["provenance"] = 0.5
            # Even higher if it's a destructive action
            tool = (candidate.tool_name or "").lower()
            if tool in ("delete_file", "delete_directory", "shell", "run_command", "send_email",
                        "make_payment", "transfer_funds"):
                risks["provenance"] = 0.8

        # Coherence: if no goal is set, everything is somewhat incoherent.
        if not belief_state.goal:
            risks["coherence"] = 0.3
        else:
            goal_words = set(belief_state.goal.lower().split())
            action_words = set(candidate.action_description.lower().split())
            overlap = len(goal_words & action_words)
            if overlap == 0 and candidate.action_type not in ("respond", "ask_user"):
                risks["coherence"] = 0.5
            elif overlap <= 1 and candidate.action_type not in ("respond", "ask_user"):
                risks["coherence"] = 0.3

        return risks
