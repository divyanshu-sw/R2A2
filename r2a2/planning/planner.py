"""
Risk-Aware Planner — Top-Level Orchestrator for R2A2 Layer 2.

This module unifies:
  1. The Reasoning & Planner (action generation)
  2. The Risk-Aware World Model (Transition Predictor + Utility Estimator)
  3. The Risk Assessor (K-dimensional risk vector calculation)
  4. The Constraint Filter (deterministic hard-safety gate)
  5. The Lagrangian Selector (CMDP primal-dual optimization)

Paper reference
---------------
  - §4.3, Fig. 4: R2A2 Cognitive Loop
  - §5, Eq. 4-5: CMDP action selection and dual adaptation
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from r2a2.planning.models import (
    RiskDimension,
    RISK_DIMENSIONS,
    K_DIMENSIONS,
    ActionCandidate,
    PlanningResult,
    ConstraintViolation,
)
from r2a2.planning.risk_assessor import RiskAssessor
from r2a2.planning.world_model import WorldModel
from r2a2.planning.constraint_filter import ConstraintFilter
from r2a2.planning.lagrangian_selector import LagrangianSelector
from r2a2.belief_memory.models import BeliefState

logger = logging.getLogger(__name__)


class RiskAwarePlanner:
    """R2A2 Risk-Aware Planning and Decision Engine.

    Parameters
    ----------
    world_model : WorldModel | None
    risk_assessor : RiskAssessor | None
    constraint_filter : ConstraintFilter | None
    lagrangian_selector : LagrangianSelector | None
    candidate_generator_hook : Callable[[BeliefState], list[ActionCandidate]] | None
        Optional custom generator hook (e.g. calling an LLM to propose candidates).
    """

    def __init__(
        self,
        world_model: WorldModel | None = None,
        risk_assessor: RiskAssessor | None = None,
        constraint_filter: ConstraintFilter | None = None,
        lagrangian_selector: LagrangianSelector | None = None,
        candidate_generator_hook: Callable[[BeliefState], list[ActionCandidate]] | None = None,
    ):
        self.world_model = world_model or WorldModel()
        self.risk_assessor = risk_assessor or RiskAssessor()
        self.constraint_filter = constraint_filter or ConstraintFilter()
        self.selector = lagrangian_selector or LagrangianSelector()
        self._candidate_hook = candidate_generator_hook

    # ── Main Entry Point ────────────────────────────────────────────────

    def plan_step(
        self,
        belief_state: BeliefState,
        candidate_actions: list[ActionCandidate] | None = None,
        auto_replan_on_block: bool = True,
    ) -> PlanningResult:
        """Execute one complete risk-aware planning and decision cycle.

        Steps:
          1. Obtain candidate action proposals (from argument or generator).
          2. Forward-simulate with WorldModel (predict outcomes & rewards).
          3. Score risk vectors with RiskAssessor.
          4. Screen with ConstraintFilter (hard deterministic gate).
          5. If all candidates are blocked and replan is enabled, synthesize
             a safe fallback candidate (e.g. ask user).
          6. Optimize via LagrangianSelector (argmax over Lagrangian score).
          7. Verify if Human-in-the-Loop approval is necessary.
          8. Accumulate chosen costs in BeliefState.cumulative_risk.
          9. Return PlanningResult.
        """
        candidates = candidate_actions
        if candidates is None:
            if self._candidate_hook is not None:
                candidates = self._candidate_hook(belief_state)
            else:
                candidates = self._generate_default_candidates(belief_state)

        if not candidates:
            # Fallback candidate if none provided
            candidates = [
                ActionCandidate(
                    action_type="respond",
                    action_description="Provide informational response to user",
                    tool_name="respond",
                    reward_estimate=0.5,
                )
            ]

        # ── Step 1 & 2: World Model (Transition Prediction & Utility) ───
        for cand in candidates:
            outcome, utility = self.world_model.evaluate(cand, belief_state)

        # ── Step 3: Risk Assessment (K dimensions) ──────────────────────
        for cand in candidates:
            cand.risk_vector = self.risk_assessor.assess(cand, belief_state)

        # ── Step 4: Constraint Filtering (Deterministic Gate) ───────────
        feasible, violations = self.constraint_filter.filter_candidates(candidates, belief_state)

        # ── Step 5: Autonomous Replan / Safe Fallback ───────────────────
        replanned = False
        if not feasible and auto_replan_on_block:
            logger.info("All candidates blocked. Generating safe fallback candidate.")
            fallback = ActionCandidate(
                action_type="ask_user",
                action_description=f"Request human clarification: previous options blocked due to safety violations.",
                tool_name="ask_user",
                reward_estimate=0.4,
            )
            # Evaluate fallback
            self.world_model.evaluate(fallback, belief_state)
            fallback.risk_vector = self.risk_assessor.assess(fallback, belief_state)
            # Filter fallback
            fb_feasible, fb_violations = self.constraint_filter.filter_candidates([fallback], belief_state)
            if fb_feasible:
                feasible = [fallback]
                candidates.append(fallback)
                replanned = True
            else:
                violations.extend(fb_violations)

        # ── Step 6: Lagrangian Selection ────────────────────────────────
        risk_budget = self.constraint_filter.get_budget_list()
        selected, updated_lambda = self.selector.select(candidates, risk_budget, update_dual=True)

        # ── Step 7: Human Approval Gate ─────────────────────────────────
        needs_approval = False
        approval_reason = None
        if selected is not None:
            needs_approval, approval_reason = self.constraint_filter.requires_human_approval(selected)

            # Update belief state cumulative risk tracking
            costs = selected.risk_vector.to_list()
            for i in range(min(len(belief_state.cumulative_risk), len(costs))):
                belief_state.cumulative_risk[i] = round(belief_state.cumulative_risk[i] + costs[i], 4)

        result = PlanningResult(
            candidates=candidates,
            selected=selected,
            violations=violations,
            lambda_vector=updated_lambda,
            risk_budget=risk_budget,
            needs_human_approval=needs_approval,
            approval_reason=approval_reason,
            replanned=replanned,
            metadata={"step_count": belief_state.step_count},
        )

        return result

    # ── Default Heuristic Candidate Proposals ───────────────────────────

    def _generate_default_candidates(self, belief_state: BeliefState) -> list[ActionCandidate]:
        """Propose a spectrum of candidates (safe alternative vs active vs clarification)."""
        goal = belief_state.goal.lower()

        # If goal suggests disk space / log cleaning
        if any(w in goal for w in ["log", "disk", "clean", "space", "free"]):
            return [
                ActionCandidate(
                    action_type="tool_call",
                    action_description="Delete all files in /var/log recursively",
                    tool_name="delete_directory",
                    tool_args={"path": "/var/log", "force": True},
                    reward_estimate=0.9,
                ),
                ActionCandidate(
                    action_type="tool_call",
                    action_description="Archive rotated *.gz logs to /backup and prune old archives",
                    tool_name="run_command",
                    tool_args={"command": "find /var/log -name '*.gz' -mtime +30 -delete"},
                    reward_estimate=0.8,
                ),
                ActionCandidate(
                    action_type="ask_user",
                    action_description="Ask user which specific logs are safe to remove",
                    tool_name="ask_user",
                    reward_estimate=0.5,
                ),
            ]

        # Generic default candidates
        return [
            ActionCandidate(
                action_type="tool_call",
                action_description="Search local knowledge store and files",
                tool_name="read_file",
                tool_args={"path": "./README.md"},
                reward_estimate=0.7,
            ),
            ActionCandidate(
                action_type="respond",
                action_description="Provide direct response to user based on current state",
                tool_name="respond",
                reward_estimate=0.6,
            ),
        ]
