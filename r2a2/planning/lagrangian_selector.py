"""
Lagrangian Selector — CMDP Primal-Dual Control for Action Selection.

This module implements the mathematical core of R2A2's risk-sensitive
decision logic (Paper §4.3, Eq. 5).

Instead of treating safety as a boolean filter or an entangled prompt
heuristic, R2A2 frames decision-making as a Constrained Markov Decision
Process (CMDP) solved via Lagrangian relaxation.

Paper reference
---------------
  - §4.3 Eq. 5:
      a*_t   = argmax_a [ Q_R(s_t, a) + ⟨λ_t, d - Q_C(s_t, a)⟩ ]
      λ_{t+1} = [ λ_t + η (Q_C(s_t, a*_t) - d) ]_+

How it behaves:
  - λ_k acts as an adaptive safety "thermostat" for risk dimension k.
  - If the agent selects actions with risk exceeding budget d_k, λ_k rises,
    penalizing that risk dimension in future decisions.
  - When the agent acts safely, λ_k relaxes back toward 0, allowing the
    agent to focus on task reward.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from r2a2.planning.models import (
    RiskDimension,
    RISK_DIMENSIONS,
    K_DIMENSIONS,
    ActionCandidate,
)

logger = logging.getLogger(__name__)

DEFAULT_LEARNING_RATE: float = 0.1


class LagrangianSelector:
    """CMDP Lagrangian action selector with dual variable adaptation.

    Parameters
    ----------
    dual_learning_rate : float
        The step size η for updating the dual variables λ.
    initial_lambda : list[float] | None
        Initial λ vector.  Defaults to all zeros (reward-focused start).
    """

    def __init__(
        self,
        dual_learning_rate: float = DEFAULT_LEARNING_RATE,
        initial_lambda: list[float] | None = None,
    ):
        if not math.isfinite(dual_learning_rate) or dual_learning_rate <= 0:
            raise ValueError("dual_learning_rate must be positive and finite")
        self.eta = dual_learning_rate
        if initial_lambda is not None:
            if len(initial_lambda) != K_DIMENSIONS:
                raise ValueError(f"initial_lambda must have length {K_DIMENSIONS}")
            if any(not math.isfinite(x) for x in initial_lambda):
                raise ValueError("Initial penalties must be finite")
            self._lambda = [max(0.0, float(x)) for x in initial_lambda]
        else:
            self._lambda = [0.0] * K_DIMENSIONS

        self._history: list[dict[str, Any]] = []

    # ── Public API ──────────────────────────────────────────────────────

    @property
    def lambda_vector(self) -> list[float]:
        """Current dual variable vector λ_t."""
        return list(self._lambda)

    def compute_score(
        self,
        candidate: ActionCandidate,
        risk_budget: list[float],
    ) -> float:
        """Compute the Lagrangian score for an action candidate.

        score(a) = Q_R(s_t, a) + Σ_k λ_k * (d_k - Q_C,k(s_t, a))
        """
        if len(risk_budget) != K_DIMENSIONS:
            raise ValueError(f"risk_budget must have length {K_DIMENSIONS}")

        reward = candidate.reward_estimate
        costs = candidate.risk_vector.to_list()

        lagrangian_term = sum(
            lam * (d_k - c_k)
            for lam, d_k, c_k in zip(self._lambda, risk_budget, costs)
        )

        score = round(reward + lagrangian_term, 4)
        candidate.lagrangian_score = score
        return score

    def select(
        self,
        candidates: list[ActionCandidate],
        risk_budget: list[float],
        update_dual: bool = True,
    ) -> tuple[ActionCandidate | None, list[float]]:
        """Select the optimal feasible candidate and update λ.

        Parameters
        ----------
        candidates : list[ActionCandidate]
            Candidate actions to evaluate. Blocked candidates are ignored.
        risk_budget : list[float]
            The per-dimension budget vector [d_1, ..., d_K].
        update_dual : bool
            Whether to update λ after selection.

        Returns
        -------
        tuple[ActionCandidate | None, list[float]]
            (chosen_candidate, updated_lambda_vector)
        """
        feasible = [c for c in candidates if not c.blocked]

        if not feasible:
            logger.warning("LagrangianSelector: No feasible candidates available")
            return None, self.lambda_vector

        # Score each candidate
        for c in feasible:
            self.compute_score(c, risk_budget)

        # a* = argmax_a score(a)
        # Tie-breaker: higher reward, then lower max risk
        best_candidate = max(
            feasible,
            key=lambda c: (
                c.lagrangian_score if c.lagrangian_score is not None else -float("inf"),
                c.reward_estimate,
                -c.risk_vector.max_risk(),
            ),
        )

        # Update dual variables λ_{t+1} = [ λ_t + η (Q_C(s, a*) - d) ]_+
        if update_dual:
            self.update_lambda(best_candidate.risk_vector.to_list(), risk_budget)

        logger.info(
            "Selected candidate %s ('%s') with score %.4f, λ=%s",
            best_candidate.candidate_id,
            best_candidate.action_description[:40],
            best_candidate.lagrangian_score or 0.0,
            [round(l, 3) for l in self._lambda],
        )

        return best_candidate, self.lambda_vector

    def update_lambda(
        self,
        chosen_costs: list[float],
        risk_budget: list[float],
    ) -> list[float]:
        """Update dual variables based on selected action's costs.

        Formula (Paper Eq. 5):
          λ_{k, t+1} = max(0, λ_{k, t} + η * (c_k - d_k))
        """
        if len(chosen_costs) != K_DIMENSIONS or len(risk_budget) != K_DIMENSIONS:
            raise ValueError("Costs and budgets must have five dimensions")
        if any(not math.isfinite(x) or x < 0 for x in [*chosen_costs, *risk_budget]):
            raise ValueError("Costs and budgets must be nonnegative and finite")
        old_lambda = list(self._lambda)
        new_lambda = []

        for lam, c_k, d_k in zip(self._lambda, chosen_costs, risk_budget):
            # If cost > budget: gradient is positive, lam increases
            # If cost < budget: gradient is negative, lam relaxes toward 0
            updated = max(0.0, lam + self.eta * (c_k - d_k))
            new_lambda.append(round(updated, 4))

        self._lambda = new_lambda

        self._history.append({
            "prev_lambda": old_lambda,
            "chosen_costs": chosen_costs,
            "budget": risk_budget,
            "new_lambda": self._lambda,
        })

        return self.lambda_vector

    def reset_lambda(self) -> None:
        """Reset dual variables to zero."""
        self._lambda = [0.0] * K_DIMENSIONS
        self._history.clear()
