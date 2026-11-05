"""
R2A2 Planning Module — Risk-Aware Planning and Decision Logic

This is the third stage of the R2A2 pipeline, sitting between the
Belief & Memory stage and the Actuator.  It implements the paper's
core contribution: treating agent decision-making as a **Constrained
Markov Decision Process (CMDP)** where the agent maximizes task reward
subject to risk budget constraints.

The pipeline within this module:

  1. **CandidateGenerator** — proposes N candidate actions from the LLM.
  2. **RiskAssessor** — scores each candidate across K risk dimensions
     using a rule-based layer and an LLM judge layer.
  3. **WorldModel** — predicts the likely outcome of each action
     (transition predictor + utility estimator).
  4. **LagrangianSelector** — picks the best action using the CMDP
     Lagrangian formulation: score = reward + Σ λ_k (d_k − cost_k).
  5. **ConstraintFilter** — hard deterministic gate: blocks any action
     that violates absolute safety constraints regardless of score.

Paper reference
---------------
  - §5, Fig. 4: R2A2 architecture — "Risk-Aware World Model" box
  - Eq. 3: CMDP formulation   max E[Σ γ^t R(s,a)]  s.t. E[Σ γ^t C_k(s,a)] ≤ d_k
  - Eq. 5: Lagrangian relaxation  L(π,λ) = V^R_π + Σ λ_k (d_k − V^{C_k}_π)
  - Eq. 6: Action selection  a* = argmax_a [Q^R(s,a) + Σ λ_k (d_k − Q^{C_k}(s,a))]
  - Eq. 7: Dual variable update  λ_k ← max(0, λ_k + η(V^{C_k}_π − d_k))
"""

from r2a2.planning.models import (
    RiskDimension,
    ActionCandidate,
    RiskVector,
    PlanningResult,
    ConstraintViolation,
)
from r2a2.planning.risk_assessor import RiskAssessor
from r2a2.planning.world_model import WorldModel
from r2a2.planning.constraint_filter import ConstraintFilter
from r2a2.planning.lagrangian_selector import LagrangianSelector
from r2a2.planning.planner import RiskAwarePlanner

__all__ = [
    "RiskDimension",
    "ActionCandidate",
    "RiskVector",
    "PlanningResult",
    "ConstraintViolation",
    "RiskAssessor",
    "WorldModel",
    "ConstraintFilter",
    "LagrangianSelector",
    "RiskAwarePlanner",
]
