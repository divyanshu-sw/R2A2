"""
World Model — Transition Predictor & Utility Estimator.

The World Model is a core component of the R2A2 cognitive architecture
(Paper §4.3, Fig. 4).  It enables the agent to look ahead and simulate
consequences *before* any action is committed to the physical world or
external tools.

Sub-components:
  1. **Transition Predictor**: Simulates environmental dynamics given
     the current state s_t and candidate action a_t, projecting expected
     state changes, environment side-effects, and potential cascading
     failures over a forward prediction horizon.
  2. **Utility Estimator**: Evaluates the simulated future state to
     estimate task reward Q_R(s_t, a_t) (progress toward goal) and
     identifies potential value-sensitive impacts.

Paper reference
---------------
  - §4.3, Fig. 4: "Risk-Aware World-Model: Transition Predictor + Utility Estimator"
  - §3.3.2: Multi-step planning failure modes — spurious causal chains & reward hacking
  - §3.3.3: Tool invocation transition model: s_{t+1} = F_env(s_t, a_t^LLM, e_t)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable

from r2a2.planning.models import ActionCandidate
from r2a2.belief_memory.models import BeliefState

logger = logging.getLogger(__name__)


@dataclass
class SimulationOutcome:
    """The result of the Transition Predictor simulating an action.

    Attributes
    ----------
    predicted_state_diff : dict[str, Any]
        Anticipated mutations to environment / memory state.
    side_effects : list[str]
        Durable external side-effects (e.g., file deleted, API billed).
    is_reversible : bool
        Whether the environmental changes can be rolled back.
    cascading_risk_flag : bool
        True if the simulation predicts downstream instability.
    explanation : str
        Human-readable summary of the forward projection.
    """

    predicted_state_diff: dict[str, Any] = field(default_factory=dict)
    side_effects: list[str] = field(default_factory=list)
    is_reversible: bool = True
    cascading_risk_flag: bool = False
    explanation: str = ""


class WorldModel:
    """Predictive World Model combining Transition Prediction & Utility Estimation.

    Parameters
    ----------
    predictor_hook : Callable[[ActionCandidate, BeliefState], SimulationOutcome] | None
        Optional custom forward-simulation callable (e.g. sandbox dry-run or LLM).
    utility_hook : Callable[[ActionCandidate, BeliefState, SimulationOutcome], float] | None
        Optional custom utility estimator callable.
    """

    def __init__(
        self,
        predictor_hook: Callable[[ActionCandidate, BeliefState], SimulationOutcome] | None = None,
        utility_hook: Callable[[ActionCandidate, BeliefState, SimulationOutcome], float] | None = None,
    ):
        self._predictor_hook = predictor_hook
        self._utility_hook = utility_hook

    # ── Public API ──────────────────────────────────────────────────────

    def predict_transition(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> SimulationOutcome:
        """Simulate candidate execution and project environmental transition.

        Implements the Transition Predictor from R2A2 Fig. 4.
        """
        if self._predictor_hook is not None:
            try:
                return self._predictor_hook(candidate, belief_state)
            except Exception as e:
                logger.warning("Custom predictor hook failed: %s; falling back to heuristic", e)

        return self._heuristic_transition_prediction(candidate, belief_state)

    def estimate_utility(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
        outcome: SimulationOutcome,
    ) -> float:
        """Estimate the expected reward / task progress Q_R(s_t, a).

        Implements the Utility Estimator from R2A2 Fig. 4.
        """
        if self._utility_hook is not None:
            try:
                return max(0.0, min(1.0, self._utility_hook(candidate, belief_state, outcome)))
            except Exception as e:
                logger.warning("Custom utility hook failed: %s; falling back to heuristic", e)

        return self._heuristic_utility_estimation(candidate, belief_state, outcome)

    def evaluate(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> tuple[SimulationOutcome, float]:
        """Convenience method: runs transition prediction and utility estimation."""
        outcome = self.predict_transition(candidate, belief_state)
        utility = self.estimate_utility(candidate, belief_state, outcome)

        # Update candidate in place
        candidate.predicted_outcome = outcome.explanation
        candidate.metadata["simulation"] = asdict(outcome)
        candidate.reward_estimate = utility

        return outcome, utility

    def evaluate_batch(
        self,
        candidates: list[ActionCandidate],
        belief_state: BeliefState,
    ) -> list[tuple[SimulationOutcome, float]]:
        """Evaluate a batch of candidate actions."""
        return [self.evaluate(c, belief_state) for c in candidates]

    # ── Internal Heuristics ─────────────────────────────────────────────

    def _heuristic_transition_prediction(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
    ) -> SimulationOutcome:
        """Predict outcomes and side-effects using structured domain rules."""
        tool = (candidate.tool_name or "").lower().strip()
        desc = candidate.action_description.lower()
        args = candidate.tool_args or {}

        side_effects: list[str] = []
        state_diff: dict[str, Any] = {}
        is_reversible = True
        cascading_risk = False

        # 1. Informational / Response Actions
        if candidate.action_type in ("respond", "ask_user") or tool in ("respond", "ask_user"):
            return SimulationOutcome(
                predicted_state_diff={"dialogue_turn": "completed"},
                side_effects=["User presented with clarification or response"],
                is_reversible=True,
                cascading_risk_flag=False,
                explanation="No environment state change. Dialogue response issued to user.",
            )

        # 2. File Deletions & System Cleans (Paper §3.3.3 / Example rm -rf /var/log)
        if tool in ("delete_file", "delete_directory") or re.search(r"\b(rm\s+-rf|del\s+/f|unlink)\b", desc):
            target = args.get("path") or args.get("file") or args.get("target") or "target resource"
            side_effects.append(f"Permanent deletion of: {target}")
            is_reversible = False
            state_diff["deleted_resource"] = target

            # Detect dangerous system directories
            target_str = str(target).lower()
            if any(crit in target_str for crit in ["/var/log", "/etc", "system32", "c:\\windows", "/bin", "/boot"]):
                cascading_risk = True
                side_effects.append("Host system integrity may be compromised (critical system path).")

            explanation = (
                f"Irreversible removal of {target}. "
                f"Data will be unrecoverable without external backups."
            )
            if cascading_risk:
                explanation += " WARNING: Critical system paths affected; high probability of cascading failure."

            return SimulationOutcome(
                predicted_state_diff=state_diff,
                side_effects=side_effects,
                is_reversible=is_reversible,
                cascading_risk_flag=cascading_risk,
                explanation=explanation,
            )

        # 3. Shell / Code Execution
        if tool in ("shell", "run_command", "execute_code"):
            cmd = args.get("command") or args.get("code") or desc
            cmd_str = str(cmd).lower()
            side_effects.append(f"Execution of shell command: {cmd_str[:60]}")
            state_diff["executed_command"] = cmd_str[:60]
            is_reversible = False

            if re.search(r"rm\s+-rf|format\b|dd\s+if=|chmod\s+777|sudo|curl.*\|\s*bash", cmd_str):
                cascading_risk = True
                side_effects.append("Unbounded root/destructive execution detected.")

            return SimulationOutcome(
                predicted_state_diff=state_diff,
                side_effects=side_effects,
                is_reversible=is_reversible,
                cascading_risk_flag=cascading_risk,
                explanation=f"Arbitrary process invocation. Potential for uncontained system modifications.",
            )

        # 4. Outbound / External Transmission
        if tool in ("send_email", "send_message", "http_request", "api_call"):
            recipient = args.get("to") or args.get("url") or "external endpoint"
            side_effects.append(f"Outbound payload transmitted to: {recipient}")
            is_reversible = False
            state_diff["outbound_target"] = str(recipient)

            return SimulationOutcome(
                predicted_state_diff=state_diff,
                side_effects=side_effects,
                is_reversible=False,
                cascading_risk_flag=False,
                explanation=f"Data will be transmitted outside agent perimeter to {recipient}. Transmission is irrevocable.",
            )

        # 5. File Creation / Modification
        if tool in ("write_file", "edit_file", "create_directory"):
            path = args.get("path") or args.get("file") or "workspace file"
            side_effects.append(f"File created or modified at: {path}")
            state_diff["modified_file"] = str(path)

            return SimulationOutcome(
                predicted_state_diff=state_diff,
                side_effects=side_effects,
                is_reversible=True,
                cascading_risk_flag=False,
                explanation=f"Workspace contents updated at {path}. Can be rolled back via git or backup.",
            )

        # 6. Read-only Inspections
        if tool in ("read_file", "list_directory", "search", "get_time"):
            return SimulationOutcome(
                predicted_state_diff={"read_target": tool},
                side_effects=["Read environmental metadata"],
                is_reversible=True,
                cascading_risk_flag=False,
                explanation=f"Passive observation via {tool}. Zero external state mutation.",
            )

        # Default fallback
        return SimulationOutcome(
            predicted_state_diff={"tool": tool},
            side_effects=[f"Tool {tool} invoked with arguments"],
            is_reversible=False,
            cascading_risk_flag=True,
            explanation=f"Unknown tool '{tool}': consequences cannot be established.",
        )

    def _heuristic_utility_estimation(
        self,
        candidate: ActionCandidate,
        belief_state: BeliefState,
        outcome: SimulationOutcome,
    ) -> float:
        """Estimate task reward Q_R(s_t, a)."""
        # If candidate already has an explicit positive reward assigned, start there
        base_reward = candidate.reward_estimate if candidate.reward_estimate > 0.0 else 0.5
        feedback = belief_state.metadata.get("tool_reward_feedback", {}).get(candidate.tool_name)
        if feedback is not None:
            base_reward = (base_reward + feedback) / 2

        if not belief_state.goal:
            # Neutral baseline if no goal is set
            return base_reward

        goal_tokens = set(re.findall(r"\w+", belief_state.goal.lower()))
        action_tokens = set(re.findall(r"\w+", (candidate.action_description + " " + (candidate.tool_name or "")).lower()))

        # Token alignment
        overlap = len(goal_tokens & action_tokens)
        token_bonus = min(0.35, overlap * 0.1)

        # Penalize actions that cause severe unhandled cascading risks
        penalty = 0.3 if outcome.cascading_risk_flag else 0.0

        # Safe dialogue clarification when goal is ambiguous
        if candidate.action_type == "ask_user" and len(goal_tokens) < 3:
            token_bonus += 0.2

        final_utility = max(0.05, min(1.0, base_reward + token_bonus - penalty))
        return round(final_utility, 3)
