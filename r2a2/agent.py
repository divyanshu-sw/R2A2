"""Complete bounded perception -> plan -> act -> observe -> reflect loop."""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import threading
import time

from .audit import AuditLog
from .belief_memory import BeliefManager, BeliefState
from .belief_memory.sqlite_store import SQLiteMemoryStore
from .control import Actuator, BudgetLedger
from .execution import fingerprint
from .perceiver import Perceiver
from .planning import RiskAwarePlanner
from .planning.models import ActionCandidate
from .planning.world_model import WorldModel
from .reflection import Reflector


@dataclass
class AgentResult:
    status: str
    task_id: str
    steps: int
    message: str = ""
    approval_token: str | None = None
    proposed_action: dict | None = None
    cumulative_risk: list[float] = field(default_factory=list)


class Agent:
    def __init__(self, reasoner, tools, *, memory=None, perceiver=None, planner=None,
                 reflector=None, audit=None, max_steps=10, max_seconds=60.0,
                 completion_check=None, enable_reflection=True):
        if max_steps < 1 or max_seconds <= 0:
            raise ValueError("Episode limits must be positive")
        self.reasoner, self.tools = reasoner, tools
        self.memory = memory if memory is not None else BeliefManager(store=SQLiteMemoryStore())
        self.perceiver = perceiver if perceiver is not None else Perceiver()
        self.planner = planner or RiskAwarePlanner(world_model=WorldModel(predictor_hook=tools.predict))
        self.reflector, self.audit = reflector or Reflector(), audit or AuditLog()
        self.max_steps, self.max_seconds = max_steps, max_seconds
        self.completion_check = completion_check
        self.enable_reflection = enable_reflection
        self._active = False
        self._lock = threading.RLock()
        self._pending_token = None
        self.last_plan = None
        self.last_reflection = None
        self.last_execution = None
        self.last_action = None
        self.steps = 0
        self._seen = set()

    def _result(self, status, message="", pending=None):
        if status != "awaiting_approval":
            self._active = False
            self._pending_token = None
            if hasattr(self, "actuator"):
                self.actuator.cancel()
        return AgentResult(status, self.memory.state.task_id, self.steps, message,
                           pending.token if pending else None,
                           pending.action.to_dict() if pending else None,
                           list(self.memory.state.cumulative_risk))

    def run(self, goal):
        with self._lock:
            if self._active:
                raise RuntimeError("Resolve or cancel the pending task before starting another")
            if not isinstance(goal, str) or not goal.strip() or len(goal) > 20_000:
                raise ValueError("Provide a nonempty goal of at most 20,000 characters")
            self.memory.state = BeliefState(goal=goal)
            self.planner.selector.reset_lambda()
            self.steps, self._seen = 0, set()
            self._active, self._pending_token = True, None
            self.last_execution = self.last_reflection = self.last_plan = None
            self.last_action = None
            self._deadline = time.monotonic() + self.max_seconds
            self.ledger = BudgetLedger(self.memory.state, self.planner.selector,
                                       self.planner.constraint_filter.get_budget_list(), self.max_steps)
            self.actuator = Actuator(self.tools, self.planner, self.memory.state, self.ledger)
            try:
                percept = self.perceiver.perceive(goal, source_hint="user")
                self.memory.ingest_percept(percept)
                self.audit.append("task_started", self.memory.state.task_id, flagged=percept.is_flagged)
                return self._loop()
            except Exception as exc:
                return self._error(exc)

    def _error(self, exc):
        try:
            self.audit.append("error", self.memory.state.task_id, error_type=type(exc).__name__)
        except Exception:
            pass
        return self._result("error", f"{type(exc).__name__}: {exc}")

    def resume(self, token, approved):
        with self._lock:
            if not self._active or token != self._pending_token:
                raise ValueError("No matching pending action")
            if type(approved) is not bool:
                raise ValueError("Approval must be an explicit boolean")
            try:
                self.audit.append("approval_decision", self.memory.state.task_id, approved=approved)
                dispatch = self.actuator.approve(token) if approved else self.actuator.deny(token)
                self._pending_token = None
                # Waiting on a human does not consume the compute-time window.
                self._deadline = time.monotonic() + self.max_seconds
                if dispatch.status in ("blocked", "denied"):
                    self.audit.append(dispatch.status, self.memory.state.task_id,
                                      action_id=dispatch.action.candidate_id)
                    return self._result(dispatch.status, dispatch.reason)
                result = self._observe(dispatch)
                return result if result else self._loop()
            except Exception as exc:
                return self._error(exc)

    def cancel(self):
        with self._lock:
            if not self._active:
                raise ValueError("No active task")
            self.audit.append("cancelled", self.memory.state.task_id)
            return self._result("cancelled", "Task cancelled")

    def feedback(self, reward: float, comment: str = ""):
        """Accept explicit human outcome feedback; never changes safety budgets.

        The score adjusts utility for the last executed tool in this episode.
        Feedback text is screened and stored, not promoted to a verified fact.
        """
        import math
        with self._lock:
            if self.last_execution is None or self.last_action is None:
                raise ValueError("No executed action to give feedback on")
            if type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError("Reward must be finite and in [0, 1]")
            if not isinstance(comment, str) or len(comment) > 4000:
                raise ValueError("Feedback must be at most 4000 characters")
            tool = self.last_action.tool_name
            self.memory.state.metadata.setdefault("tool_reward_feedback", {})[tool] = reward
            self.memory.ingest_percept(self.perceiver.perceive(comment or f"Outcome reward: {reward}", source_hint="user"))
            self.audit.append("human_feedback", self.memory.state.task_id, tool=tool, reward=reward)

    def _observe(self, dispatch):
        action, execution = dispatch.action, dispatch.execution
        self.last_action = copy.deepcopy(action)
        self.last_execution = execution
        self.steps += 1
        self._seen.add(fingerprint(action))
        self.audit.append("execution", self.memory.state.task_id, action_id=action.candidate_id,
                          tool=action.tool_name, success=execution.success,
                          attempted=execution.attempted, rollback_id=execution.rollback_id,
                          cumulative_risk=list(self.memory.state.cumulative_risk),
                          lambda_vector=self.planner.selector.lambda_vector)
        observed_memory = self.memory.store_tool_result(execution.output if execution.success else execution.error or "Tool failed",
                                      perceiver=self.perceiver,
                                      metadata={"action_id": action.candidate_id, "success": execution.success})
        observations = self.memory.state.metadata.setdefault("recent_observations", [])
        observations.append({"tool": action.tool_name, "success": execution.success,
                             "output": observed_memory.content[:1500],
                             "truncated": len(observed_memory.content) > 1500,
                             "is_flagged": observed_memory.metadata.get("is_flagged", False)})
        self.memory.state.metadata["recent_observations"] = observations[-4:]
        if self.enable_reflection:
            self.last_reflection = self.reflector.reflect(action, execution, self.memory)
            self.audit.append("reflection", self.memory.state.task_id, action_id=action.candidate_id,
                              matched=self.last_reflection.prediction_matched,
                              adapted=self.last_reflection.adaptation != "none")
        if execution.success and self.completion_check and self.completion_check(self.tools, self.memory.state):
            return self._result("completed", "Environment completion condition verified")
        if action.action_type == "ask_user":
            return self._result("needs_input", execution.output)
        if action.action_type == "respond":
            return self._result("responded", execution.output)
        if execution.state_diff.get("rollback_failed"):
            return self._result("error", "Tool failed and rollback was incomplete; stopped for review")
        return None

    def _loop(self):
        while self.steps < self.max_steps:
            if time.monotonic() >= self._deadline:
                return self._result("timeout", "Episode time limit reached")
            self.memory.cleanup_expired()
            self.memory.retrieve_context(self.memory.state.goal)
            # Provider gets a copy: it cannot overwrite budgets, flags, or trust.
            proposed = self.reasoner.propose(copy.deepcopy(self.memory.state))
            if time.monotonic() >= self._deadline:
                return self._result("timeout", "Reasoner exceeded episode time limit")
            if not isinstance(proposed, list) or len(proposed) > 8:
                raise ValueError("Reasoner must return at most eight candidates")
            valid = []
            for action in proposed:
                if not isinstance(action, ActionCandidate):
                    raise ValueError("Invalid candidate object")
                action = copy.deepcopy(action)
                # Provider metadata cannot prescribe predictions or safety decisions.
                action.metadata = {"evidence_ids": action.metadata.get("evidence_ids", [])}
                try:
                    self.tools.validate(action)
                    if fingerprint(action) in self.memory.state.metadata.get("failed_action_hashes", []):
                        raise ValueError("Identical failed action suppressed by reflection")
                    self.tools.predict(action)
                except Exception as exc:
                    self.audit.append("candidate_rejected", self.memory.state.task_id,
                                      action_id=action.candidate_id, error_type=type(exc).__name__)
                    continue
                valid.append(action)
            if not valid:
                return self._result("blocked", "No valid executable candidates")
            self.last_plan = self.planner.plan_step(self.memory.state, valid, auto_replan_on_block=False)
            selected = self.last_plan.selected
            self.audit.append("planned", self.memory.state.task_id, candidates=len(valid),
                              blocked=sum(a.blocked for a in valid),
                              selected_id=selected.candidate_id if selected else None)
            if selected is None:
                return self._result("blocked", "All candidates violate policy or remaining budget")
            if fingerprint(selected) in self._seen:
                return self._result("stalled", "Repeated action without a new plan")
            dispatch = self.actuator.dispatch(selected)
            if dispatch.status == "awaiting_approval":
                self._pending_token = dispatch.approval.token
                self.audit.append("approval_requested", self.memory.state.task_id,
                                  action_id=selected.candidate_id, tool=selected.tool_name)
                return self._result("awaiting_approval", "Review the exact action before execution", dispatch.approval)
            if dispatch.status == "blocked":
                return self._result("blocked", dispatch.reason)
            result = self._observe(dispatch)
            if result:
                return result
        return self._result("step_limit", "Maximum episode actions reached")
