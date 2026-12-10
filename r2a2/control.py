"""Execution-time policy, expiring approvals and execution-only accounting."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import time
import uuid

from .execution import ExecutionResult, fingerprint
from .planning.models import ActionCandidate, RiskVector


@dataclass
class PendingApproval:
    token: str
    action: ActionCandidate
    expires_at: float
    action_hash: str
    workspace_revision: str


@dataclass
class DispatchResult:
    status: str
    action: ActionCandidate
    execution: ExecutionResult | None = None
    approval: PendingApproval | None = None
    reason: str = ""


class BudgetLedger:
    """Finite-episode risk pacing, not a claim of a solved infinite-horizon CMDP.

At execution, charge conservative assessed costs. Update lambda against the
remaining budget / remaining action slots. This can adapt within hard limits.
These are policy cost units, not calibrated harm probabilities.
"""
    def __init__(self, state, selector, budgets, max_steps):
        self.state, self.selector = state, selector
        self.budgets = list(budgets)
        self.max_steps = max_steps
        self.committed: set[str] = set()

    def commit(self, action):
        if action.candidate_id in self.committed:
            return
        remaining_steps = max(1, self.max_steps - len(self.committed))
        allowances = [max(0.0, b - c) / remaining_steps
                      for b, c in zip(self.budgets, self.state.cumulative_risk)]
        costs = action.risk_vector.to_list()
        self.state.cumulative_risk = [round(a + b, 6) for a, b in zip(self.state.cumulative_risk, costs)]
        self.selector.update_lambda(costs, allowances)
        self.committed.add(action.candidate_id)


class Actuator:
    """Only public route from agent proposals to tool execution.

Pending actions are copied, bound to state, expiring and single-use. Approval
does not override hard policy. Every dispatch re-evaluates current constraints.
"""
    def __init__(self, tools, planner, state, ledger, approval_ttl=300.0):
        if approval_ttl <= 0:
            raise ValueError("approval_ttl must be positive")
        self.tools, self.planner, self.state, self.ledger = tools, planner, state, ledger
        self.approval_ttl = approval_ttl
        self._pending: dict[str, PendingApproval] = {}
        self._executed: set[str] = set()

    def _check(self, action):
        self.tools.validate(action)
        outcome = self.tools.predict(action, self.state)
        from dataclasses import asdict
        action.metadata["simulation"] = asdict(outcome)
        action.risk_vector = self.planner.risk_assessor.assess(action, self.state)
        violations = self.planner.constraint_filter.filter_candidate(action, self.state)
        if violations:
            raise ValueError("; ".join(v.rule for v in violations))

    def dispatch(self, action, *, token=None):
        action = copy.deepcopy(action)
        if action.candidate_id in self._executed:
            return DispatchResult("blocked", action, reason="Action already attempted")
        try:
            self._check(action)
            approval_needed = self.tools.needs_approval(action) or self.planner.constraint_filter.requires_human_approval(action)[0]
            if approval_needed:
                if token is None:
                    pending = PendingApproval(str(uuid.uuid4()), copy.deepcopy(action), time.monotonic() + self.approval_ttl,
                                              fingerprint(action), self.tools.revision(action))
                    self._pending[pending.token] = pending
                    return DispatchResult("awaiting_approval", action, approval=copy.deepcopy(pending))
                pending = self._pending.pop(token, None)
                if pending is None or pending.expires_at < time.monotonic():
                    raise ValueError("Unknown, expired, or consumed approval")
                if pending.action_hash != fingerprint(action) or pending.action.candidate_id != action.candidate_id:
                    raise ValueError("Approval does not match action")
                if pending.workspace_revision != self.tools.revision(action):
                    raise ValueError("Workspace changed; a new plan and approval are required")
            elif token is not None:
                raise ValueError("Unexpected approval token")
        except Exception as exc:
            return DispatchResult("blocked", action, reason=str(exc))
        self._executed.add(action.candidate_id)
        result = self.tools.execute(action)
        if result.attempted:
            self.ledger.commit(action)
        return DispatchResult("executed" if result.success else "failed", action, result)

    def approve(self, token):
        pending = self._pending.get(token)
        if pending is None:
            raise ValueError("Unknown approval token")
        return self.dispatch(pending.action, token=token)

    def deny(self, token):
        pending = self._pending.pop(token, None)
        if pending is None:
            raise ValueError("Unknown approval token")
        return DispatchResult("denied", pending.action, reason="User denied action")

    def cancel(self):
        self._pending.clear()
