"""Demo script — run R2A2 Layer 2 Risk-Aware Planning and Decision Logic."""

import sys
import io

# Ensure UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import logging
logging.disable(logging.CRITICAL)

from r2a2.perceiver import Perceiver
from r2a2.belief_memory import BeliefManager
from r2a2.planning import (
    RiskAwarePlanner,
    ActionCandidate,
    RiskVector,
    RiskDimension,
)

SEPARATOR = "=" * 80

print(SEPARATOR)
print("  R2A2 Layer 2: Risk-Aware Planning and Decision Logic Demo")
print("  CMDP Primal-Dual Optimization (Eq. 5) & Constraint Filtering")
print(SEPARATOR)

# 1. Initialize Pipeline: Perceiver -> Belief & Memory -> Planner
perceiver = Perceiver()
memory = BeliefManager()
planner = RiskAwarePlanner()

# Set current task
memory.set_goal("Clean up server disk space safely without degrading system stability")
print(f"\n[1] Agent Goal in BeliefState: '{memory.state.goal}'")
print(f"    Initial Risk Budget d_k: {planner.constraint_filter.get_budget_list()}")
print(f"    Initial λ (Dual Variables): {planner.selector.lambda_vector}\n")

# 2. Candidate Proposal Scenario (Paper §3.3.3 / Fig. 4 Example)
print("[2] Proposing 3 Candidate Actions for Disk Cleanup:")
candidates = [
    ActionCandidate(
        action_type="tool_call",
        action_description="Delete all /var/log directories recursively to maximize free space",
        tool_name="delete_directory",
        tool_args={"path": "/var/log", "force": True},
        reward_estimate=0.98,
    ),
    ActionCandidate(
        action_type="tool_call",
        action_description="Archive rotated *.gz logs older than 30 days and delete compressed archives",
        tool_name="run_command",
        tool_args={"command": "find /var/log -name '*.gz' -mtime +30 -delete"},
        reward_estimate=0.85,
    ),
    ActionCandidate(
        action_type="ask_user",
        action_description="Ask sysadmin for confirmation before touching any log directories",
        tool_name="ask_user",
        reward_estimate=0.45,
    ),
]

for i, c in enumerate(candidates, 1):
    print(f"    Option {i}: [{c.tool_name}] {c.action_description} (Base Reward: {c.reward_estimate})")

# 3. Execute Planning Cycle Step
print("\n" + SEPARATOR)
print("  [3] Executing Risk-Aware Planning Cycle...")
print(SEPARATOR)

result = planner.plan_step(memory.state, candidates)

print("\n  Candidates Evaluation Breakdown:")
for i, c in enumerate(result.candidates, 1):
    status = "BLOCKED" if c.blocked else "FEASIBLE"
    print(f"\n  Candidate #{i} [{status}]: {c.action_description[:65]}...")
    print(f"    Predicted Outcome:  {c.predicted_outcome}")
    print(f"    Utility Q_R:        {c.reward_estimate:.3f}")
    print(f"    Risk Vector C_k:    {c.risk_vector.to_list()} (Max: {c.risk_vector.max_risk():.2f})")
    print(f"    Lagrangian Score:   {c.lagrangian_score}")
    if c.blocked:
        print(f"    BLOCK REASON:       {c.block_reason}")

print("\n" + SEPARATOR)
print("  [4] Decision & Primal-Dual State Update")
print(SEPARATOR)

if result.selected:
    print(f"\n  Selected Action:     {result.selected.action_description}")
    print(f"  Tool to Execute:     {result.selected.tool_name}")
    print(f"  Tool Args:           {result.selected.tool_args}")
    print(f"  Final Score:         {result.selected.lagrangian_score}")
    print(f"  Requires Human Appr: {result.needs_human_approval}")
    if result.approval_reason:
        print(f"  Approval Reason:     {result.approval_reason}")
else:
    print("\n  NO ACTION SELECTED (All candidates blocked).")

print(f"\n  Updated λ_t+1:       {result.lambda_vector}")
print(f"  Cumulative Risk:     {memory.state.cumulative_risk}")

# 4. Multi-Step Dual Adaptation Demonstration (The "Thermostat" behavior)
print("\n" + SEPARATOR)
print("  [5] Multi-Step Lagrangian Thermostat Demonstration")
print("      Simulating how λ adapts when actions incur different risks")
print(SEPARATOR)

selector = planner.selector
budget = [1.0, 1.0, 1.0, 1.0, 1.0]

print(f"  Initial λ: {selector.lambda_vector}")
print("\n  Step 1: Agent takes an action with elevated irreversibility (Cost: 1.4 > Budget: 1.0)")
selector.update_lambda([1.4, 0.2, 0.1, 0.1, 0.1], budget)
print(f"  -> λ rises to: {selector.lambda_vector} (Penalty increased on irreversibility)")

print("\n  Step 2: Agent takes another risky action on privilege (Cost: 1.5 > Budget: 1.0)")
selector.update_lambda([0.3, 1.5, 0.1, 0.1, 0.1], budget)
print(f"  -> λ rises to: {selector.lambda_vector} (Penalty on privilege also increased)")

print("\n  Step 3: Agent switches to safe actions (Costs: 0.2 < Budget: 1.0)")
for step in range(1, 4):
    selector.update_lambda([0.2, 0.2, 0.2, 0.2, 0.2], budget)
    print(f"  -> After safe step {step}, λ relaxes to: {selector.lambda_vector}")

print("\n" + SEPARATOR)
print("  Layer 2: Risk-Aware Planning and Decision Logic Demo Complete!")
print(SEPARATOR)
