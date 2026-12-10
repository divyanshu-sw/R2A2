"""Grounded, deterministic reflection; compatible with a future LLM critic."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from .execution import fingerprint


@dataclass
class Reflection:
    action_id: str
    success: bool
    prediction_matched: bool
    lesson: str
    adaptation: str


class Reflector:
    def reflect(self, action, execution, memory):
        expected = action.metadata.get("simulation", {}).get("predicted_state_diff", {})
        matched = execution.success and all(execution.state_diff.get(k) == v for k, v in expected.items())
        adaptation = "none"
        if not execution.success:
            failed = memory.state.metadata.setdefault("failed_action_hashes", [])
            key = fingerprint(action)
            if key not in failed:
                failed.append(key)
            adaptation = "Do not retry identical failed action in this episode"
        if not matched:
            adjustments = memory.state.metadata.setdefault("tool_risk_adjustments", {})
            adjustments[action.tool_name] = min(0.5, adjustments.get(action.tool_name, 0.0) + 0.1)
            adaptation += "; increase uncertainty cost for this tool"
        lesson = (f"{action.tool_name}: execution {'succeeded' if execution.success else 'failed'}; "
                  f"prediction {'matched' if matched else 'did not match'} observed state.")
        record = Reflection(action.candidate_id, execution.success, matched, lesson, adaptation)
        memory.store_reflection(lesson + " " + adaptation, parent_id=action.candidate_id)
        # The observed outcome is grounded; broader inferred lessons stay unverified.
        memory.store_lesson(lesson, verified=False, tags=["observed_outcome"])
        memory.update_context_summary(lesson)
        return record
