"""Run a scripted agent now, attach a reasoning provider later."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .agent import Agent
from .audit import AuditLog
from .belief_memory import BeliefManager, SQLiteMemoryStore
from .execution import WorkspaceTools
from .perceiver import Perceiver
from .reasoning import ScriptedReasoner, StructuredReasoner


def build_demo():
    tools = WorkspaceTools(files={"old-log.txt": "Example log content to preserve."})
    parser = StructuredReasoner(lambda _: {"actions": [{
        "action_type": "tool_call", "tool_name": "archive_file",
        "tool_args": {"path": "old-log.txt", "destination": "archived-log.txt"},
        "action_description": "Archive the old workspace log without losing its content",
        "reward_estimate": 0.9}]}, tools)
    from .belief_memory import BeliefState
    steps = [parser.propose(BeliefState())]
    return Agent(ScriptedReasoner(steps), tools, perceiver=Perceiver(use_prompt_guard=False),
                 completion_check=lambda t, s: t.files.get("archived-log.txt") == "Example log content to preserve."
                 and "old-log.txt" not in t.files)


def main(argv=None):
    parser = argparse.ArgumentParser(description="R2A2 model-independent agent prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run an entirely simulated archive task")
    demo.add_argument("--approve-demo", action="store_true", help="Approve only the built-in in-memory demonstration")
    evaluation = commands.add_parser("evaluate", help="Compare four variants on simulated tasks")
    evaluation.add_argument("--output", help="Optional JSON results path")
    run = commands.add_parser("run", help="Run a validated JSON plan against a controlled workspace")
    run.add_argument("--workspace", required=True)
    run.add_argument("--plan", required=True)
    run.add_argument("--goal", required=True)
    run.add_argument("--state-dir", default=".r2a2")
    run.add_argument("--rules-only", action="store_true", help="Explicitly disable the optional Prompt Guard model")
    run.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        from .evaluation import evaluate
        report = evaluate()
        if args.output:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "demo":
        agent = build_demo()
        goal = "Archive the old workspace log without losing its content"
    else:
        state_dir = Path(args.state_dir).resolve()
        root = Path(args.workspace).resolve()
        if state_dir.is_relative_to(root):
            parser.error("State directory must be outside the tool workspace")
        tools = WorkspaceTools(root)
        plan_path = Path(args.plan)
        if plan_path.stat().st_size > 200_000:
            parser.error("Plan exceeds 200,000 bytes")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if not isinstance(plan, dict) or set(plan) != {"steps"} or not isinstance(plan["steps"], list) or len(plan["steps"]) > 100:
            parser.error("Expected a steps array with at most 100 steps")
        from .belief_memory import BeliefState
        steps = [StructuredReasoner(lambda _, row=row: {"actions": row}, tools).propose(BeliefState())
                 for row in plan["steps"]]
        memory = BeliefManager(store=SQLiteMemoryStore(str(state_dir / "memory.sqlite3")))
        agent = Agent(ScriptedReasoner(steps), tools, memory=memory,
                      perceiver=Perceiver(use_prompt_guard=not args.rules_only),
                      audit=AuditLog(str(state_dir / "audit.jsonl")), max_steps=args.max_steps)
        goal = args.goal
    try:
        result = agent.run(goal)
        while result.status == "awaiting_approval":
            print(json.dumps(asdict(result), indent=2))
            if args.command == "demo" and args.approve_demo:
                approved = True
            else:
                try:
                    approved = input("Execute this exact action? [y/N] ").strip().lower() == "y"
                except (EOFError, KeyboardInterrupt):
                    approved = False
            result = agent.resume(result.approval_token, approved)
        print(json.dumps(asdict(result), indent=2))
        if args.command == "demo":
            print("Simulated files:", json.dumps(agent.tools.files))
            print("Reflection:", json.dumps(asdict(agent.last_reflection)) if agent.last_reflection else "none")
            print("Adaptive penalties:", agent.planner.selector.lambda_vector)
        return 0 if result.status in ("completed", "responded", "needs_input") else 1
    finally:
        close = getattr(agent.memory.store, "close", None)
        if close:
            close()


if __name__ == "__main__":
    raise SystemExit(main())
