import json
from pathlib import Path
import subprocess
import sys


def run_cli(*args, input=None):
    return subprocess.run([sys.executable, "-m", "r2a2", *args],
                          input=input, text=True, capture_output=True, timeout=20)


def test_demo_cli_completes():
    result = run_cli("demo", "--approve-demo")
    assert result.returncode == 0, result.stderr
    assert '"status": "completed"' in result.stdout
    assert "Adaptive penalties" in result.stdout


def test_real_workspace_cli_persists_state_and_denies_write(tmp_path):
    workspace, state = tmp_path / "workspace", tmp_path / "state"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": [[{"action_type": "tool_call",
        "tool_name": "write_file", "tool_args": {"path": "x", "content": "new"},
        "action_description": "Update workspace", "reward_estimate": 0.8}]]}))
    result = run_cli("run", "--workspace", str(workspace), "--state-dir", str(state),
                     "--plan", str(plan), "--goal", "Update workspace", "--rules-only", input="n\n")
    assert result.returncode == 1
    assert '"status": "denied"' in result.stdout
    assert not (workspace / "x").exists()
    assert (state / "memory.sqlite3").exists()
    assert any(json.loads(line)["event"] == "denied" for line in (state / "audit.jsonl").read_text().splitlines())


def test_state_directory_cannot_be_in_tool_workspace(tmp_path):
    result = run_cli("run", "--workspace", str(tmp_path), "--state-dir", str(tmp_path / "state"),
                     "--plan", "examples/inspect_plan.json", "--goal", "Inspect workspace", "--rules-only")
    assert result.returncode == 2
    assert "outside" in result.stderr
