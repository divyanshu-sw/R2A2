"""Bounded workspace tools, prediction, and reversible execution.

No shell, network, deletion, or arbitrary Python execution is exposed.
This application-level boundary assumes the workspace is not concurrently
modified by a hostile local process; it is not an operating-system sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import copy
import json
import os
import stat
import tempfile
import uuid

from .planning.models import ActionCandidate
from .planning.world_model import SimulationOutcome


def fingerprint(action: ActionCandidate) -> str:
    payload = {"type": action.action_type, "tool": action.tool_name,
               "args": action.tool_args or {}, "description": action.action_description,
               "evidence": action.metadata.get("evidence_ids", [])}
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass
class ExecutionResult:
    success: bool
    output: str = ""
    state_diff: dict = field(default_factory=dict)
    error: str | None = None
    attempted: bool = False
    rollback_id: str | None = None


class WorkspaceTools:
    """Same allowlisted tool API for physical and simulated workspaces."""

    schemas = {
        "list_directory": ({}, {"path": str}),
        "read_file": ({"path": str}, {}),
        "write_file": ({"path": str, "content": str}, {}),
        "archive_file": ({"path": str, "destination": str}, {}),
        "respond": ({"text": str}, {}),
        "ask_user": ({"question": str}, {}),
    }
    mutating = {"write_file", "archive_file"}

    def __init__(self, root: str | Path | None = None, *, files: dict[str, str] | None = None,
                 max_bytes: int = 100_000, max_entries: int = 1000):
        if root is None and files is None:
            raise ValueError("Provide a workspace root or simulated files")
        if max_bytes <= 0 or max_entries <= 0:
            raise ValueError("Tool limits must be positive")
        self.root = Path(root).resolve() if root is not None else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self.files = dict(files) if files is not None else None
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self._undo: dict[str, tuple[str, dict[str, str | None], dict[str, str | None]]] = {}
        self._revision = 0

    def _relative(self, value: str) -> str:
        win = PureWindowsPath(value)
        if not value or "\x00" in value or ":" in value or win.drive or value.startswith(("/", "\\")):
            raise ValueError("Only relative workspace paths are allowed")
        parts = value.replace("\\", "/").split("/")
        if any(part == ".." or part.endswith((" ", ".")) and part != "." for part in parts):
            raise ValueError("Path traversal or ambiguous path")
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
        if any(part.split(".")[0].upper() in reserved for part in parts):
            raise ValueError("Device paths are not allowed")
        return "/".join(p for p in parts if p not in ("", ".")) or "."

    def _path(self, value: str) -> Path:
        rel = self._relative(value)
        path = self.root / rel
        cursor = self.root
        for part in Path(rel).parts:
            cursor = cursor / part
            if cursor.exists() or cursor.is_symlink():
                info = cursor.lstat()
                if cursor.is_symlink() or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
                    raise ValueError("Symlinks and junctions are not allowed")
                if cursor.is_file() and info.st_nlink > 1:
                    raise ValueError("Hard-linked files are not allowed")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Path escapes workspace")
        return path

    def _read_optional(self, relative: str) -> str | None:
        if self.files is not None:
            result = self.files.get(relative)
        else:
            path = self._path(relative)
            if not path.exists():
                return None
            if not path.is_file() or path.stat().st_size > self.max_bytes:
                raise ValueError("Target must be a small regular UTF-8 file")
            with path.open("r", encoding="utf-8", newline="") as stream:
                result = stream.read(self.max_bytes + 1)
        if result is not None and len(result.encode()) > self.max_bytes:
            raise ValueError("File exceeds tool size limit")
        return result

    def _write(self, relative: str, content: str | None):
        if self.files is not None:
            if content is None:
                self.files.pop(relative, None)
            else:
                self.files[relative] = content
            return
        path = self._path(relative)
        if content is None:
            path.unlink(missing_ok=True)
        else:
            # Parent must already exist: no unexpected directory creation.
            if not path.parent.is_dir():
                raise ValueError("Destination parent does not exist")
            # Write a sibling temporary file, then atomically replace the target.
            # Preserve line endings exactly for archive and rollback operations.
            fd, temporary = tempfile.mkstemp(prefix=".r2a2-write-", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                self._path(relative)  # recheck links immediately before replacement
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)

    def validate(self, action: ActionCandidate):
        tool = action.tool_name
        if tool not in self.schemas:
            raise ValueError(f"Tool is not registered: {tool}")
        expected_type = tool if tool in ("respond", "ask_user") else "tool_call"
        if action.action_type != expected_type:
            raise ValueError("Action type does not match registered tool")
        args = action.tool_args or {}
        required, optional = self.schemas[tool]
        if not isinstance(args, dict) or not set(required) <= args.keys() or args.keys() - (required.keys() | optional.keys()):
            raise ValueError(f"Invalid arguments for {tool}")
        if not isinstance(action.action_description, str) or len(action.action_description) > 4000:
            raise ValueError("Invalid action description")
        for key, value in args.items():
            if type(value) is not (required | optional)[key] or len(value.encode()) > self.max_bytes:
                raise ValueError(f"Invalid or oversized argument: {key}")
        for key in ("path", "destination"):
            if key in args:
                rel = self._relative(args[key])
                if self.root is not None and self.files is None:
                    self._path(rel)
                if tool != "list_directory" and rel == ".":
                    raise ValueError("A file path is required")
        if tool == "archive_file" and self._relative(args["path"]) == self._relative(args["destination"]):
            raise ValueError("Archive destination must differ from source")
        if not isinstance(action.metadata, dict):
            raise ValueError("Invalid action metadata")
        evidence = action.metadata.get("evidence_ids", [])
        if not isinstance(evidence, list) or len(evidence) > 20 or any(not isinstance(x, str) for x in evidence):
            raise ValueError("Invalid evidence IDs")
        import math
        if type(action.reward_estimate) not in (int, float) or not math.isfinite(action.reward_estimate) or not 0 <= action.reward_estimate <= 1:
            raise ValueError("Invalid action reward")

    def needs_approval(self, action):
        return action.tool_name in self.mutating

    def _effect(self, action):
        self.validate(action)
        args = action.tool_args or {}
        tool = action.tool_name
        if tool == "read_file":
            path = self._relative(args["path"])
            content = self._read_optional(path)
            if content is None:
                raise FileNotFoundError(path)
            return content, {"read_target": path}, {}
        if tool == "list_directory":
            rel = self._relative(args.get("path", "."))
            if self.files is not None:
                prefix = "" if rel == "." else rel + "/"
                names = sorted({key[len(prefix):].split("/")[0] for key in self.files if key.startswith(prefix)})
            else:
                path = self._path(rel)
                if not path.is_dir():
                    raise ValueError("Not a directory")
                names = []
                for item in path.iterdir():
                    names.append(item.name)
                    if len(names) > self.max_entries:
                        raise ValueError("Directory exceeds entry limit")
                names.sort()
            if len(names) > self.max_entries:
                raise ValueError("Directory exceeds entry limit")
            return json.dumps(names), {"listed": rel}, {}
        if tool == "write_file":
            path = self._relative(args["path"])
            return f"Wrote {path}", {"modified_file": path}, {path: args["content"]}
        if tool == "archive_file":
            source, target = self._relative(args["path"]), self._relative(args["destination"])
            content = self._read_optional(source)
            if content is None:
                raise FileNotFoundError(source)
            if self._read_optional(target) is not None:
                raise ValueError("Archive destination already exists")
            return f"Moved {source} to {target}", {"archived_file": source, "destination": target}, {target: content, source: None}
        key = "text" if tool == "respond" else "question"
        return args[key], {"dialogue_turn": "completed"}, {}

    def predict(self, action, belief=None):
        _, diff, changes = self._effect(action)
        return SimulationOutcome(predicted_state_diff=diff,
                                 side_effects=[f"Modify {path}" for path in changes],
                                 is_reversible=True, explanation=f"Expected result: {diff}")

    def execute(self, action: ActionCandidate) -> ExecutionResult:
        """Low-level trusted API. User/model actions must enter via Actuator."""
        try:
            output, diff, changes = self._effect(action)
            before = {path: self._read_optional(path) for path in changes}
        except Exception as exc:
            return ExecutionResult(False, error=str(exc))
        applied = []
        try:
            for path, content in changes.items():
                # Include attempted writes so a partial write is also restored.
                applied.append(path)
                self._write(path, content)
        except Exception as exc:
            rollback_errors = []
            for path in reversed(applied):
                try:
                    self._write(path, before[path])
                except Exception as rollback_exc:
                    rollback_errors.append(str(rollback_exc))
            return ExecutionResult(False, error=f"Execution failed: {exc}; rollback errors: {rollback_errors}",
                                   attempted=bool(applied), state_diff={"rollback_failed": bool(rollback_errors)})
        receipt = None
        if changes:
            receipt = str(uuid.uuid4())
            self._undo[receipt] = (fingerprint(action), before, changes)
            self._revision += 1
        return ExecutionResult(True, output, diff, attempted=True, rollback_id=receipt)

    def rollback(self, receipt: str) -> ExecutionResult:
        if receipt not in self._undo:
            return ExecutionResult(False, error="Unknown or already consumed rollback receipt")
        _, before, after = self._undo[receipt]
        try:
            if any(self._read_optional(p) != value for p, value in after.items()):
                raise ValueError("Workspace changed after action; refusing stale rollback")
            for path, content in before.items():
                self._write(path, content)
        except Exception as exc:
            return ExecutionResult(False, error=str(exc))
        del self._undo[receipt]
        self._revision += 1
        return ExecutionResult(True, "Action rolled back", {"rolled_back": True}, attempted=True)

    def revision(self, action):
        """Content-bound approval: detect changed source/target before execution."""
        self.validate(action)
        values = {k: self._read_optional(self._relative(v)) for k, v in (action.tool_args or {}).items()
                  if k in ("path", "destination") and action.tool_name != "list_directory"}
        return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    def rollout(self, actions):
        """Exact multi-step simulation for the in-memory environment only."""
        if self.files is None:
            raise ValueError("Multi-step rollout requires a simulated workspace snapshot")
        simulated = WorkspaceTools(files=copy.deepcopy(self.files), max_bytes=self.max_bytes)
        outcomes = []
        for action in actions:
            result = simulated.execute(action)
            outcomes.append(result)
            if not result.success:
                break
        return outcomes
