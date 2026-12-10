"""Append-only structured event logging without prompts or file contents."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json


class AuditLog:
    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = []

    def append(self, kind, task_id, **details):
        event = {"time": datetime.now(timezone.utc).isoformat(), "event": kind,
                 "task_id": task_id, **details}
        # Callers supply bounded structured outcomes, never raw model reasoning.
        encoded = json.dumps(event, allow_nan=False)
        if self.path:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(encoded + "\n")
        self.events.append(event)
        return event
