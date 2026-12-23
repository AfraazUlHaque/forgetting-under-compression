"""Run manifest: records every run's status so finished runs are never repeated.

Two training jobs may run in parallel (one per GPU), so every update re-reads the file under
a simple lock file before writing.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


class Manifest:
    """A JSON file mapping run_id -> {status, started, finished, info}."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")

    @property
    def runs(self) -> dict[str, dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def status(self, run_id: str) -> str | None:
        return self.runs.get(run_id, {}).get("status")

    def is_done(self, run_id: str) -> bool:
        return self.status(run_id) == "done"

    @contextmanager
    def _locked(self, timeout: float = 60.0):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + timeout
        while True:
            try:
                fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if time.time() > deadline:
                    raise TimeoutError(f"manifest lock {self.lock} held too long; delete it if stale")
                time.sleep(0.05)
        try:
            yield
        finally:
            os.close(fd)
            os.remove(self.lock)

    def mark(self, run_id: str, status: str, **info) -> None:
        """Set a run's status ('running', 'done' or 'failed'); failed runs stay recorded."""
        with self._locked():
            runs = self.runs
            entry = runs.setdefault(run_id, {"started": time.strftime("%Y-%m-%dT%H:%M:%S")})
            entry["status"] = status
            if status in ("done", "failed"):
                entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            entry.setdefault("info", {}).update(info)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(runs, indent=2, sort_keys=True))
            os.replace(tmp, self.path)  # atomic: a killed session never leaves half a file
