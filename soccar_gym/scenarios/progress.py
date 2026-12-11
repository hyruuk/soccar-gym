"""What a player has done in the play window's training: for each scenario its attempts, its
passes and its best time, and for each pack the run left unfinished, to go on with.

It is kept as JSON in ``progress.json`` beside the settings file, written after each attempt.
A file that cannot be read counts as no progress: it is the player's own record, and nothing
else follows from it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .program import Attempt, Run

FILE_NAME = "progress.json"


def progress_path() -> Path:
    """Where this computer keeps the player's progress: beside the settings file."""
    from ..settings import settings_path
    return settings_path().parent / FILE_NAME


class Progress:
    """The progress kept in ``path``; with None, it is kept for as long as this object is."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._scenarios: dict[str, dict[str, dict[str, Any]]] = {}
        self._runs: dict[str, dict[str, Any]] = {}
        if path is not None:
            try:
                kept = json.loads(path.read_text(encoding="utf-8"))
                self._scenarios = {
                    str(pack): {str(name): {"attempts": int(entry["attempts"]),
                                            "passes": int(entry["passes"]),
                                            "best_seconds": (None if entry["best_seconds"] is None
                                                             else float(entry["best_seconds"]))}
                                for name, entry in scenarios.items()}
                    for pack, scenarios in kept["scenarios"].items()}
                self._runs = {str(pack): dict(state) for pack, state in kept["runs"].items()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._scenarios, self._runs = {}, {}

    def of(self, pack: str, scenario: str) -> dict[str, Any]:
        """``scenario``'s attempts, passes and best time to a pass (None without one)."""
        entry = self._scenarios.get(pack, {}).get(scenario)
        return dict(entry or {"attempts": 0, "passes": 0, "best_seconds": None})

    def add(self, pack: str, attempt: Attempt) -> None:
        """Count ``attempt`` at a scenario of ``pack``."""
        entry = self._scenarios.setdefault(pack, {}).setdefault(
            attempt.scenario, {"attempts": 0, "passes": 0, "best_seconds": None})
        entry["attempts"] += 1
        if attempt.outcome == "passed":
            entry["passes"] += 1
            best = entry["best_seconds"]
            entry["best_seconds"] = attempt.seconds if best is None else min(best,
                                                                             attempt.seconds)

    def keep_run(self, run: Run) -> None:
        """Keep ``run`` to go on with, or forget its pack's once it is finished."""
        if run.finished:
            self._runs.pop(run.pack.name, None)
        else:
            self._runs[run.pack.name] = run.state()

    def run_state(self, pack: str) -> dict[str, Any] | None:
        """The state of the run of ``pack`` left unfinished, or None."""
        return self._runs.get(pack)

    def forget_run(self, pack: str) -> None:
        self._runs.pop(pack, None)

    def save(self) -> None:
        """Write the progress to its file, whole or not at all."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".part")
        partial.write_text(json.dumps({"scenarios": self._scenarios, "runs": self._runs},
                                      indent=1) + "\n", encoding="utf-8")
        os.replace(partial, self.path)
