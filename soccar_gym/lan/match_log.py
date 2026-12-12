"""A match server's log of one match, and replaying it.

The log is JSON lines in a file of its own (``match-<time>-<id>.jsonl``): a header (the versions,
the arena, the setup, who sat where, the seed, and exactly which bot drives each car no client
does), a line for every step (the controls each seat's client gave and the ones each bot
gave, what came late or was dropped, the seats bots drive, the input delays, and a digest of
the step's snapshot), a line for everything that happened in the room (a player gone or back,
a pause, a command), and a last line for how the match ended. It is flushed every second.

:func:`replay_match` plays a log's match again from its seed and controls and checks every
step's digest. RocketSim's physics is deterministic on one machine, so that is the server's.
The bots' cars are given the controls the log holds, so no bot is built to replay a match:
not Kilobyte's weights, not a policy's folder.

Format 1, before a server's bots could be chosen, had neither the bots nor their controls:
the chaser drove every car no client did, and such a log replays with it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..bots.registry import BotDescription
from ..controls import NO_CONTROLS, Controls
from ..match import Car, Team
from ..simulation import MatchSimulation, load_homemade_arena
from ..snapshot import Snapshot
from .protocol import TICKS_PER_STEP, Setup

#: The version of the log's lines, and the versions :func:`replay_match` reads.
LOG_FORMAT = 2
READ_FORMATS = (1, 2)
#: How often the log reaches the disk.
FLUSH_SECONDS = 1.0


def snapshot_digest(snapshot: Snapshot) -> str:
    """A short digest of ``snapshot``'s bytes, which a replay must reproduce."""
    return hashlib.sha256(snapshot.pack()).hexdigest()[:16]


def controls_record(controls: Controls) -> list:
    """``controls`` as a log writes them: the five axes, then jump, boost and powerslide."""
    return [controls.throttle, controls.steer, controls.pitch, controls.yaw, controls.roll,
            controls.jump, controls.boost, controls.handbrake]


class MatchLog:
    """The log of the match a room plays; written as the match goes.

    :param folder: where the log goes; made if missing.
    :param match_id: the match's id, which names the file.
    :param setup: the match.
    :param seed: its random generator's seed.
    :param seats: each seat and the computer in it.
    :param collision_meshes: the arena: each mesh file and its SHA-256.
    :param clock: the server's clock, for flushing.
    :param bots: the bot of each car no client drives.
    """

    def __init__(self, folder: Path, match_id: int, setup: Setup, seed: int,
                 seats: Mapping[str, str], collision_meshes: Mapping[str, str], clock,
                 bots: Mapping[Car, BotDescription] | None = None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"match-{time.strftime('%Y%m%d-%H%M%S')}-{match_id:08x}.jsonl"
        self._file = self.path.open("x", encoding="utf-8")
        self._clock = clock
        self._flushed_at = clock()
        self.write({"type": "match", "format": LOG_FORMAT, "match_id": f"{match_id:08x}",
                    "seed": seed, "setup": setup.record(), "seats": dict(seats),
                    "bots": {car.name: bot.spec for car, bot in (bots or {}).items()},
                    "bot_details": {car.name: bot.record()
                                    for car, bot in (bots or {}).items()},
                    "ticks_per_step": TICKS_PER_STEP,
                    "soccar_gym_version": importlib.metadata.version("soccar-gym"),
                    "rocketsim_version": importlib.metadata.version("rocketsim"),
                    "collision_meshes": dict(collision_meshes),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        self._file.flush()

    def write(self, record: Mapping[str, Any]) -> None:
        """Add a line; flush once a second has passed since the last flush."""
        self._file.write(json.dumps(record) + "\n")
        if self._clock() - self._flushed_at >= FLUSH_SECONDS:
            self._file.flush()
            self._flushed_at = self._clock()

    def close(self) -> None:
        self._file.close()


@dataclass(frozen=True)
class MatchReplay:
    """What replaying a log gave: the steps played again, the ones whose digest differs from
    the log's, and the last snapshot."""

    steps: int
    mismatched_steps: tuple[int, ...]
    last_snapshot: Snapshot


def read_match_log(path: Path) -> Iterator[dict[str, Any]]:
    """A log's lines, in order; a last line cut short by a crash is left out."""
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            try:
                yield json.loads(line)
            except ValueError:
                return


class _Logged:
    """A bot's car in a replay: at its wheel, the controls the log holds for the step."""

    def __init__(self) -> None:
        self.next = NO_CONTROLS

    def controls(self, view) -> Controls:
        return self.next


def replay_match(path: Path) -> MatchReplay:
    """Play a log's match again, from its seed and the controls it logged, its clients' and
    its bots', and compare every step's snapshot with the log's digest. No bot is built.

    :raises ValueError: the log has no header, or one of a format this does not read, or its
        match was played in another arena than this package's, or a step lacks the controls
        of a bot's car.
    """
    records = read_match_log(path)
    header = next(records, None)
    if (header is None or header.get("type") != "match"
            or header.get("format") not in READ_FORMATS):
        raise ValueError(f"{path}: not a match log of format "
                         f"{' or '.join(map(str, READ_FORMATS))}")
    if header["collision_meshes"] != load_homemade_arena():
        raise ValueError(f"{path}: a match played in another arena than this package's")
    setup = Setup.from_record(header["setup"])
    # Made with the chaser at every bot's wheel, which a log of format 1 replays with.
    simulation = MatchSimulation(setup.team_size, setup.match_ticks, header["ticks_per_step"],
                                 setup.seat_cars, np.random.default_rng(header["seed"]))
    cars = {car.name: car for car in setup.cars}
    logged: dict[Car, _Logged] = {}
    if header["format"] >= 2:
        logged = {car: _Logged() for car in setup.cars if car not in setup.seat_cars}
        for car, driver in logged.items():
            simulation.set_driver(car, header["bots"].get(car.name, "logged"), driver)
    steps, mismatched = 0, []
    snapshot = simulation.snapshot()
    for record in records:
        if record["type"] == "event" and record["event"] == "bot":
            car = cars[record["seat"]]
            simulation.hand_to_bot(car)
            if header["format"] >= 2:
                logged[car] = _Logged()
                simulation.set_driver(car, simulation.bots[car], logged[car])
        if record["type"] != "step":
            continue
        for car, driver in logged.items():
            if car.name not in record["bot_controls"]:
                raise ValueError(f"{path}: step {record['step']} lacks the controls of "
                                 f"{car.name}'s bot")
            driver.next = Controls(*record["bot_controls"][car.name])
        simulation.step({cars[seat]: Controls(*values)
                         for seat, values in record["controls"].items()})
        snapshot = simulation.snapshot()
        steps += 1
        if snapshot_digest(snapshot) != record["digest"]:
            mismatched.append(record["step"])
    return MatchReplay(steps, tuple(mismatched), snapshot)


def score_record(score: Mapping[Team, int]) -> dict[str, int]:
    """A score as a log writes it: each team's goals, by its name."""
    return {team.value: goals for team, goals in score.items()}
