"""A hosted bot tried out: a short headless 1v1, and what the host measured of it.

:func:`check` starts the programs of one or two hosted bots, has them drive the cars of a 1v1
on a host (:mod:`~soccar_gym.bots.rlbot_host`), and reports what a bot has to get right before
it is used for anything: that it comes and answers every packet, how long its answers take,
that it finds the ball, that it changes nothing in its own folder, and that nothing of it
still runs afterwards. A car that no hosted bot drives is the scripted chaser's.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..match import TICKS_PER_SECOND, Car, CarBody, Team
from ..simulation import MatchSimulation, pad_spots
from .rlbot_host import RLBotHost
from .rlbot_launch import BotFailure, BotPrograms, HostedBot

#: The match's regulation time (s), and the physics ticks of one of its steps.
MATCH_SECONDS = 300
TICKS_PER_STEP = 2
#: The time a step lasts when a match is played at its own speed (s).
STEP_SECONDS = TICKS_PER_STEP / TICKS_PER_SECOND


@dataclass(frozen=True)
class CarReport:
    """What one hosted car did in a check.

    :ivar answers: the packets its bot answered.
    :ivar latencies: how long each answer took from the moment its packet was sent (s), from
        the fastest to the slowest.
    :ivar first_touch_seconds: the match time at which it first touched the ball, countdown
        included (s); None when it never did.
    :ivar touches: the steps in which it touched the ball.
    :ivar files_changed: the files of its bot's folder that were added, removed or changed
        while it played, as paths from that folder.
    """

    car: Car
    bot: HostedBot
    answers: int
    latencies: tuple[float, ...]
    first_touch_seconds: float | None
    touches: int
    files_changed: tuple[str, ...]

    def latency(self, share: float) -> float:
        """The latency that ``share`` of its answers, 0 to 1, did not exceed (s)."""
        return self.latencies[min(len(self.latencies) - 1, int(share * len(self.latencies)))]

    @property
    def late_answers(self) -> int:
        """The answers that took longer than a step lasts at the match's own speed."""
        return sum(latency > STEP_SECONDS for latency in self.latencies)


@dataclass(frozen=True)
class CheckReport:
    """What a check measured.

    :ivar steps: the steps played, one packet each.
    :ivar connect_seconds: from the programs' start until every one was ready (s).
    :ivar play_seconds: the time the steps took (s).
    :ivar strays: the controls that answered no packet.
    :ivar score: each team's goals.
    :ivar cars: each hosted car's report.
    :ivar left_running: the process ids of the programs of which something still ran after
        they were stopped.
    """

    steps: int
    connect_seconds: float
    play_seconds: float
    strays: int
    score: Mapping[Team, int]
    cars: tuple[CarReport, ...]
    left_running: tuple[int, ...]

    @property
    def match_seconds(self) -> float:
        """The match time played (s)."""
        return self.steps * STEP_SECONDS

    @property
    def failures(self) -> list[str]:
        """What a bot that can be used does not do, one line each; empty when all is well."""
        failures = []
        for car in self.cars:
            who = f"{car.bot.agent_id} ({car.car.name})"
            if car.answers != self.steps:
                failures.append(f"{who} answered {car.answers} of {self.steps} packets")
            if car.first_touch_seconds is None:
                failures.append(f"{who} never touched the ball")
            if car.files_changed:
                failures.append(f"{who} changed files of its folder, {car.bot.root_dir}: "
                                + ", ".join(car.files_changed))
        if self.strays:
            failures.append(f"{self.strays} controls answered no packet")
        if self.left_running:
            failures.append("still running after the stop: the programs of process ids "
                            + ", ".join(map(str, self.left_running)))
        return failures

    def lines(self) -> list[str]:
        """The report, as lines of text."""
        lines = [
            f"{self.steps} steps, {self.match_seconds:.1f} s of match, in "
            f"{self.play_seconds:.1f} s: {self.steps / self.play_seconds:,.0f} steps/s, "
            f"{self.match_seconds / self.play_seconds:.1f} times the match's own speed",
            f"programs ready {self.connect_seconds:.2f} s after their start; score "
            + ", ".join(f"{team.name.lower()} {goals}" for team, goals in self.score.items())]
        for car in self.cars:
            touch = ("never touched the ball" if car.first_touch_seconds is None else
                     f"first touched the ball at {car.first_touch_seconds:.2f} s, touched it "
                     f"in {car.touches} steps")
            lines += [
                f"{car.car.name}: {car.bot.name} ({car.bot.agent_id})",
                f"  {car.answers} answers to {self.steps} packets; {touch}",
                f"  latency: median {car.latency(0.5) * 1e3:.2f} ms, 99% within "
                f"{car.latency(0.99) * 1e3:.2f} ms, slowest {car.latencies[-1] * 1e3:.2f} ms; "
                f"{car.late_answers} answers took longer than a step, "
                f"{STEP_SECONDS * 1e3:.1f} ms",
                f"  its folder: {len(car.files_changed)} files changed"]
        return lines


def check(bots: Mapping[Car, HostedBot], seconds: float | None = 20.0, seed: int = 0,
          connect_seconds: float = 60.0, answer_seconds: float = 10.0) -> CheckReport:
    """Play a headless 1v1 in which each of ``bots`` drives its car, an Octane, and report.

    RocketSim has to be loaded (:func:`~soccar_gym.simulation.load_homemade_arena`). The
    programs run in a folder of their own, which is their home and is removed after.

    :param bots: the hosted bot of blue1, of orange1, or of both.
    :param seconds: the match time to play, countdown included; the whole match when None.
    :param seed: what the kickoff spots are drawn from.
    :param connect_seconds: how long the programs have to be ready.
    :param answer_seconds: how long a program has to answer a packet.
    :raises BotFailure: a program did not start, come or answer, or left; the message ends
        with what the programs wrote. Nothing of them is left running.
    """
    simulation = MatchSimulation(1, MATCH_SECONDS * TICKS_PER_SECOND, TICKS_PER_STEP, (),
                                 np.random.default_rng(seed), dict.fromkeys(bots, CarBody.OCTANE))
    steps = None if seconds is None else round(seconds / STEP_SECONDS)
    folders_before = {car: _file_digests(Path(bot.root_dir)) for car, bot in bots.items()}
    first_touch: dict[Car, float | None] = dict.fromkeys(bots)
    touches = dict.fromkeys(bots, 0)
    with tempfile.TemporaryDirectory(prefix="soccar-bots-") as run_folder, \
            RLBotHost(simulation.cars, simulation.car_bodies, pad_spots(), bots,
                      connect_seconds=connect_seconds, answer_seconds=answer_seconds) as host:
        programs = BotPrograms([bot for bot, _ in host.programs], host.port, Path(run_folder))
        try:
            started = time.perf_counter()
            host.connect(programs.raise_if_exited)
            connected = time.perf_counter()
            for car, bot in bots.items():
                simulation.set_driver(car, bot.agent_id, host.driver(car))
            while not simulation.has_ended and (steps is None or host.packets < steps):
                simulation.step({})
                snapshot = simulation.snapshot()
                for car in bots:
                    if snapshot.car(car).touched_ball:
                        touches[car] += 1
                        if first_touch[car] is None:
                            first_touch[car] = snapshot.step * STEP_SECONDS
            played = time.perf_counter()
        except BotFailure as error:
            raise BotFailure(f"{error}\n{programs.quoted_outputs()}") from error
        finally:
            host.close()
            programs.stop()
        left_running = tuple(programs.left_running())
    return CheckReport(
        host.packets, connected - started, played - connected, host.strays,
        simulation.snapshot().match.score,
        tuple(CarReport(car, bot, host.answers[car], tuple(sorted(host.latencies[car])),
                        first_touch[car], touches[car],
                        _changed(folders_before[car], _file_digests(Path(bot.root_dir))))
              for car, bot in bots.items()),
        left_running)


def _file_digests(folder: Path) -> dict[str, str]:
    """The SHA-256 of each file in ``folder`` and below, by its path from ``folder``."""
    digests = {}
    for parent, _, names in os.walk(folder):
        for name in names:
            path = Path(parent) / name
            with open(path, "rb") as file:
                digests[path.relative_to(folder).as_posix()] = hashlib.file_digest(
                    file, "sha256").hexdigest()
    return digests


def _changed(before: Mapping[str, str], after: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(sorted(path for path in before.keys() | after.keys()
                        if before.get(path) != after.get(path)))
