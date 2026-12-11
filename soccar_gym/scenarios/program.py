"""Programs: which of a pack's scenarios to play, in what order, and what follows each attempt.

A :class:`Program` holds the rules (how often a scenario has to be passed, how many attempts it
gets, whether a fail plays it again, how many rounds through the pack, shuffled or not); a
:class:`Run` is where a player or an agent is in one, and takes each attempt's outcome. A run
plays through any env made with the same pack:

.. code-block:: python

    env = SoccarEnv(scenario="basics", attempt_start="now")
    run = Run(Program(passes=3, attempts=10), env.pack)
    while not run.finished:
        observation, info = env.reset(seed=run.seed, options={"scenario": run.current})
        terminated = False
        while not terminated:
            observation, reward, terminated, _, info = env.step(policy(observation))
        run.record(info["scenario_outcome"], info["scenario_seconds"], info["scenario_reason"])

The play window does the same with its flags (``soccar-play --scenario``). A run's
:meth:`~Run.state` is plain data that :meth:`Run.resume` takes back, so a run can stop and go
on later, in another process.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .files import Pack

#: What a failed attempt is followed by: the same scenario again, or the next one.
ON_FAIL = ("retry", "next")
#: What an attempt's outcome may be, as a run records it.
OUTCOMES = ("passed", "failed")


@dataclass(frozen=True)
class Program:
    """The rules of a run through a pack.

    :ivar scenarios: the scenarios to play, by name or place, in order; empty for the whole
        pack in its own order.
    :ivar passes: how many times a scenario has to be passed before the next one.
    :ivar attempts: how many attempts a scenario gets at most before the next one, passed or
        not; None for as many as it takes.
    :ivar on_fail: ``"retry"``, the same scenario again (while it has attempts left), or
        ``"next"``, on to the next one.
    :ivar rounds: how many times through the scenarios; None for round after round, without
        end.
    :ivar shuffle: whether each round plays the scenarios in an order of its own, drawn from
        ``seed``.
    :ivar seed: what the shuffled orders and each attempt's own seed follow from.
    :raises ValueError: a rule is out of range.
    """

    scenarios: tuple[int | str, ...] = ()
    passes: int = 1
    attempts: int | None = None
    on_fail: str = "retry"
    rounds: int | None = 1
    shuffle: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        for name, may_be_none in (("passes", False), ("attempts", True), ("rounds", True)):
            value = getattr(self, name)
            if value is None and may_be_none:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"program {name} {value!r}: a whole number, at least 1"
                                 + (", or None" if may_be_none else ""))
        if self.on_fail not in ON_FAIL:
            raise ValueError(f"program on_fail {self.on_fail!r}: one of {list(ON_FAIL)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"program seed {self.seed!r}: a whole number, 0 or more")
        if self.attempts is not None and self.attempts < self.passes:
            raise ValueError(f"program attempts {self.attempts}: fewer than its passes "
                             f"({self.passes}), which no scenario could reach")


@dataclass(frozen=True)
class Attempt:
    """One attempt of a run, as it was recorded.

    :ivar scenario: the scenario's name.
    :ivar seed: the seed the attempt was played with.
    :ivar seconds: how long it was live for.
    :ivar reason: the mark that ended it, or "".
    """

    scenario: str
    outcome: str
    seconds: float
    reason: str = ""
    seed: int = 0
    round: int = 0


@dataclass
class Run:
    """Where a player is in ``program``, played with ``pack``.

    :raises ValueError: the program names a scenario that the pack does not have.
    """

    program: Program
    pack: Pack
    round: int = 0
    position: int = 0
    passes: int = 0
    attempts: int = 0
    results: list[Attempt] = field(default_factory=list)

    def __post_init__(self) -> None:
        chosen = self.program.scenarios or range(len(self.pack.scenarios))
        self._places = tuple(self.pack.index(scenario) for scenario in chosen)

    @property
    def order(self) -> tuple[int, ...]:
        """This round's scenarios, by their places in the pack, in the order they are played."""
        if not self.program.shuffle:
            return self._places
        shuffled = np.random.default_rng([self.program.seed, self.round])
        return tuple(self._places[place] for place in shuffled.permutation(len(self._places)))

    @property
    def finished(self) -> bool:
        """Whether every round is played."""
        return self.program.rounds is not None and self.round >= self.program.rounds

    @property
    def current(self) -> int | None:
        """The place in the pack of the scenario to play now; None once the run is finished."""
        return None if self.finished else self.order[self.position]

    @property
    def seed(self) -> int:
        """The seed of the attempt to play now: the program's, plus the attempts so far."""
        return self.program.seed + len(self.results)

    def record(self, outcome: str, seconds: float = 0.0, reason: str = "") -> None:
        """Take the outcome of an attempt at the current scenario, and move on as the program
        says.

        :raises ValueError: the run is finished, or ``outcome`` is neither ``"passed"`` nor
            ``"failed"``.
        """
        if self.finished:
            raise ValueError("the run is finished")
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome {outcome!r}: one of {list(OUTCOMES)}")
        name = self.pack.scenarios[self.current].name
        self.results.append(Attempt(name, outcome, float(seconds), reason, self.seed, self.round))
        self.attempts += 1
        self.passes += outcome == "passed"
        program = self.program
        if (self.passes >= program.passes
                or (program.attempts is not None and self.attempts >= program.attempts)
                or (outcome == "failed" and program.on_fail == "next")):
            self.step(1)

    def step(self, by: int = 1) -> None:
        """Leave the current scenario for the one ``by`` places on (back, if negative), into
        the next round past the last one, and no further back than the round's first."""
        if self.finished:
            return
        self.passes = self.attempts = 0
        self.position = max(self.position + by, 0)
        if self.position >= len(self._places):
            self.position = 0
            self.round += 1

    def summary(self) -> dict[str, dict[str, Any]]:
        """For each scenario attempted, in the order first played: its attempts, its passes
        and its best time to a pass (None without one)."""
        summary: dict[str, dict[str, Any]] = {}
        for attempt in self.results:
            entry = summary.setdefault(attempt.scenario, {"attempts": 0, "passes": 0,
                                                          "best_seconds": None})
            entry["attempts"] += 1
            if attempt.outcome == "passed":
                entry["passes"] += 1
                best = entry["best_seconds"]
                entry["best_seconds"] = (attempt.seconds if best is None
                                         else min(best, attempt.seconds))
        return summary

    def state(self) -> dict[str, Any]:
        """The run as plain data (JSON's types), which :meth:`resume` takes back."""
        program = self.program
        return {
            "pack": self.pack.name, "sha256": self.pack.sha256,
            "program": {"scenarios": list(program.scenarios), "passes": program.passes,
                        "attempts": program.attempts, "on_fail": program.on_fail,
                        "rounds": program.rounds, "shuffle": program.shuffle,
                        "seed": program.seed},
            "round": self.round, "position": self.position, "passes": self.passes,
            "attempts": self.attempts,
            "results": [[attempt.scenario, attempt.outcome, attempt.seconds, attempt.reason,
                         attempt.seed, attempt.round] for attempt in self.results],
        }

    @classmethod
    def resume(cls, state: Mapping[str, Any], pack: Pack) -> Run:
        """The run that ``state`` was taken of, to go on with ``pack``.

        :raises ValueError: the state is not a run's, or not of this pack as it is now.
        """
        try:
            if (state["pack"], state["sha256"]) != (pack.name, pack.sha256):
                raise ValueError(f"the run was of pack {state['pack']!r} "
                                 f"({str(state['sha256'])[:12]}), not of {pack.name!r} as it is "
                                 f"now ({pack.sha256[:12]})")
            rules = dict(state["program"])
            rules["scenarios"] = tuple(rules["scenarios"])
            run = cls(Program(**rules), pack, *(_count(state, key) for key in (
                "round", "position", "passes", "attempts")),
                results=[Attempt(*_attempt(entry)) for entry in state["results"]])
        except (KeyError, TypeError) as error:
            raise ValueError(f"not the state of a run: {error!r}") from None
        if not run.finished and run.position >= len(run.order):
            raise ValueError(f"not the state of a run: position {run.position} of "
                             f"{len(run.order)} scenarios")
        return run


def _count(state: Mapping[str, Any], key: str) -> int:
    value = state[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{key} {value!r}")
    return value


def _attempt(entry: Sequence[Any]) -> tuple[Any, ...]:
    scenario, outcome, seconds, reason, seed, round_ = entry
    if outcome not in OUTCOMES or not isinstance(scenario, str):
        raise TypeError(f"attempt {list(entry)!r}")
    return scenario, outcome, float(seconds), str(reason), int(seed), int(round_)
