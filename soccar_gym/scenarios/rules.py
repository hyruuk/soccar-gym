"""The rules of an attempt at a scenario, advanced one physics tick at a time.

:class:`ScenarioRules` stands where :class:`~soccar_gym.match.Match` stands in a match, and
answers the same questions, so that bots, snapshots and the on-screen display read an attempt
as they read a match. Its phases are a match's: ``COUNTDOWN`` while the attempt waits to start,
``PLAY`` while it is live, ``ENDED`` once it is passed or failed. Its clock is the scenario's
time limit, and its score counts the goals of the attempt.
"""

from __future__ import annotations

from types import MappingProxyType

from ..match import (COUNTDOWN_TICKS, TEAMS, ArenaChanges, Car, MatchState, Phase, Team,
                     TickEvents)
from .model import Chain, Scenario, ScenarioStatus, chain_of

#: How an attempt starts: on the player's first input, after a countdown, or at once.
ATTEMPT_STARTS = ("input", "countdown", "now")


class ScenarioRules:
    """One attempt at ``scenario``.

    :param scenario: the scenario.
    :param start: one of :data:`ATTEMPT_STARTS`.
    :param countdown_ticks: how long a ``"countdown"`` start holds everything still.
    :raises ValueError: ``start`` is not a way to start, or the countdown is not a positive
        whole number of ticks.
    :ivar phase: where the attempt is.
    :ivar score: each team's goals in the attempt.
    :ivar outcome: ``"passed"`` or ``"failed"`` once it is over.
    :ivar reason: the mark that ended it, or the chain of marks, as the scenario names it.
    :ivar tick_marks: the marks of the latest tick, the rules' own (``gates``, ``time``)
        included.
    """

    def __init__(self, scenario: Scenario, start: str = "input",
                 countdown_ticks: int = COUNTDOWN_TICKS) -> None:
        if start not in ATTEMPT_STARTS:
            raise ValueError(f"attempt start {start!r}: one of {list(ATTEMPT_STARTS)}")
        if (isinstance(countdown_ticks, bool) or not isinstance(countdown_ticks, int)
                or countdown_ticks < 1):
            raise ValueError(f"countdown_ticks {countdown_ticks!r}: a positive whole number")
        self.scenario = scenario
        self._start = start
        self.phase = Phase.PLAY if start == "now" else Phase.COUNTDOWN
        self.phase_ticks_left = countdown_ticks if start == "countdown" else 0
        self.clock_ticks_left = scenario.time_limit_ticks or 0
        self.score = dict.fromkeys(TEAMS, 0)
        self.last_goal: Team | None = None
        self.ticks_since_go = 0
        self.gates_passed = 0
        # A ball set at rest stays where it is until a car touches it: in the air, it would
        # never land.
        self._ball_moves = scenario.ball is not None and any(scenario.ball.velocity)
        self.outcome: str | None = None
        self.reason = ""
        self.tick_marks: frozenset[str] = frozenset()
        self._chains = {entry: Chain(entry) for entry in scenario.passes + scenario.fails
                        if len(chain_of(entry)) > 1}

    @property
    def physics_runs(self) -> bool:
        """Whether the arena steps: only while the attempt is live."""
        return self.phase is Phase.PLAY

    def takes_controls(self, car: Car) -> bool:
        """Whether ``car`` obeys its controls: while the attempt is live, if it takes part."""
        return self.physics_runs and car in self.scenario.cars

    def state(self) -> MatchState:
        """The attempt as a match's state: its phase, its clock and its score."""
        return MatchState(self.phase, self.phase_ticks_left, self.clock_ticks_left, False, 0,
                          MappingProxyType(dict(self.score)), self.last_goal,
                          self.ticks_since_go, MappingProxyType({}))

    def status(self) -> ScenarioStatus:
        """The attempt as it is now, fixed."""
        limited = self.scenario.time_limit_ticks is not None
        return ScenarioStatus(self.scenario, self.phase is Phase.COUNTDOWN, self.outcome,
                              self.reason, self.ticks_since_go,
                              self.clock_ticks_left if limited else None, self.gates_passed)

    def begin(self) -> None:
        """Start an attempt that waits for the player's first input, as that input does: for
        a player who pressed something that is not one of the car's controls. It changes
        nothing in an attempt that counts down, is live or is over."""
        if self.phase is Phase.COUNTDOWN and self._start == "input":
            self.phase = Phase.PLAY

    def tick(self, events: TickEvents = TickEvents()) -> ArenaChanges:
        """Advance one tick on what happened in it.

        :param events: what happened in the arena this tick, with its marks
            (:class:`~soccar_gym.scenarios.watch.ScenarioEvents`).
        :raises ValueError: the attempt is over.
        """
        if self.phase is Phase.ENDED:
            raise ValueError("the attempt is over")
        marks = set(getattr(events, "marks", ()))
        self.tick_marks = frozenset()
        if self.phase is Phase.COUNTDOWN:
            if self._start == "input":
                if "input" in marks:
                    self.phase = Phase.PLAY
            else:
                self.phase_ticks_left -= 1
                if self.phase_ticks_left == 0:
                    self.phase = Phase.PLAY
            return ArenaChanges()
        marks.discard("input")
        self.ticks_since_go += 1
        for team, mark in ((Team.BLUE, "goal"), (Team.ORANGE, "conceded")):
            if mark in marks:
                self.score[team] += 1
                self.last_goal = team
        if "gate" in marks:
            marks.discard("gate")
            self.gates_passed += 1
            marks.add(f"gate:{self.gates_passed}")
            if self.gates_passed == len(self.scenario.gates):
                marks.add("gates")
        if self.scenario.time_limit_ticks is not None:
            if self.clock_ticks_left > 0:
                self.clock_ticks_left -= 1
            self._ball_moves = self._ball_moves or bool(events.touched)
            if self.clock_ticks_left == 0 and (self.scenario.after_time != "until_ball_lands"
                                               or events.ball_on_ground or not self._ball_moves):
                marks.add("time")
        self.tick_marks = frozenset(marks)
        # A chain that holds on this tick counts as its own entry does.
        marks.update([entry for entry, chain in self._chains.items() if chain.take(marks)])
        passed = [mark for mark in self.scenario.passes if mark in marks]
        failed = [mark for mark in self.scenario.fails if mark in marks]
        if "time" in marks:
            if self.scenario.after_time == "pass" and not failed:
                passed.append("time")
            else:
                failed.append("time")
        if passed or failed:
            self.phase = Phase.ENDED
            self.outcome = "passed" if passed else "failed"
            self.reason = (passed or failed)[0]
        elif marks & {"goal", "conceded"}:
            # A goal that decides nothing: the ball comes back to where it started.
            ball = self.scenario.ball
            return ArenaChanges(place_ball=(ball.position, ball.velocity,
                                            ball.angular_velocity))
        return ArenaChanges()
