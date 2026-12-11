"""What happened in a tick of an attempt, read from the arena: the marks
(:mod:`soccar_gym.scenarios.model`).

A :class:`Watch` is asked once per tick, after the arena stepped (or did not: an attempt that
waits to start has physics paused), and adds the tick's marks to the arena's own events. It
reads; it changes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..controls import NO_CONTROLS, Controls
from ..match import TICKS_PER_SECOND, Car, Team, TickEvents
from .model import (AERIAL_BALL_HEIGHT, BALL_REST_Z, CAR_REST_Z, LANDING_AIR_SECONDS, PLAYER,
                    Gate, Scenario, Vector)

if TYPE_CHECKING:
    from ..engine import SoccarArena

#: The ball is on the floor while its centre is at most this high (the engine's own bound).
_BALL_ON_FLOOR_Z = 98.0
#: A car set this close above its rest height starts on its wheels.
_CAR_ON_WHEELS_Z = CAR_REST_Z + 10.0


@dataclass(frozen=True)
class ScenarioEvents(TickEvents):
    """A tick's events, with its marks. ``input`` says that the player's controls were not
    neutral, and ``gate`` that the player's car passed the gate that was next."""

    marks: frozenset[str] = frozenset()


def crosses(gate: Gate, before: Vector, after: Vector) -> bool:
    """Whether a straight path from ``before`` to ``after`` goes through ``gate``'s disc."""
    side_before = sum((p - c) * n for p, c, n in zip(before, gate.position, gate.normal))
    side_after = sum((p - c) * n for p, c, n in zip(after, gate.position, gate.normal))
    if side_before == side_after or (side_before < 0) == (side_after < 0):
        return False
    if gate.one_way and side_after < 0:
        return False
    share = side_before / (side_before - side_after)
    off_centre = [b + share * (a - b) - c for b, a, c in zip(before, after, gate.position)]
    return sum(part * part for part in off_centre) <= gate.radius * gate.radius


class Watch:
    """Watches the attempts' marks for ``player``'s car in ``scenario``."""

    def __init__(self, scenario: Scenario, player: Car = PLAYER) -> None:
        self._scenario = scenario
        self._player = player
        start = scenario.cars[player]
        self._position: Vector = start.position
        self._on_wheels = start.position[2] <= _CAR_ON_WHEELS_Z and start.jumped_ago is None
        self._air_ticks = 0
        self._ball_on_floor = (scenario.ball is None
                               or scenario.ball.position[2] <= max(_BALL_ON_FLOOR_Z, BALL_REST_Z))
        self._ball_in_goal = False
        self._gates_passed = 0

    def __call__(self, arena: SoccarArena, events: TickEvents,
                 controls: Mapping[Car, Controls], physics_ran: bool) -> ScenarioEvents:
        """``events`` with the tick's marks.

        :param arena: the arena, after the tick.
        :param events: what the arena said happened in the tick.
        :param controls: the controls each car was given for the tick.
        :param physics_ran: whether the arena stepped; if not, only ``input`` can be marked.
        """
        marks = set()
        if controls.get(self._player, NO_CONTROLS) != NO_CONTROLS:
            marks.add("input")
        if physics_ran:
            self._watch_ball(events, marks)
            self._watch_car(arena, events, marks)
        return ScenarioEvents(events.goal, events.touched, events.demolished,
                              events.ball_on_ground, frozenset(marks))

    def _watch_ball(self, events: TickEvents, marks: set[str]) -> None:
        if events.goal is not None and not self._ball_in_goal:
            marks.add("goal" if events.goal is Team.BLUE else "conceded")
        self._ball_in_goal = events.goal is not None
        if events.ball_on_ground and not self._ball_on_floor and self._scenario.ball is not None:
            marks.add("ball_landed")
        self._ball_on_floor = events.ball_on_ground

    def _watch_car(self, arena: SoccarArena, events: TickEvents, marks: set[str]) -> None:
        state = arena.car(self._player)
        position = state.pos.as_tuple()
        if self._player in events.touched:
            marks.add("touch")
            # Off its wheels before the touch: in the touch itself the wheels may be on the ball.
            if not self._on_wheels and arena.ball.pos.z > AERIAL_BALL_HEIGHT:
                marks.add("aerial_touch")
        if state.is_on_ground:
            if not self._on_wheels and self._air_ticks >= LANDING_AIR_SECONDS * TICKS_PER_SECOND:
                marks.add("landed")
            self._air_ticks = 0
        else:
            self._air_ticks += 1
        self._on_wheels = state.is_on_ground
        gates = self._scenario.gates
        if self._gates_passed < len(gates) and crosses(gates[self._gates_passed],
                                                       self._position, position):
            self._gates_passed += 1
            marks.add("gate")
        self._position = position
