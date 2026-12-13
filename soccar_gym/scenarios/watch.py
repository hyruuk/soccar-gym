"""What happened in a tick of an attempt, read from the arena: the marks
(:mod:`soccar_gym.scenarios.model`).

A :class:`Watch` is asked once per tick, after the arena stepped (or did not: an attempt that
waits to start has physics paused), and adds the tick's marks to the arena's own events. It
reads; it changes nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..controls import NO_CONTROLS, Controls
from ..match import TICKS_PER_SECOND, Car, Team, TickEvents
from .model import (AERIAL_BALL_HEIGHT, BALL_REST_Z, CAR_REST_Z, CARRY_ABOVE, CARRY_BESIDE,
                    CARRY_SECONDS, DRIFT_DEGREES, DRIFT_SECONDS, DRIFT_SPEED, FLICK_SECONDS,
                    FLICK_SPEED_GAIN, HALF_FLIP_DEGREES, HALF_FLIP_SECONDS, LANDING_AIR_SECONDS,
                    PLAYER, REVERSE_SPEED, SAVE_SECONDS, SPEED_FLIP_DEGREES,
                    SPEED_FLIP_NOSE_DEGREES, SPEED_FLIP_SECONDS, WALL_DEGREES, WAVEDASH_SECONDS,
                    WAVEDASH_SPEED_GAIN, Gate, Scenario, Vector)

if TYPE_CHECKING:
    from ..engine import SoccarArena

#: The ball is on the floor while its centre is at most this high (the engine's own bound).
_BALL_ON_FLOOR_Z = 98.0
#: A car set this close above its rest height starts on its wheels.
_CAR_ON_WHEELS_Z = CAR_REST_Z + 10.0
#: A dodge counts as backward when this much of it, at least, goes that way.
_BACKWARD_SHARE = 0.7
_CARRY_TICKS = round(CARRY_SECONDS * TICKS_PER_SECOND)
_SAVE_TICKS = round(SAVE_SECONDS * TICKS_PER_SECOND)
_DRIFT_TICKS = round(DRIFT_SECONDS * TICKS_PER_SECOND)
#: A boost of 100 as RocketSim holds it, give or take its arithmetic.
_FULL_BOOST = 100.0 - 1e-3


@dataclass
class _Dodge:
    """The player's car's latest dodge, from its start until the marks it can earn are past.

    :ivar tick: the tick it began on.
    :ivar forward, side: how much of it went forward (backward below zero) and sideways,
        of a whole of one.
    :ivar heading: the way the car faced over the floor when it began.
    :ivar speed, ball_speed: the car's speed over the floor and the ball's speed just before.
    :ivar lowest_nose: the lowest the nose has pointed since, as its forward axis' z.
    :ivar in_the_air: whether the car has yet to come down from it.
    """

    tick: int
    forward: float
    side: float
    heading: tuple[float, float]
    speed: float
    ball_speed: float
    lowest_nose: float
    in_the_air: bool = True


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
        self._tick = 0
        self._on_wall = False
        self._jumped_twice = False
        self._flipped = False
        self._dodge: _Dodge | None = None
        self._speed = math.hypot(*start.velocity[:2])
        self._ball_speed = 0.0 if scenario.ball is None else math.hypot(*scenario.ball.velocity)
        self._carry_ticks = 0
        self._carried_at: int | None = None
        self._touched_at: int | None = None
        self._reversing = self._supersonic = self._jumped_again = False
        self._drift_ticks = 0
        self._boost = scenario.boost if start.boost is None else start.boost
        #: The way along y to the player's own goal.
        self._own_goal = -1.0 if player.team is Team.BLUE else 1.0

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
            self._watch_driving(arena.car(self._player),
                                controls.get(self._player, NO_CONTROLS), marks)
            if any(car != self._player for car in events.demolished):
                marks.add("demolition")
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
        axes = state.rot_mat
        self._tick += 1
        self._watch_dodge(state, axes, marks)
        if self._scenario.ball is not None:
            self._watch_carry(arena, state, axes, marks)
        if self._player in events.touched:
            marks.add("touch")
            # Off its wheels before the touch: in the touch itself the wheels may be on the ball.
            if not self._on_wheels and arena.ball.pos.z > AERIAL_BALL_HEIGHT:
                marks.add("aerial_touch")
                if self._jumped_twice:
                    marks.add("fast_aerial")
            if self._on_wall:
                marks.add("wall_touch")
            self._watch_flick(arena, marks)
            self._touched_at = self._tick
        if (self._touched_at is not None and self._tick - self._touched_at >= _SAVE_TICKS
                and arena.ball.vel.y * self._own_goal <= 0.0 and not self._ball_in_goal):
            marks.add("save")
            self._touched_at = None
        self._on_wall = (state.is_on_ground
                         and axes.up.z < math.cos(math.radians(WALL_DEGREES)))
        self._jumped_twice = not state.is_on_ground and (self._jumped_twice
                                                         or state.has_double_jumped)
        self._speed = math.hypot(state.vel.x, state.vel.y)
        if self._scenario.ball is not None:
            self._ball_speed = math.hypot(*arena.ball.vel.as_tuple())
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

    def _watch_driving(self, state, controls: Controls, marks: set[str]) -> None:
        """Mark what the car began to do this tick: drive backward, go supersonic, drift,
        jump a second time; and a boost that came to full."""
        axes, velocity = state.rot_mat, state.vel
        along = velocity.x * axes.forward.x + velocity.y * axes.forward.y \
            + velocity.z * axes.forward.z
        across = velocity.x * axes.right.x + velocity.y * axes.right.y \
            + velocity.z * axes.right.z
        reversing = state.is_on_ground and along <= -REVERSE_SPEED
        if reversing and not self._reversing:
            marks.add("reverse")
        self._reversing = reversing
        if state.is_supersonic and not self._supersonic:
            marks.add("supersonic")
        self._supersonic = state.is_supersonic
        slides = (state.is_on_ground and controls.handbrake
                  and math.hypot(along, across) >= DRIFT_SPEED
                  and abs(across) >= math.tan(math.radians(DRIFT_DEGREES)) * abs(along))
        self._drift_ticks = self._drift_ticks + 1 if slides else 0
        if self._drift_ticks == _DRIFT_TICKS:
            marks.add("drift")
        if state.has_double_jumped and not self._jumped_again:
            marks.add("double_jump")
        self._jumped_again = state.has_double_jumped
        if state.boost >= _FULL_BOOST > self._boost:
            marks.add("full_boost")
        self._boost = state.boost

    def _watch_dodge(self, state, axes, marks: set[str]) -> None:
        """Note a dodge that began this tick, and mark what the latest one came to: a wavedash
        or a speed flip when the car comes down from it, a half-flip while it stands turned
        round soon enough after."""
        flipped = state.is_flipping or state.has_flipped
        if flipped and not self._flipped:
            # RocketSim keeps a dodge as the torque it turns the car with, about the car's
            # axes: about its right axis for the part that goes forward, about its forward
            # axis, the other way round, for the part that goes sideways.
            torque = state.flip_rel_torque
            size = math.hypot(torque.x, torque.y) or 1.0
            flat = math.hypot(axes.forward.x, axes.forward.y) or 1.0
            self._dodge = _Dodge(self._tick, torque.y / size, -torque.x / size,
                                 (axes.forward.x / flat, axes.forward.y / flat), self._speed,
                                 self._ball_speed, axes.forward.z)
            marks.add("dodge")
        self._flipped = flipped
        dodge = self._dodge
        if dodge is None:
            return
        seconds = (self._tick - dodge.tick) / TICKS_PER_SECOND
        if seconds > max(HALF_FLIP_SECONDS, SPEED_FLIP_SECONDS, WAVEDASH_SECONDS, FLICK_SECONDS):
            self._dodge = None
            return
        dodge.lowest_nose = min(dodge.lowest_nose, axes.forward.z)
        if not state.is_on_ground:
            return
        if dodge.in_the_air:
            dodge.in_the_air = False
            gained = math.hypot(state.vel.x, state.vel.y) - dodge.speed
            if seconds <= WAVEDASH_SECONDS and gained >= WAVEDASH_SPEED_GAIN:
                marks.add("wavedash")
            off_ahead = math.degrees(math.atan2(abs(dodge.side), dodge.forward))
            if (SPEED_FLIP_DEGREES[0] <= off_ahead <= SPEED_FLIP_DEGREES[1]
                    and seconds <= SPEED_FLIP_SECONDS and dodge.lowest_nose
                    >= -math.sin(math.radians(SPEED_FLIP_NOSE_DEGREES))):
                marks.add("speed_flip")
        if dodge.forward <= -_BACKWARD_SHARE and seconds <= HALF_FLIP_SECONDS:
            flat = math.hypot(axes.forward.x, axes.forward.y) or 1.0
            turned = (axes.forward.x * dodge.heading[0] + axes.forward.y * dodge.heading[1]) / flat
            if turned <= math.cos(math.radians(HALF_FLIP_DEGREES)):
                marks.add("half_flip")
                self._dodge = None

    def _watch_carry(self, arena: SoccarArena, state, axes, marks: set[str]) -> None:
        """Count how long the ball has ridden on the car, and mark a carry when it is long
        enough."""
        ball, up = arena.ball.pos, axes.up
        offset = (ball.x - state.pos.x, ball.y - state.pos.y, ball.z - state.pos.z)
        above = offset[0] * up.x + offset[1] * up.y + offset[2] * up.z
        beside = math.sqrt(max(sum(part * part for part in offset) - above * above, 0.0))
        rides = (state.is_on_ground and CARRY_ABOVE[0] <= above <= CARRY_ABOVE[1]
                 and beside < CARRY_BESIDE)
        self._carry_ticks = self._carry_ticks + 1 if rides else 0
        if self._carry_ticks == _CARRY_TICKS:
            marks.add("carry")
        if self._carry_ticks >= _CARRY_TICKS:
            self._carried_at = self._tick

    def _watch_flick(self, arena: SoccarArena, marks: set[str]) -> None:
        """Mark a flick, on a tick the car touched the ball: in a dodge it has not come down
        from, soon after a carry, the ball sped up enough."""
        dodge = self._dodge
        if dodge is None or not dodge.in_the_air or self._carried_at is None:
            return
        if (self._tick - self._carried_at <= FLICK_SECONDS * TICKS_PER_SECOND
                and math.hypot(*arena.ball.vel.as_tuple()) - dodge.ball_speed
                >= FLICK_SPEED_GAIN):
            marks.add("flick")
            self._carried_at = None
