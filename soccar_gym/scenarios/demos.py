"""Demonstrations: drivers that play a scenario from its start, to show how it is done.

A scenario names its demonstration in its pack's file, ``demo = { driver = "carry" }``, with
the driver's parameters if it takes any (:data:`DRIVERS`). :func:`driver_for` makes the driver:
it is asked for the player's car's controls once a step, from the attempt's latest snapshot.
The play window plays it on a key; an agent's code can play it through
:meth:`~soccar_gym.env.SoccarEnv.step_with`, or turn its controls into the env's analog
actions (:func:`analog_action`) for demonstrations to learn from.

There are four kinds. :class:`Pilot` drives or flies at a point, crudely, by what it sees.
The scripts (:class:`Script`) do one mechanic by rote from the scenario's own start: a speed flip
is the same steps every time. And a built-in bot (:data:`BOT_DRIVERS`) plays the scenario as it
plays a match: it reads the match as bots do, not a snapshot, so the attempt's simulation puts
it at the player's wheel (:class:`Demonstration`, or the env's ``reset`` option
``demonstrate``). And a recording (:class:`Recorded`) gives again, step by step, the controls
of an attempt that passed, kept in a file beside the pack: that is how a bot that is a program
of its own, which never plays the same twice, shows a scenario. Each shows that its scenario
can be passed, not how well it can be played; the tests play every demonstration of
soccar-gym's packs and check that it passes.
"""

from __future__ import annotations

import inspect
import math
import os
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..controls import Button, Controls
from .model import PLAYER, Scenario

_GRAVITY, _BOOST = 650.0, 991.67
_ORANGE_GOAL = np.array([0.0, 5120.0, 93.0])


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


class Driver(Protocol):
    """Gives the player's car its controls for the next step, from the attempt's snapshot."""

    def controls(self, snapshot) -> Controls: ...


class Pilot:
    """Steers at the next gate, or at the ball, or behind the ball toward a goal; leaves the
    floor when its target is too high to drive through.

    :param aim: ``"target"`` (the next gate, else the ball), ``"shot"`` (through the ball,
        toward orange's goal, once the ball is before the goal if it rolls there) or
        ``"block"`` (wait where the ball's path crosses a line a little ahead of the car).
    :param jumps: how many jumps a low target gets: 1 or 2.
    :param cruise: the speed it flies at, uu/s.
    :param boost: whether it boosts on the floor, when it is lined up.
    """

    def __init__(self, aim: str = "target", jumps: int = 1, cruise: float = 1100.0,
                 fly_within: float = 2400.0, boost: bool = True) -> None:
        self._aim, self._jumps, self._cruise = aim, jumps, cruise
        self._fly_within, self._boost = fly_within, boost
        self._air_ticks: int | None = None
        self._arrive_in: float | None = None
        self._block_y: float | None = None

    def _target(self, snapshot, position: np.ndarray, speed: float) -> tuple[np.ndarray, float]:
        """The point to go at, and the height above which it takes leaving the floor."""
        gate = snapshot.scenario.next_gate
        if gate is not None:
            return np.asarray(gate.position, float), 180.0
        # Where the ball will be when the car gets there, if it rolls on as it does.
        ball = np.asarray(snapshot.ball.position, float)
        roll = np.asarray(snapshot.ball.velocity, float) * [1.0, 1.0, 0.0]
        self._arrive_in = None
        if self._aim == "block":
            if self._block_y is None:
                self._block_y = position[1] + 700.0
            seconds = (self._block_y - ball[1]) / roll[1] if roll[1] else 0.0
            self._arrive_in = max(seconds, 0.0)
            return (ball + roll * self._arrive_in) * [1.0, 1.0, 0.0] + [0.0, 0.0, 17.0], 1e9
        if self._aim == "shot" and ball[0] * roll[0] < 0 and abs(ball[0]) > 100:
            # It rolls toward the middle: be there when it is.
            self._arrive_in = -ball[0] / roll[0]
            return ball + roll * self._arrive_in - [0.0, 60.0, 0.0], 300.0
        target, seconds = ball, 0.0
        for _ in range(4):
            target = ball + roll * seconds
            seconds = min(float(np.linalg.norm((target - position)[:2])) / max(speed, 1200.0),
                          3.0)
        if self._aim == "shot" and target[2] < 300:
            # Come at it along the line to the goal: the further off that line, the further
            # behind the ball it aims.
            to_goal = (_ORANGE_GOAL - target) * [1.0, 1.0, 0.0]
            to_goal /= np.linalg.norm(to_goal)
            behind = (position - target)[:2]
            off_line = abs(behind[0] * to_goal[1] - behind[1] * to_goal[0])
            target = target - to_goal * (60.0 + min(0.5 * off_line, 300.0))
        return target, 300.0

    def controls(self, snapshot) -> Controls:
        car = snapshot.car(PLAYER)
        position = np.asarray(car.position, float)
        velocity = np.asarray(car.velocity, float)
        target, drive_under = self._target(snapshot, position, float(np.linalg.norm(velocity)))
        offset = target - position
        flat = math.hypot(offset[0], offset[1])
        steer = _clamp(3.0 * math.atan2(offset @ car.right, offset @ car.forward))
        if car.is_on_ground and self._air_ticks is None:
            lined_up = abs(steer) < 0.25
            if target[2] > drive_under and lined_up and flat < self._fly_within:
                self._air_ticks = 0
                return Controls(throttle=1.0, jump=True, boost=True)
            if self._arrive_in is not None:
                # Keep the speed that gets there on time; stop there if there is time left.
                speed = float(velocity @ car.forward)
                due = flat / max(self._arrive_in, 1 / 60) if flat > 120 else 0.0
                throttle = 1.0 if speed < due else -1.0 if speed > due + 250 else 0.0
                return Controls(throttle=throttle, steer=steer if flat > 120 else 0.0,
                                boost=self._boost and lined_up and speed < due - 400)
            return Controls(throttle=1.0, steer=steer, boost=self._boost and lined_up,
                            handbrake=abs(steer) == 1.0 and flat < 900)
        if self._air_ticks is None:
            return Controls(throttle=1.0, steer=steer)
        self._air_ticks += 1
        ticks = self._air_ticks
        if car.is_on_ground and ticks > 40:
            self._air_ticks = None
        if target[2] < 480 and snapshot.scenario.next_gate is not None:
            # A hop: hold the first jump, then a second one with the stick neutral if asked.
            second = self._jumps == 2 and 16 <= ticks < 22
            return Controls(throttle=1.0, jump=ticks < 12 or second)
        # A flight: the acceleration that takes the car to its cruising speed along the line to
        # the target, gravity taken off; the nose goes where it points, and the boost burns
        # while the nose is there and it asks for more than half of what the boost gives.
        line = offset / np.linalg.norm(offset)
        wanted = 2.5 * (self._cruise * line - velocity) + [0.0, 0.0, _GRAVITY]
        pitch, yaw, roll, boost = _flight(car, wanted)
        return Controls(throttle=1.0, pitch=pitch, yaw=yaw, roll=roll, jump=ticks < 24,
                        boost=boost)


def _flight(car, wanted: np.ndarray) -> tuple[float, float, float, bool]:
    """The pitch, yaw and roll that turn a flying car's nose along ``wanted``, the acceleration
    it is to have, wheels down; and whether to boost: while the nose is there and ``wanted``
    is more than half of what the boost gives."""
    size = float(np.linalg.norm(wanted))
    lead = wanted / size
    angular = np.asarray(car.angular_velocity, float)
    pitch_error = math.asin(_clamp(lead @ car.up))
    yaw_error = math.asin(_clamp(lead @ car.right))
    # Pitch up turns the car against its right axis, and a roll against its forward one.
    pitch = _clamp(4.0 * pitch_error + 0.9 * (angular @ car.right))
    yaw = _clamp(4.0 * yaw_error - 0.9 * (angular @ car.up))
    roll = _clamp(-2.0 * car.roll + 0.5 * (angular @ car.forward))
    return pitch, yaw, roll, bool(lead @ car.forward > 0.8 and size > _BOOST / 2)


def _ball_after(ball, seconds: float) -> np.ndarray:
    """Where the ball will be in ``seconds`` if nothing touches it: where it is, if it hangs
    still in the air; else along its fall, with its bounces off the floor (roughly: a bounce
    keeps 0.6 of its speed up and 0.8 of its speed over the floor), walls left out."""
    position = np.asarray(ball.position, float).copy()
    velocity = np.asarray(ball.velocity, float).copy()
    if not velocity.any():
        return position
    floor = 93.15
    for _ in range(8):
        # The time to the floor: floor = z + vz t - g/2 t^2.
        root = velocity[2] ** 2 + 2.0 * _GRAVITY * max(position[2] - floor, 0.0)
        to_floor = (velocity[2] + math.sqrt(root)) / _GRAVITY
        step = min(seconds, to_floor)
        position += velocity * step + [0.0, 0.0, -0.5 * _GRAVITY * step * step]
        velocity[2] -= _GRAVITY * step
        seconds -= step
        if seconds <= 1e-9:
            break
        position[2] = floor
        velocity *= [0.8, 0.8, -0.6]
        if velocity[2] < 60.0:                  # It rolls from here on.
            position += velocity * [1.0, 1.0, 0.0] * seconds
            break
    return position


class AerialShot:
    """Meets a ball in the air and knocks it at orange's goal. The point it hits from is
    behind the ball, on the line from the goal through where the ball will be; it gets there
    at the soonest moment its boost allows, which it works out again every step: the steady
    acceleration that takes it from where and how fast it is to that point at that moment is
    within what the boost gives. On the floor it drives at that point until a flight of at
    most ``max_flight`` seconds would do, and it is lined up: then it jumps, turns its nose
    along that acceleration and burns. After the hit it levels out to land on its wheels, and
    leaves the ball alone.

    :param behind: how far behind the ball's centre the point it flies at is, uu.
    :param max_flight: the longest flight it takes off for, seconds.
    :param jumps: 1, or 2 for a second jump on the way up (a fast aerial).
    :param aim_height: how high in the goal it sends the ball, uu.
    :param effort: how much of the boost's acceleration a flight may count on, of 1.
    :param ground_speed: the speed it drives at before it takes off, uu/s.
    :param wait: the steps it stands still before it sets off: for a ball that takes its time.
    """

    def __init__(self, behind: float = 100.0, max_flight: float = 1.8, jumps: int = 1,
                 aim_height: float = 300.0, effort: float = 1.0,
                 ground_speed: float = 1800.0, wait: int = 0) -> None:
        if jumps not in (1, 2):
            raise ValueError("jumps: 1 or 2")
        self._behind, self._max_flight, self._jumps = behind, max_flight, jumps
        self._aim_height, self._effort, self._ground_speed = aim_height, effort, ground_speed
        self._wait = wait
        self._step = -1
        self._air_steps: int | None = None
        self._flight_left: float | None = None
        self._hit = False

    def _point(self, ball, seconds: float) -> np.ndarray:
        """The point to be at in ``seconds``: behind the ball as it will be, from the goal."""
        centre = _ball_after(ball, seconds)
        to_goal = _ORANGE_GOAL * [1.0, 1.0, 0.0] + [0.0, 0.0, self._aim_height] - centre
        return centre - self._behind * to_goal / np.linalg.norm(to_goal)

    def _needed(self, ball, position, velocity, seconds: float) -> np.ndarray:
        """The steady acceleration, gravity made up for, that takes the car to its point in
        ``seconds``."""
        return (2.0 * (self._point(ball, seconds) - position - velocity * seconds)
                / (seconds * seconds) + [0.0, 0.0, _GRAVITY])

    def _soonest(self, ball, position, velocity, moments) -> float | None:
        """The first of ``moments`` (seconds from now) the boost can make, or None."""
        most = self._effort * _BOOST
        for seconds in moments:
            if float(np.linalg.norm(self._needed(ball, position, velocity, seconds))) <= most:
                return float(seconds)
        return None

    def controls(self, snapshot) -> Controls:
        self._step += 1
        car, ball = snapshot.car(PLAYER), snapshot.ball
        position = np.asarray(car.position, float)
        velocity = np.asarray(car.velocity, float)
        self._hit = self._hit or car.touched_ball
        if self._hit:
            if car.is_on_ground:
                return Controls()
            # Nose level along the way it goes, wheels down, to come down on them.
            ahead = velocity * [1.0, 1.0, 0.0]
            ahead = ahead if ahead.any() else np.asarray(car.forward, float) * [1.0, 1.0, 0.0]
            pitch, yaw, roll, _ = _flight(car, ahead / np.linalg.norm(ahead))
            return Controls(pitch=pitch, yaw=yaw, roll=roll)
        if self._step < self._wait:
            return Controls()
        if self._air_steps is None:
            # On the floor: at the point as it will be when the car is under it; and up, once
            # a short enough flight would get there, with what the jumps give on the way up.
            seconds = 0.0
            for _ in range(5):
                target = self._point(ball, seconds)
                flat = float(np.linalg.norm((target - position)[:2]))
                seconds = min(flat / max(float(np.linalg.norm(velocity)), self._ground_speed),
                              4.0)
            steer, flat = _steer_at(car, target)
            lined_up = abs(steer) < 0.15
            if car.is_on_ground and lined_up and target[2] > 200:
                lifted = velocity + [0.0, 0.0, 300.0 * self._jumps + 150.0]
                flight = self._soonest(ball, position, lifted,
                                       np.arange(0.3, self._max_flight + 1e-9, 0.05))
                if flight is not None:
                    self._air_steps, self._flight_left = 0, flight
                    return Controls(throttle=1.0, jump=True, pitch=1.0)
            forward = float(velocity @ car.forward)
            return Controls(throttle=1.0 if forward < self._ground_speed else 0.0, steer=steer,
                            boost=lined_up and forward < self._ground_speed - 300)
        self._air_steps += 1
        steps = self._air_steps
        if car.is_on_ground and steps > 30:
            self._air_steps = None              # Missed and down again: another go.
            return Controls(throttle=1.0)
        # The moment of the hit, from the one worked out a step ago: the soonest that can be
        # made now, near it; else the one that asks the least.
        around = max(self._flight_left - 1 / 60, 1 / 60)
        near = [around + shift / 60 for shift in range(-4, 5) if around + shift / 60 > 0.04]
        flight = self._soonest(ball, position, velocity, near)
        if flight is None:
            flight = min(near + [around + 0.25, around + 0.5], key=lambda seconds: float(
                np.linalg.norm(self._needed(ball, position, velocity, seconds))))
        self._flight_left = flight
        needed = self._needed(ball, position, velocity, flight)
        if flight < 0.12:
            # Too near for the sum to mean much: nose at the point, and on.
            needed = self._point(ball, flight) - position
        pitch, yaw, roll, _ = _flight(car, needed)
        size = float(np.linalg.norm(needed))
        # The boost burns once the nose is where it has to push: sooner, it would only
        # drive the car on under the ball.
        boost = needed @ car.forward > 0.9 * size and size > 0.5 * _BOOST
        if self._jumps == 2:
            # A second jump with the stick let go, or it would be a dodge.
            if steps == 12:
                return Controls(throttle=1.0, boost=boost)
            if steps in (13, 14):
                return Controls(throttle=1.0, boost=boost, jump=True)
        return Controls(throttle=1.0, pitch=pitch, yaw=yaw, roll=roll, boost=bool(boost),
                        jump=steps < 12)


def _steer_at(car, target) -> tuple[float, float]:
    """The steer that turns ``car`` at ``target``, and how far off it is over the floor."""
    offset = np.asarray(target, float) - np.asarray(car.position, float)
    return (_clamp(3.0 * math.atan2(offset @ car.right, offset @ car.forward)),
            math.hypot(offset[0], offset[1]))


def _on_the_roof(snapshot) -> tuple[float, float, float, float]:
    """Where the ball is over the car, along its forward and right axes, and how fast it moves
    over it along each."""
    car = snapshot.car(PLAYER)
    offset = np.asarray(snapshot.ball.position, float) - np.asarray(car.position, float)
    drift = np.asarray(snapshot.ball.velocity, float) - np.asarray(car.velocity, float)
    return (float(offset @ car.forward), float(offset @ car.right),
            float(drift @ car.forward), float(drift @ car.right))


class Script:
    """A driver that goes by the steps since the attempt began: a mechanic done by rote, from
    the scenario's own start. ``step`` counts the controls it has given."""

    def __init__(self) -> None:
        self.step = -1

    def controls(self, snapshot) -> Controls:
        self.step += 1
        return self.at(self.step, snapshot)

    def at(self, step: int, snapshot) -> Controls:
        raise NotImplementedError


class DriveAtBall(Script):
    """Drives at the ball, on the floor and up a wall alike, slower through a sharp turn."""

    def at(self, step, snapshot):
        steer, _ = _steer_at(snapshot.car(PLAYER), snapshot.ball.position)
        return Controls(throttle=1.0 if abs(steer) < 1.0 else 0.3, steer=steer)


class Straight(Script):
    """Holds the throttle at ``throttle``, backward below zero, and the boost if ``boost``,
    and leaves the stick alone: a car that drives off as it stands. With ``and_back`` it
    holds the throttle the other way once it has passed a gate, without boost: through the
    ring, a stop, and back through it."""

    def __init__(self, throttle: float = 1.0, boost: bool = False,
                 and_back: bool = False) -> None:
        super().__init__()
        self._throttle, self._boost, self._and_back = throttle, boost, and_back

    def at(self, step, snapshot):
        if self._and_back and snapshot.scenario.gates_passed:
            return Controls(throttle=-self._throttle)
        return Controls(throttle=self._throttle, boost=self._boost)


class DriftTurn(Script):
    """Turns at the next gate at full throttle, the powerslide held for as long as the gate is
    more than ``slide_past`` degrees off its nose; with ``slide`` False it never holds it."""

    def __init__(self, slide_past: float = 25.0, slide: bool = True) -> None:
        super().__init__()
        self._past, self._slide = math.radians(slide_past), slide

    def at(self, step, snapshot):
        car, gate = snapshot.car(PLAYER), snapshot.scenario.next_gate
        if gate is None:
            return Controls(throttle=1.0)
        offset = np.asarray(gate.position, float) - np.asarray(car.position, float)
        off_nose = math.atan2(offset @ car.right, offset @ car.forward)
        return Controls(throttle=1.0, steer=_clamp(3.0 * off_nose),
                        handbrake=self._slide and abs(off_nose) > self._past)


class Hop(Script):
    """Drives at the next gate and jumps ``within`` uu of it, the button held; with ``jumps``
    2 it lets go and presses again in the air, the stick left alone."""

    def __init__(self, within: float = 700.0, jumps: int = 1) -> None:
        super().__init__()
        self._within, self._jumps, self._jumped_at = within, jumps, None

    def at(self, step, snapshot):
        car, gate = snapshot.car(PLAYER), snapshot.scenario.next_gate
        if gate is None:
            return Controls(throttle=1.0)
        steer, distance = _steer_at(car, gate.position)
        if self._jumped_at is None:
            if distance > self._within:
                return Controls(throttle=1.0, steer=steer)
            self._jumped_at = step
        since = step - self._jumped_at
        return Controls(throttle=1.0, jump=since < 12 or (self._jumps == 2 and 16 <= since < 22))


class FrontFlip(Script):
    """Drives off, jumps, lets the button go and jumps again with the stick pushed forward:
    a dodge, which flips the car. With ``stick`` False the stick is left alone: a double
    jump."""

    def __init__(self, stick: bool = True) -> None:
        super().__init__()
        self._stick = stick

    def at(self, step, snapshot):
        if 20 <= step < 24:
            return Controls(throttle=1.0, jump=True)
        if step in (27, 28):
            return Controls(throttle=1.0, jump=True, pitch=-1.0 if self._stick else 0.0)
        return Controls(throttle=1.0)


class Upright(Script):
    """In the air, rolls and tilts the car until its wheels are under it, and holds it
    there."""

    def at(self, step, snapshot):
        car = snapshot.car(PLAYER)
        if car.is_on_ground:
            return Controls()
        spin = np.asarray(car.angular_velocity, float)
        # Rolling right lowers the right side; upside down, any way round will do.
        lean = float(car.right[2]) if car.up[2] > 0 else math.copysign(1.0, car.right[2] or 1.0)
        return Controls(roll=_clamp(3.0 * lean - 0.5 * float(spin @ car.forward)),
                        pitch=_clamp(-3.0 * float(car.forward[2])
                                     + 0.5 * float(spin @ car.right)))


class DodgeShot(Script):
    """Drives at the ball and flips forward into it from ``dodge_within`` uu."""

    def __init__(self, dodge_within: float = 320.0) -> None:
        super().__init__()
        self._within, self._jumped_at = dodge_within, None

    def at(self, step, snapshot):
        steer, distance = _steer_at(snapshot.car(PLAYER), snapshot.ball.position)
        if self._jumped_at is None and distance < self._within:
            self._jumped_at = step
        if self._jumped_at is None:
            return Controls(throttle=1.0, steer=steer)
        since = step - self._jumped_at
        if since < 3:
            return Controls(throttle=1.0, jump=True)
        if since in (4, 5):
            return Controls(throttle=1.0, jump=True, pitch=-1.0)
        return Controls(throttle=1.0, steer=steer if since > 60 else 0.0)


class HalfFlip(Script):
    """Reverses, flips backward, cancels the flip a quarter of a second in and rolls onto its
    wheels; ``cancel`` False leaves the backflip to turn."""

    def __init__(self, cancel: bool = True) -> None:
        super().__init__()
        self._cancel = cancel

    def at(self, step, snapshot):
        if step < 20:
            return Controls(throttle=-1.0)
        if step < 23:
            return Controls(throttle=-1.0, jump=True)
        since = step - 24                       # steps since the dodge
        if since < 0:
            return Controls(throttle=-1.0)
        if since < 15 or not self._cancel:
            return Controls(throttle=-1.0, jump=since < 2, pitch=1.0)
        return Controls(throttle=1.0, boost=since >= 28, pitch=-1.0 if since < 38 else 0.0,
                        roll=1.0 if 28 <= since < 58 else 0.0)


class Wavedash(Script):
    """A small hop with the nose up, and a forward dodge just before the wheels come down;
    ``dodge_below`` is how low the car is when it dodges."""

    def __init__(self, dodge_below: float = 45.0) -> None:
        super().__init__()
        self._below, self._dodged_at = dodge_below, None

    def at(self, step, snapshot):
        car = snapshot.car(PLAYER)
        if step < 10:
            return Controls(throttle=1.0)
        if step < 12:
            return Controls(throttle=1.0, jump=True)
        if self._dodged_at is None:
            if step > 14 and car.velocity[2] < 0 and car.position[2] < self._below:
                self._dodged_at = step
            else:
                return Controls(throttle=1.0, pitch=0.6 if step < 24 else 0.0)
        return Controls(throttle=1.0, jump=step < self._dodged_at + 2,
                        pitch=-1.0 if step < self._dodged_at + 2 else 0.0)


class Aerial(Script):
    """Jumps with the nose pulled up and the boost on, then flies nose first at the ball;
    ``second_jump_at`` is the step of a second jump, stick let go, or None for none."""

    def __init__(self, second_jump_at: int | None = 13, cruise: float = 1700.0) -> None:
        super().__init__()
        self._second, self._cruise = second_jump_at, cruise

    def at(self, step, snapshot):
        car = snapshot.car(PLAYER)
        offset = np.asarray(snapshot.ball.position, float) - np.asarray(car.position, float)
        wanted = (1.5 * (self._cruise * offset / np.linalg.norm(offset)
                         - np.asarray(car.velocity, float)) + [0.0, 0.0, _GRAVITY])
        lead = wanted / np.linalg.norm(wanted)
        angular = np.asarray(car.angular_velocity, float)
        pitch = _clamp(4.0 * math.asin(_clamp(lead @ car.up)) + 0.9 * (angular @ car.right))
        yaw = _clamp(4.0 * math.asin(_clamp(lead @ car.right)) - 0.9 * (angular @ car.up))
        roll = _clamp(-2.0 * car.roll + 0.5 * (angular @ car.forward))
        boost = bool(lead @ car.forward > 0.7) or step < 20
        if self._second is not None:
            if self._second <= step < self._second + 2:
                return Controls(throttle=1.0, boost=boost, jump=True)
            if step == self._second - 1:
                return Controls(throttle=1.0, boost=boost, pitch=pitch)
        held = step < (12 if self._second is None else min(12, self._second - 1))
        return Controls(throttle=1.0, boost=boost, jump=held, pitch=pitch if step else 1.0,
                        yaw=yaw, roll=roll)


class Carry(Script):
    """Keeps the ball on the roof: speeds up as the ball rolls forward and steers under it,
    toward the next gate if there is one, which also brings it under a ball that falls ahead of
    it. With ``flick_at`` it jumps on that step and flips forward under the ball."""

    def __init__(self, flick_at: int | None = None) -> None:
        super().__init__()
        self._flick_at = flick_at

    def at(self, step, snapshot):
        car = snapshot.car(PLAYER)
        ahead, beside, drift_ahead, drift_beside = _on_the_roof(snapshot)
        if self._flick_at is not None and step >= self._flick_at:
            since = step - self._flick_at
            return Controls(throttle=1.0, jump=since < 12 or since in (14, 15),
                            pitch=-1.0 if since in (14, 15) else 0.0)
        steer = 0.02 * beside + 0.01 * drift_beside
        gate = snapshot.scenario.next_gate
        if gate is not None:
            to_gate = np.asarray(gate.position, float) - np.asarray(car.position, float)
            steer += 0.6 * math.atan2(to_gate @ car.right, to_gate @ car.forward)
        return Controls(throttle=_clamp(0.03 * (ahead - 15.0) + 0.01 * drift_ahead),
                        steer=_clamp(steer))


class SpeedFlip(Script):
    """Boosts off, jumps, dodges ``degrees`` off straight ahead and pulls the stick back at once
    to cancel the flip; then drives at the ball or the next gate, if there is one. With
    ``cancel`` False the flip is left to turn; with ``flip`` False it only drives."""

    def __init__(self, degrees: float = 31.0, cancel: bool = True, flip: bool = True) -> None:
        super().__init__()
        ahead, aside = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        self._pitch, self._yaw = -ahead / max(ahead, aside), aside / max(ahead, aside)
        self._cancel, self._flip = cancel, flip

    def at(self, step, snapshot):
        car = snapshot.car(PLAYER)
        if self._flip and 20 <= step < 23:
            return Controls(throttle=1.0, boost=True, jump=True)
        if self._flip and step in (24, 25):
            return Controls(throttle=1.0, boost=True, jump=True, pitch=self._pitch,
                            yaw=self._yaw)
        if self._flip and 26 <= step < 66:
            return Controls(throttle=1.0, boost=True, pitch=1.0 if self._cancel else 0.0)
        steer = 0.0
        gate = snapshot.scenario.next_gate
        has_ball = snapshot.scenario.scenario.ball is not None
        target = (gate.position if gate is not None
                  else snapshot.ball.position if has_ball else None)
        if target is not None and step >= 66 or not self._flip and target is not None:
            steer, _ = _steer_at(car, target)
        if car.is_on_ground:
            return Controls(throttle=1.0, boost=True, steer=steer)
        return Controls(throttle=1.0, boost=True, yaw=steer, roll=_clamp(-2.0 * car.roll))


def analog_action(controls: Controls) -> np.ndarray:
    """``controls`` as an analog action of the env: what a player's controller would hold."""
    stick_x = controls.steer if controls.steer else controls.yaw
    return np.array([max(controls.throttle, 0.0), max(-controls.throttle, 0.0), stick_x,
                     controls.pitch, controls.jump, controls.boost, controls.handbrake, 0.0,
                     controls.roll < -0.5, controls.roll > 0.5], np.float32)


def digital_action(controls: Controls) -> np.ndarray:
    """``controls`` as a digital action of the env, its 12 buttons: a trigger or a side of the
    stick is held from half its travel, and then counts as pushed all the way.
    :class:`Taps` gives a driver's controls step after step this way."""
    stick_x = controls.steer if controls.steer else controls.yaw
    pressed = np.zeros(len(Button), np.int8)
    for button, held in (
            (Button.THROTTLE, controls.throttle > 0.5), (Button.REVERSE, controls.throttle < -0.5),
            (Button.STICK_LEFT, stick_x < -0.5), (Button.STICK_RIGHT, stick_x > 0.5),
            (Button.STICK_UP, controls.pitch < -0.5), (Button.STICK_DOWN, controls.pitch > 0.5),
            (Button.JUMP, controls.jump), (Button.BOOST, controls.boost),
            (Button.POWERSLIDE, controls.handbrake),
            (Button.AIR_ROLL_LEFT, controls.roll < -0.5),
            (Button.AIR_ROLL_RIGHT, controls.roll > 0.5)):
        pressed[button] = held
    return pressed


#: The steps a button of :class:`Taps` stays as it is, at least: the stick's sides and the
#: air roll, and the triggers. A car at rest does not set off on a throttle of one step, so
#: the triggers' taps are longer. Every example of soccar-gym's packs passes its scenario
#: with these.
STICK_TAP_STEPS, TRIGGER_TAP_STEPS = 2, 3


class Taps:
    """Gives a driver's controls with buttons alone, as a player on a keyboard has them: where
    the driver asks for a part of a trigger's or the stick's travel, it taps, so that the
    button is held for that part of the time. Each of the throttle, the stick's two axes and
    the roll keeps the count of what it was asked for and what it gave, and holds its button
    while it owes half a step or more. One per attempt.
    """

    def __init__(self) -> None:
        self._owed = dict.fromkeys(("throttle", "stick_x", "stick_y", "roll"), 0.0)
        self._held = dict.fromkeys(self._owed, 0.0)
        self._asked = dict.fromkeys(self._owed, 0.0)
        self._shortest = (dict.fromkeys(self._owed, STICK_TAP_STEPS)
                          | {"throttle": TRIGGER_TAP_STEPS})
        self._for = dict(self._shortest)

    def _tap(self, axis: str, asked: float) -> float:
        """What ``axis`` holds this step, -1, 0 or 1, asked for ``asked`` of its travel."""
        if asked * self._asked[axis] <= 0:
            self._owed[axis] = 0.0              # Another way, or nothing: the count starts over.
        self._asked[axis] = asked
        way = float(np.sign(asked))
        # What it owes is counted the way it is asked: below zero, it has held for too long.
        owed = self._owed[axis] + abs(asked)
        wants = way if owed >= 0.5 else 0.0
        if wants != self._held[axis] and self._for[axis] >= self._shortest[axis]:
            self._held[axis], self._for[axis] = wants, 0
        self._for[axis] += 1
        self._owed[axis] = owed - (self._held[axis] == way != 0.0)
        return self._held[axis]

    def action(self, controls: Controls) -> np.ndarray:
        """``controls`` for this step as a digital action of the env, its 12 buttons."""
        stick_x = controls.steer if controls.steer else controls.yaw
        return digital_action(Controls(
            throttle=self._tap("throttle", controls.throttle),
            steer=self._tap("stick_x", stick_x), pitch=self._tap("stick_y", controls.pitch),
            roll=self._tap("roll", controls.roll), jump=controls.jump, boost=controls.boost,
            handbrake=controls.handbrake))


#: A recording's columns: a step's :class:`~soccar_gym.controls.Controls`, in this order.
RECORDED_FIELDS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")


class Recorded:
    """The controls of an attempt that was played, given again step by step:
    ``demo = { driver = "recorded", file = "examples/pack.npz", take = "shot-05" }``. The
    attempt has to start as the recorded one did, so the scenario's start must not vary.

    :ivar file: the file of recordings (:func:`write_takes`). In a pack's file it is given
        relative to that file's folder.
    :ivar take: the recording's name in the file.
    :ivar by: who was recorded, to say so; "" if nobody is named.
    """

    def __init__(self, file: str, take: str, by: str = "") -> None:
        if not all(isinstance(value, str) for value in (file, take, by)) or not file or not take:
            raise ValueError("file, take and by are text, and a file and a take are named")
        self.file, self.take, self.by = file, take, by
        self._steps: np.ndarray | None = None
        self._step = 0

    @classmethod
    def of(cls, steps: Sequence[Controls], by: str = "") -> Recorded:
        """A recording that is not in a file yet."""
        recorded = cls("(not in a file)", "(not in a file)", by)
        recorded._steps = controls_array(steps)
        return recorded

    def controls(self, snapshot) -> Controls:
        if self._steps is None:
            self._steps = read_take(self.file, self.take)
        if self._step >= len(self._steps):
            return Controls()                 # Past its end: the car is let go.
        row = self._steps[self._step]
        self._step += 1
        return Controls(*(float(value) for value in row[:5]), *(bool(value) for value in row[5:]))


def controls_array(steps: Sequence[Controls]) -> np.ndarray:
    """``steps`` as a recording: a row a step, a column for each of :data:`RECORDED_FIELDS`."""
    return np.array([[getattr(controls, name) for name in RECORDED_FIELDS]
                     for controls in steps], np.float32).reshape(len(steps), len(RECORDED_FIELDS))


def read_take(file: str | Path, take: str) -> np.ndarray:
    """The recording ``take`` of ``file``.

    :raises ValueError: there is no such file, it is not one of recordings, or has no such one.
    """
    try:
        with np.load(file, allow_pickle=False) as takes:
            steps = takes[take]
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"demo: the recording {take!r} cannot be read from {file}: "
                         f"{error}") from None
    if steps.ndim != 2 or steps.shape[1] != len(RECORDED_FIELDS) or steps.dtype.kind != "f":
        raise ValueError(f"demo: {take!r} of {file} is not a recording of controls")
    return steps


def write_takes(file: str | Path, takes: Mapping[str, np.ndarray]) -> None:
    """Add ``takes``, recordings by name, to ``file``, in place of those of the same names."""
    file = Path(file)
    kept: dict[str, np.ndarray] = {}
    if file.is_file():
        with np.load(file, allow_pickle=False) as before:
            kept = {name: before[name] for name in before.files}
    kept.update({name: np.asarray(steps, np.float32) for name, steps in takes.items()})
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_name(file.name + ".partial")
    with open(partial, "wb") as out:
        np.savez_compressed(out, **kept)
    os.replace(partial, file)


class BotAtTheWheel:
    """A built-in bot as a scenario's example: ``demo = { driver = "beast" }``. The attempt's
    simulation has it drive the player's car; it gives no controls from a snapshot.

    :ivar bot: the bot's name, one of :data:`BOT_DRIVERS`.
    """

    def __init__(self, bot: str) -> None:
        self.bot = bot

    def controls(self, snapshot) -> Controls:
        raise ValueError(f"{self.bot} reads the match as bots do, not a snapshot: play its "
                         f"example with Demonstration, or the env's reset option demonstrate")


#: The drivers a scenario's ``demo`` can name.
DRIVERS: Mapping[str, type] = {
    "pilot": Pilot, "drive_at_ball": DriveAtBall, "dodge_shot": DodgeShot,
    "straight": Straight, "drift_turn": DriftTurn, "hop": Hop, "front_flip": FrontFlip,
    "upright": Upright,
    "half_flip": HalfFlip, "wavedash": Wavedash, "aerial": Aerial, "carry": Carry,
    "speed_flip": SpeedFlip, "aerial_shot": AerialShot, "recorded": Recorded,
}
#: The built-in bots a scenario's ``demo`` can name as well, which take no parameters.
BOT_DRIVERS = ("beast",)


def make_driver(demo: Mapping[str, Any]) -> Driver:
    """The driver ``demo`` names, with its parameters.

    :param demo: ``{"driver": name}`` and the driver's parameters by name.
    :raises ValueError: no such driver, or it takes no such parameters.
    """
    parameters = dict(demo)
    name = parameters.pop("driver", None)
    if name in BOT_DRIVERS:
        if parameters:
            raise ValueError(f"demo: driver {name!r} takes no {sorted(parameters)}")
        return BotAtTheWheel(name)
    if name not in DRIVERS:
        raise ValueError(f"demo: driver {name!r} is not one of {[*DRIVERS, *BOT_DRIVERS]}")
    try:
        inspect.signature(DRIVERS[name]).bind(**parameters)
        return DRIVERS[name](**parameters)
    except (TypeError, ValueError) as error:
        raise ValueError(f"demo: driver {name!r}: {error}") from None


def driver_for(scenario: Scenario) -> Driver | None:
    """A new driver that demonstrates ``scenario``, or None if it names none."""
    return None if scenario.demo is None else make_driver(scenario.demo)


class Demonstration:
    """An attempt at a scenario with its example at the wheel, from the scenario's start.

    :ivar simulation: the attempt's simulation.
    :raises ValueError: the scenario has no example.
    """

    def __init__(self, scenario: Scenario, driver: Driver | None = None,
                 **attempt: Any) -> None:
        """:param driver: who drives in place of the scenario's own example."""
        from .attempt import attempt_simulation        # RocketSim, which reading a pack needs not.
        driver = driver_for(scenario) if driver is None else driver
        if driver is None:
            raise ValueError(f"scenario {scenario.name} has no example")
        if isinstance(driver, BotAtTheWheel):
            self._driver = None
            self.simulation = attempt_simulation(scenario, client_cars=(),
                                                 bots={PLAYER: driver.bot}, start="now",
                                                 **attempt)
        else:
            self._driver = driver
            self.simulation = attempt_simulation(scenario, start="now", **attempt)

    def step(self) -> None:
        """Play one step."""
        if self._driver is None:
            self.simulation.step({})
        else:
            self.simulation.step({PLAYER: self._driver.controls(self.simulation.snapshot())})

    def play(self, steps: int = 6000):
        """Play until the attempt ends, ``steps`` at most; how it stands then
        (:class:`~soccar_gym.scenarios.rules.ScenarioStatus`)."""
        for _ in range(steps):
            if self.simulation.has_ended:
                break
            self.step()
        return self.simulation.snapshot().scenario
