"""A scripted driver for the tests: it drives or flies the player's car at a point, crudely.

It shows that a scenario can be passed from its start, not how well it can be played.
"""

from __future__ import annotations

import math

import numpy as np

from soccar_gym.controls import Controls
from soccar_gym.scenarios import PLAYER

_GRAVITY, _BOOST = 650.0, 991.67
_ORANGE_GOAL = np.array([0.0, 5120.0, 93.0])


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


class Pilot:
    """Steers at the next gate, or at the ball, or behind the ball toward a goal; leaves the
    floor when its target is too high to drive through.

    :param aim: ``"target"`` (the next gate, else the ball), ``"shot"`` (through the ball,
        toward orange's goal, once the ball is before the goal if it rolls there) or
        ``"block"`` (wait where the ball's path crosses a line a little ahead of the car).
    :param jumps: how many jumps a low target gets: 1 or 2.
    :param cruise: the speed it flies at, uu/s.
    """

    def __init__(self, aim: str = "target", jumps: int = 1, cruise: float = 1100.0,
                 fly_within: float = 2400.0) -> None:
        self._aim, self._jumps, self._cruise = aim, jumps, cruise
        self._fly_within = fly_within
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
                                boost=lined_up and speed < due - 400)
            return Controls(throttle=1.0, steer=steer, boost=lined_up,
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
        size = float(np.linalg.norm(wanted))
        lead = wanted / size
        angular = np.asarray(car.angular_velocity, float)
        pitch_error = math.asin(_clamp(lead @ car.up))
        yaw_error = math.asin(_clamp(lead @ car.right))
        # Pitch up turns the car against its right axis, and a roll against its forward one.
        pitch = _clamp(4.0 * pitch_error + 0.9 * (angular @ car.right))
        yaw = _clamp(4.0 * yaw_error - 0.9 * (angular @ car.up))
        roll = _clamp(-2.0 * car.roll + 0.5 * (angular @ car.forward))
        return Controls(throttle=1.0, pitch=pitch, yaw=yaw, roll=roll, jump=ticks < 24,
                        boost=lead @ car.forward > 0.8 and size > _BOOST / 2)


def analog_action(controls: Controls) -> np.ndarray:
    """``controls`` as an analog action of the env: what a player's controller would hold."""
    stick_x = controls.steer if controls.steer else controls.yaw
    return np.array([max(controls.throttle, 0.0), max(-controls.throttle, 0.0), stick_x,
                     controls.pitch, controls.jump, controls.boost, controls.handbrake, 0.0,
                     controls.roll < -0.5, controls.roll > 0.5], np.float32)


def fly(simulation, pilot: Pilot, steps: int = 3000):
    """Play ``simulation`` with ``pilot`` at the player's car until it ends; its last snapshot."""
    snapshot = simulation.snapshot()
    for _ in range(steps):
        if simulation.has_ended:
            break
        simulation.step({PLAYER: pilot.controls(snapshot)})
        snapshot = simulation.snapshot()
    return snapshot
