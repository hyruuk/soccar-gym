"""The camera behind the agent's car: Rocket League's car cam and ball cam.

The camera hangs behind the car and above it, on a rig that follows the car's heading. It
never rolls: the arena stays upright on the screen, and a car on a wall is seen on its side. Up
a wall, car cam swings around the car to stay behind it as its nose rises; in the air, it eases
back to level, and a car that flips nose over tail does not take it round. Ball cam turns the rig to face the ball instead of the car's heading, and swings
around the car to look up or down at it. Only the floor stops a swing: the camera stays above
it and tilts instead. It does pass behind a wall or above the ceiling, which the renderer then
draws see-through. The rig moves only in
:func:`advance_rig`, once per env step, so drawing a frame changes nothing.

Rocket League's world is left-handed: a car facing +y has its right toward -x. Directions here
keep RocketSim's ``forward``, ``right`` and ``up``, and the screen's right is the car's right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WORLD_UP = (0.0, 0.0, 1.0)
#: How fast the rig follows the car's heading, and its pitch on a surface, or eases back to
#: level in the air: the seconds to cover about two thirds of the way.
TURN_SECONDS = 0.08
SURFACE_PITCH_SECONDS = 0.12
AIR_PITCH_SECONDS = 0.6
#: At stiffness 0 the camera trails the car by this many seconds of its motion, so that it pulls
#: back at speed; at stiffness 1 it does not trail at all.
MOST_TRAIL_SECONDS = 0.05
#: A car that moves further than this in one step was placed (a kickoff, a respawn): the
#: camera jumps with it.
PLACED_DISTANCE = 500.0
#: A switch between car cam and ball cam takes this long at transition speed 1.
TRANSITION_SECONDS = 0.25
#: The camera looks up, at a high ball or up a wall, by swinging around the car, which keeps the
#: car where it is on the screen, as far as it can without coming nearer the floor than this
#: (uu); then by tilting, up to this many degrees more.
FLOOR_CLEARANCE = 20.0
TILT_LIMIT = 30.0


@dataclass(frozen=True)
class CameraSettings:
    """Rocket League's camera settings, in its units and within the ranges its settings menu
    allows; a player can bring their own. The defaults are values many players use, with the
    camera held rigidly behind the car.

    :ivar field_of_view: horizontal, in degrees (60 to 110).
    :ivar distance: behind the car (100 to 400 uu).
    :ivar height: above the car (40 to 200 uu).
    :ivar angle: the car cam's pitch, in degrees (-15 to 0); negative looks down.
    :ivar stiffness: how rigidly the camera follows the car (0 to 1); below 1 it trails the
        car, pulling back at speed.
    :ivar transition_speed: how fast it swings between car cam and ball cam (1 to 2).
    :raises ValueError: a setting is not a number in its range.
    """

    field_of_view: float = 110.0
    distance: float = 270.0
    height: float = 100.0
    angle: float = -3.0
    stiffness: float = 1.0
    transition_speed: float = 1.0

    def __post_init__(self) -> None:
        for name, (lowest, highest) in _SETTING_RANGES.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not lowest <= value <= highest:
                raise ValueError(f"camera {name} {value!r}: a number from {lowest} to {highest}")


_SETTING_RANGES = {"field_of_view": (60, 110), "distance": (100, 400), "height": (40, 200),
                   "angle": (-15, 0), "stiffness": (0, 1), "transition_speed": (1, 2)}


@dataclass(frozen=True)
class CameraRig:
    """The camera's moving state.

    :ivar anchor: the point the camera hangs behind: the car, or trailing it below full
        stiffness.
    :ivar forward: the rig's heading, level.
    :ivar pitch: how far up (positive) or down car cam looks, to stay behind the nose of a car
        on a wall, in radians.
    :ivar ball_cam: how far the rig has swung to ball cam: 0 is car cam, 1 ball cam.
    """

    anchor: tuple[float, float, float]
    forward: tuple[float, float, float]
    pitch: float
    ball_cam: float


@dataclass(frozen=True)
class Camera:
    """Where a frame is drawn from.

    :ivar position: the eye (uu).
    :ivar forward: the direction it looks.
    :ivar up: the screen's up, square to ``forward``.
    :ivar field_of_view: horizontal, in degrees.
    """

    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    field_of_view: float


def start_rig(car_position: np.ndarray, car_forward: np.ndarray, car_up: np.ndarray,
              ball_cam: bool) -> CameraRig:
    """A rig settled behind a car on the ground: heading where it heads."""
    forward = _level(car_forward)
    if forward is None:
        forward = _level(car_up)
    return CameraRig(tuple(np.asarray(car_position, float)), tuple(forward), 0.0,
                     1.0 if ball_cam else 0.0)


def advance_rig(rig: CameraRig, car_position: np.ndarray, car_forward: np.ndarray,
                car_on_ground: bool, ball_position: np.ndarray | None, ball_cam: bool,
                seconds: float, settings: CameraSettings,
                car_up: np.ndarray | None = None) -> CameraRig:
    """The rig ``seconds`` later, following the car and, on ball cam, turning to the ball.

    :param car_on_ground: whether the car stands on its wheels, on the floor, a wall or the
        ceiling.
    :param ball_position: the ball, or None while it is out of play.
    :param car_up: the car's up; None for a car that is upright. A car that is upside down in
        the air keeps the rig heading the way it was: see the comment in the body.
    """
    forward = np.array(rig.forward)
    # A nose that points nearly straight up or down has no steady heading: the steeper it
    # points, the less the rig follows where it heads.
    steadiness = math.hypot(float(car_forward[0]), float(car_forward[1]))
    heading = _level(car_forward)
    if heading is None:
        heading = forward
    elif (not car_on_ground and car_up is not None and car_up[2] < 0.0
          and float(heading @ forward) < 0.0):
        # Half-way through a front flip or a backflip the car is on its back, its nose
        # pointing where it came from. The rig does not swing round and back with it: of the
        # nose's heading and its opposite, an upside-down car in the air has the one nearer
        # the rig's own, which a car that rolled onto its back keeps and one that flipped
        # gets back as it comes round.
        heading = -heading
    step = seconds * settings.transition_speed / TRANSITION_SECONDS
    amount = rig.ball_cam + step if ball_cam else rig.ball_cam - step
    amount = 1.0 if amount > 1.0 - 1e-9 else 0.0 if amount < 1e-9 else amount  # no rounding residue
    to_ball = None if ball_position is None else _level(ball_position - car_position)
    if to_ball is not None and amount > 0.0:
        blended = _level(heading * (1.0 - amount) + to_ball * amount)
        heading = to_ball if blended is None else blended
        steadiness = steadiness * (1.0 - amount) + amount
    turned = _turned(forward, heading, _approach(seconds, TURN_SECONDS) * steadiness)
    if car_on_ground:
        nose = math.asin(max(-1.0, min(1.0, float(car_forward[2]))))
        pitch = rig.pitch + (nose - rig.pitch) * _approach(seconds, SURFACE_PITCH_SECONDS)
    else:
        pitch = rig.pitch * (1.0 - _approach(seconds, AIR_PITCH_SECONDS))
    anchor = np.array(rig.anchor)
    trail_seconds = (1.0 - settings.stiffness) * MOST_TRAIL_SECONDS
    if trail_seconds == 0.0 or np.linalg.norm(car_position - anchor) > PLACED_DISTANCE:
        anchor = np.asarray(car_position, float)
    else:
        anchor = anchor + (car_position - anchor) * _approach(seconds, trail_seconds)
    return CameraRig(tuple(anchor), tuple(turned), pitch, amount)


def camera_view(rig: CameraRig, car_position: np.ndarray, ball_position: np.ndarray | None,
                settings: CameraSettings) -> Camera:
    """The camera on ``rig`` behind the car at ``car_position``; on ball cam, looking up or down
    at the ball."""
    forward, up = np.array(rig.forward), np.array(WORLD_UP)
    elevation = rig.pitch
    if ball_position is not None and rig.ball_cam > 0.0:
        offset = ball_position - car_position
        to_ball = math.atan2(float(offset[2]),
                             max(math.hypot(float(offset[0]), float(offset[1])), 1.0))
        elevation += (to_ball - elevation) * rig.ball_cam
    # Swung up by an angle, the camera is lower by distance * sin(angle) - height * cos(angle).
    arm = math.hypot(settings.distance, settings.height)
    room = (rig.anchor[2] - FLOOR_CLEARANCE) / arm
    swing = min(elevation, math.atan2(settings.height, settings.distance)
                + math.asin(max(-1.0, min(1.0, room))))
    tilt = min(elevation - swing, math.radians(TILT_LIMIT))
    forward, up = _pitched(forward, up, swing)
    position = np.array(rig.anchor) - forward * settings.distance + up * settings.height
    # No further down than straight down, where the arena would turn upside down.
    look, screen_up = _pitched(forward, up, max(math.radians(settings.angle) + tilt,
                                                -math.pi / 2 - swing))
    return Camera(tuple(position), tuple(look), tuple(screen_up), settings.field_of_view)


def _pitched(forward: np.ndarray, up: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """``forward`` and ``up`` turned ``angle`` radians nose-up about their right."""
    return (forward * math.cos(angle) + up * math.sin(angle),
            up * math.cos(angle) - forward * math.sin(angle))


def _turned(forward: np.ndarray, heading: np.ndarray, share: float) -> np.ndarray:
    """``forward`` turned ``share`` of the way to ``heading``, the short way round; both level."""
    angle = share * math.atan2(float(forward[0] * heading[1] - forward[1] * heading[0]),
                               float(forward @ heading))
    return np.array([forward[0] * math.cos(angle) - forward[1] * math.sin(angle),
                     forward[0] * math.sin(angle) + forward[1] * math.cos(angle), 0.0])


def _approach(seconds: float, time_constant: float) -> float:
    """The share of the way an exponential follower covers in ``seconds``."""
    return 1.0 - math.exp(-seconds / time_constant)


def _level(vector: np.ndarray) -> np.ndarray | None:
    """``vector`` laid level, as a direction; None when it points straight up or down."""
    level = np.array([float(vector[0]), float(vector[1]), 0.0])
    length = float(np.linalg.norm(level))
    return None if length < 1e-6 else level / length
