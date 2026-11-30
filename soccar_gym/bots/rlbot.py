"""What a bot written for RLBot reads and gives back, built from a soccar match.

RLBot is the framework the community's Rocket League bots are written for. It runs beside the
game, so a bot's code cannot use it here; these classes stand in for the parts of RLBot's
version 5 a bot's own code touches: the packet it reads each step (:func:`game_packet`), the
field's boost pads (:func:`field_info`), the ball's path ahead, the controls it gives back, and
the base class it is written on (:class:`Bot`). They hold what the bots shipped here read, by
RLBot's names and in its units and order, not RLBot's whole interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..controls import Controls
from ..match import Phase, Team
from . import BotView

#: How long after a jump a car can still dodge (s), as RLBot counts it.
DODGE_SECONDS = 1.25
_PHASES = {}


class MatchPhase(Enum):
    """Where RLBot says a match is."""

    Inactive = 0
    Countdown = 1
    Kickoff = 2
    Active = 3
    GoalScored = 4
    Replay = 5
    Paused = 6
    Ended = 7


_PHASES.update({Phase.COUNTDOWN: MatchPhase.Countdown, Phase.KICKOFF: MatchPhase.Kickoff,
                Phase.PLAY: MatchPhase.Active, Phase.GOAL: MatchPhase.GoalScored,
                Phase.ENDED: MatchPhase.Ended})


class AirState(Enum):
    """What RLBot says of a car's wheels and jumps."""

    OnGround = 0
    Jumping = 1
    DoubleJumping = 2
    Dodging = 3
    InAir = 4


class TileDamageLevel(Enum):
    """A dropshot tile's damage; soccar has no tiles."""

    Pristine = 0
    Damaged = 1
    Destroyed = 2


@dataclass
class Vector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Rotator:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass
class Physics:
    location: Vector3
    velocity: Vector3
    angular_velocity: Vector3
    rotation: Rotator


@dataclass
class ControllerState:
    """The controls a bot gives back."""

    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False
    use_item: bool = False


@dataclass
class PlayerInfo:
    physics: Physics
    team: int
    name: str
    boost: float
    air_state: AirState
    dodge_timeout: float
    demolished_timeout: float
    is_supersonic: bool
    rumble_item: Any = None


@dataclass
class BallInfo:
    physics: Physics


@dataclass
class BoostPadState:
    is_active: bool
    timer: float


@dataclass
class MatchInfo:
    seconds_elapsed: float
    match_phase: MatchPhase
    frame_num: int


@dataclass
class GamePacket:
    """A match at one moment, as RLBot hands it to a bot."""

    players: list[PlayerInfo]
    balls: list[BallInfo]
    boost_pads: list[BoostPadState]
    match_info: MatchInfo


@dataclass
class BoostPad:
    location: Vector3
    is_full_boost: bool


@dataclass
class FieldInfo:
    boost_pads: list[BoostPad]


@dataclass
class PredictionSlice:
    physics: Physics
    game_seconds: float


@dataclass
class BallPrediction:
    slices: list[PredictionSlice]


class _Renderer:
    """RLBot draws a bot's debugging lines over the game. Here nothing is drawn: every method
    does nothing, and every colour is None."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("draw_") or name in ("begin_rendering", "end_rendering",
                                                 "create_color", "team_color"):
            return lambda *args, **kwargs: None
        return None


class Bot:
    """The class an RLBot bot is written on, as far as a bot's own code reads it: its place in
    the packet's players, its team (0 blue, 1 orange), its name, the field, the ball's path
    ahead, and a renderer that draws nothing."""

    def __init__(self, default_agent_id: str | None = None) -> None:
        self.agent_id = default_agent_id
        self.index, self.team, self.name = 0, 0, ""
        self.field_info: FieldInfo | None = None
        self.ball_prediction: BallPrediction | None = None
        self.renderer = _Renderer()

    def initialize(self) -> None:
        """Called once the bot knows its index, team and field."""

    def get_output(self, packet: GamePacket) -> ControllerState:
        """The controls for the packet's moment."""
        raise NotImplementedError


def _vector(vec) -> Vector3:
    return Vector3(vec.x, vec.y, vec.z)


def _physics(state) -> Physics:
    angle = state.rot_mat.as_angle()
    return Physics(_vector(state.pos), _vector(state.vel), _vector(state.ang_vel),
                   Rotator(angle.pitch, angle.yaw, angle.roll))


def _dodge_timeout(state) -> float:
    """Seconds a car can still dodge for: -1 on the ground or when no clock runs (it left the
    ground without a jump), 0 once its dodge is used or its time is up."""
    if state.is_on_ground or not state.has_jumped:
        return -1.0
    if state.has_double_jumped or state.has_flipped:
        return 0.0
    return max(0.0, DODGE_SECONDS - state.air_time_since_jump)


def _air_state(state) -> AirState:
    if state.is_on_ground:
        return AirState.OnGround
    if state.is_flipping:
        return AirState.Dodging
    if state.has_double_jumped:
        return AirState.DoubleJumping
    return AirState.Jumping if state.is_jumping else AirState.InAir


def game_packet(view: BotView) -> GamePacket:
    """``view`` as RLBot's packet: the players in the match's order of cars, one ball, the boost
    pads in RocketSim's order."""
    players = []
    for car in view.cars:
        state = view.car_states[car]
        left = view.match.respawn_ticks_left.get(car)
        players.append(PlayerInfo(
            _physics(state), 0 if car.team is Team.BLUE else 1, car.name, state.boost,
            _air_state(state), _dodge_timeout(state),
            -1.0 if left is None else left / view.ticks_per_second, state.is_supersonic))
    ball = view.ball
    ball_angle = ball.rot_mat.as_angle()
    ball_physics = Physics(_vector(ball.pos), _vector(ball.vel), _vector(ball.ang_vel),
                           Rotator(ball_angle.pitch, ball_angle.yaw, ball_angle.roll))
    pads = [BoostPadState(active, cooldown)
            for active, cooldown in zip(view.pads_active, view.pad_cooldowns, strict=True)]
    return GamePacket(players, [BallInfo(ball_physics)], pads,
                      MatchInfo(view.seconds, _PHASES[view.match.phase], view.tick))


def field_info(view: BotView) -> FieldInfo:
    """The field's boost pads, in the packet's order."""
    return FieldInfo([BoostPad(Vector3(*position), big) for position, big in view.pad_spots])


def ball_prediction(view: BotView, slices: int, ticks_per_slice: int) -> BallPrediction:
    """The ball's path from ``view``'s moment on, ``slices`` of them ``ticks_per_slice`` apart."""
    seconds_per_slice = ticks_per_slice / view.ticks_per_second
    zero = Rotator()
    return BallPrediction([
        PredictionSlice(Physics(_vector(state.pos), _vector(state.vel),
                                _vector(state.ang_vel), zero),
                        view.seconds + index * seconds_per_slice)
        for index, state in enumerate(view.predict_ball(slices, ticks_per_slice))])


def controls_from(controller: ControllerState) -> Controls:
    """A bot's controls as the match takes them, each stick and trigger within -1 to 1."""
    def axis(value: float) -> float:
        return 0.0 if not math.isfinite(value) else max(-1.0, min(1.0, float(value)))

    return Controls(throttle=axis(controller.throttle), steer=axis(controller.steer),
                    pitch=axis(controller.pitch), yaw=axis(controller.yaw),
                    roll=axis(controller.roll), jump=bool(controller.jump),
                    boost=bool(controller.boost), handbrake=bool(controller.handbrake))
