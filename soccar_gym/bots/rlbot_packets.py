"""A soccar match as the messages RLBot's server sends a bot's program.

RLBot's server (version 5) tells a program the match's configuration, the field and the cars
it drives; then it sends the game's state every tick and, to a program that asked, the ball's
path ahead. :class:`MatchMessages` builds these from a match in RLBot's own types, the
``rlbot_flatbuffers`` package, filled as RLBot's server fills them (its ``GameStateToFlat``,
``DistributeFieldInfo``, ``AgentMapping`` and ``BallPredictor``):

- every car is a custom bot of the configuration, in the match's order, and a car's index is
  its place in that order;
- the boost pads go by y, then x, and a pad's timer is the seconds since it was picked up;
- a car that is not demolished has a demolished timeout of -1, and one that cannot dodge on a
  clock a dodge timeout of -1;
- a car's latest touch stays with it through a kickoff;
- after a goal, until the next countdown, there is no ball, and no path of it;
- no car's score sheet is kept: goals, saves and shots are zero. The teams' scores are the
  match's.

The pause after a goal is RLBot's ``GoalScored`` phase; a soccar match has no replay.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import RocketSim

try:
    import rlbot_flatbuffers as flat
except ImportError as error:
    raise ImportError("hosting RLBot bots needs RLBot's messages, the rlbot_flatbuffers "
                      "package: install soccar-gym[rlbot]. It is built for Linux x86_64 and "
                      "for Windows, not for a Mac.") from error

from ..arena_geometry import SoccarArenaDimensions
from ..engine import ROCKETSIM_CAR_CONFIGS
from ..match import Car, CarBody, Phase, Team
from . import BotView

#: The ball's path a program is sent: 6 s of it, a slice every tick.
PREDICTION_SLICES = 720
#: How long after a jump a car can still dodge (s).
DODGE_SECONDS = RocketSim.RLConst.DOUBLEJUMP_MAX_DELAY
#: How long RLBot says a car is double jumping for, after its second jump (ticks).
DOUBLE_JUMP_TICKS = 13
#: How long a boost pad stays down once picked up (s): a big one, a small one.
BIG_PAD_SECONDS, SMALL_PAD_SECONDS = 10.0, 4.0
GRAVITY_Z = -650.0
BALL_DIAMETER = 2 * RocketSim.RLConst.BALL_COLLISION_RADIUS_SOCCAR
#: The map the configuration names: DFH Stadium, the standard field.
GAME_MAP = "Stadium_P"

_PHASES = {Phase.COUNTDOWN: flat.MatchPhase.Countdown, Phase.KICKOFF: flat.MatchPhase.Kickoff,
           Phase.PLAY: flat.MatchPhase.Active, Phase.GOAL: flat.MatchPhase.GoalScored,
           Phase.ENDED: flat.MatchPhase.Ended}


@dataclass(frozen=True)
class HostedBot:
    """A bot's program, as RLBot's match configuration describes the bot of a car.

    :ivar agent_id: what the program announces itself by when it connects; RLBot pairs a
        program with its cars by it.
    :ivar name: the car's name in the match.
    :ivar hivemind: whether one program drives every car of a team that has this agent id.
    :ivar root_dir, run_command: where the program runs and the command that starts it.
    """

    agent_id: str
    name: str
    hivemind: bool = False
    root_dir: str = ""
    run_command: str = ""


def _team(car: Car) -> int:
    return 0 if car.team is Team.BLUE else 1


def _vector(vec) -> flat.Vector3:
    return flat.Vector3(vec.x, vec.y, vec.z)


def _physics(state) -> flat.Physics:
    angle = state.rot_mat.as_angle()
    return flat.Physics(_vector(state.pos), flat.Rotator(angle.pitch, angle.yaw, angle.roll),
                        _vector(state.vel), _vector(state.ang_vel))


def _distinct(names: Sequence[str]) -> list[str]:
    """``names`` with RLBot's suffix on each name that came before: ``Nexto``, ``Nexto (2)``."""
    counts: dict[str, int] = {}
    distinct = []
    for name in names:
        counts[name] = counts.get(name, 0) + 1
        distinct.append(name if counts[name] == 1 else f"{name} ({counts[name]})")
    return distinct


class MatchMessages:
    """RLBot's messages for one match.

    :param cars: the match's cars, in its order.
    :param car_bodies: each car's body.
    :param pad_spots: each boost pad's position (uu) and whether it is big, in RocketSim's order.
    :param bots: the program of each car a hosted program drives. Every other car is listed as
        a custom bot too, by its own name and under an agent id no program announces.
    :raises ValueError: a bot is for a car the match does not have.
    :ivar cars: the match's cars; a car's place here is its index in every message.
    :ivar names: each car's name in the match, in ``cars``' order.
    :ivar player_ids: each car's id, in ``cars``' order: different, and never 0.
    """

    def __init__(self, cars: Sequence[Car], car_bodies: Mapping[Car, CarBody],
                 pad_spots: Sequence[tuple[tuple[float, float, float], bool]],
                 bots: Mapping[Car, HostedBot]) -> None:
        self.cars = tuple(cars)
        if not set(bots) <= set(self.cars):
            raise ValueError(f"bots for {sorted(car.name for car in bots)}: cars of this match, "
                             f"{[car.name for car in self.cars]}")
        self._bots = [bots.get(car, HostedBot(f"soccar-gym/{car.name}", car.name))
                      for car in self.cars]
        self.names = tuple(_distinct([bot.name for bot in self._bots]))
        self.player_ids = tuple(range(1, len(self.cars) + 1))
        self._hitboxes = {}
        for car in self.cars:
            config = RocketSim.CarConfig(ROCKETSIM_CAR_CONFIGS[car_bodies[car]])
            self._hitboxes[car] = (flat.BoxShape(*config.hitbox_size.as_tuple()),
                                   _vector(config.hitbox_pos_offset))
        self._pad_spots = tuple(pad_spots)
        self._pad_order = sorted(range(len(self._pad_spots)),
                                 key=lambda pad: (self._pad_spots[pad][0][1],
                                                  self._pad_spots[pad][0][0]))
        # What RocketSim does not hold: it forgets a car's latest touch at a kickoff, and
        # never knew when a car double jumped.
        self._touches: dict[Car, tuple[int, flat.Touch]] = {}
        self._double_jump_ticks: dict[Car, int] = {}

    def match_configuration(self) -> flat.MatchConfiguration:
        """The match's configuration: its players, and that no program may draw on the game or
        set its state. It says five minutes whatever the match's length: the packets' clock is
        the match's."""
        players = [flat.PlayerConfiguration(
            flat.CustomBot(name, bot.root_dir, bot.run_command, None, bot.agent_id,
                           bot.hivemind), _team(car), player_id)
            for car, bot, name, player_id in zip(self.cars, self._bots, self.names,
                                                 self.player_ids, strict=True)]
        return flat.MatchConfiguration(
            launcher=flat.Launcher.NoLaunch, auto_start_agents=True, wait_for_agents=True,
            game_map_upk=GAME_MAP, player_configurations=players,
            game_mode=flat.GameMode.Soccar, skip_replays=True, mutators=flat.MutatorSettings(),
            enable_rendering=flat.DebugRendering.AlwaysOff, enable_state_setting=False)

    def field_info(self) -> flat.FieldInfo:
        """The field: its boost pads, in the packets' order, and its two goals."""
        arena = SoccarArenaDimensions()
        pads = [flat.BoostPad(flat.Vector3(*self._pad_spots[pad][0]), self._pad_spots[pad][1])
                for pad in self._pad_order]
        goals = [flat.GoalInfo(team, flat.Vector3(0.0, -side * arena.back_wall_y,
                                                  arena.goal_height / 2),
                               flat.Vector3(0.0, side, 0.0), 2 * arena.goal_half_width,
                               arena.goal_height)
                 for team, side in ((0, 1.0), (1, -1.0))]
        return flat.FieldInfo(pads, goals)

    def controllable_team_info(self, cars: Sequence[Car]) -> flat.ControllableTeamInfo:
        """What one program is told it drives: ``cars``, of one team."""
        return flat.ControllableTeamInfo(
            _team(cars[0]), [flat.ControllableInfo(self.cars.index(car),
                                                   self.player_ids[self.cars.index(car)])
                             for car in cars])

    def game_packet(self, view: BotView) -> flat.GamePacket:
        """The match at ``view``'s moment. Call it once for each step's view, in the steps'
        order: it keeps each car's latest touch and when each car double jumped."""
        match = view.match
        clock_ticks = match.overtime_ticks if match.overtime else match.clock_ticks_left
        pads = []
        for pad in self._pad_order:
            seconds = BIG_PAD_SECONDS if self._pad_spots[pad][1] else SMALL_PAD_SECONDS
            active = view.pads_active[pad]
            pads.append(flat.BoostPadState(
                active, 0.0 if active else seconds - view.pad_cooldowns[pad]))
        balls = []
        if match.phase is not Phase.GOAL:
            balls.append(flat.BallInfo(_physics(view.ball), flat.SphereShape(BALL_DIAMETER),
                                       charge_level=-1))
        return flat.GamePacket(
            [self._player(view, index, car) for index, car in enumerate(self.cars)], pads,
            balls,
            flat.MatchInfo(view.seconds, clock_ticks / view.ticks_per_second, match.overtime,
                           False, _PHASES[match.phase], GRAVITY_Z, 1.0, 0, view.tick),
            [flat.TeamInfo(0, match.score[Team.BLUE]), flat.TeamInfo(1, match.score[Team.ORANGE])])

    def ball_prediction(self, view: BotView) -> flat.BallPrediction | None:
        """The ball's path from ``view``'s moment on, a slice a tick with nothing but the arena
        in its way; None while there is no ball."""
        if view.match.phase is Phase.GOAL:
            return None
        zero = flat.Rotator()
        return flat.BallPrediction([
            flat.PredictionSlice(view.seconds + index / view.ticks_per_second,
                                 flat.Physics(_vector(state.pos), zero, _vector(state.vel),
                                              _vector(state.ang_vel)))
            for index, state in enumerate(view.predict_ball(PREDICTION_SLICES, 1))])

    def _player(self, view: BotView, index: int, car: Car) -> flat.PlayerInfo:
        state = view.car_states[car]
        respawn_ticks = view.match.respawn_ticks_left.get(car)
        # A dodge is on a clock from the end of a jump, until it is used. RLBot's server gives
        # -1 on the ground and once the time is up; its code does not show what it gives once
        # the dodge is used, and -1 says the same there: no dodge to wait for.
        dodge_timeout = -1.0
        if (not state.is_on_ground and state.has_jumped and not state.has_double_jumped
                and not state.has_flipped and state.air_time_since_jump < DODGE_SECONDS):
            dodge_timeout = DODGE_SECONDS - state.air_time_since_jump
        hitbox, hitbox_offset = self._hitboxes[car]
        controls, torque = state.last_controls, state.flip_rel_torque
        return flat.PlayerInfo(
            physics=_physics(state), hitbox=hitbox, hitbox_offset=hitbox_offset,
            latest_touch=self._latest_touch(view, car, state),
            air_state=self._air_state(view, car, state), dodge_timeout=dodge_timeout,
            demolished_timeout=(-1.0 if respawn_ticks is None
                                else respawn_ticks / view.ticks_per_second),
            is_supersonic=state.is_supersonic, is_bot=True, name=self.names[index],
            team=_team(car), boost=state.boost, player_id=self.player_ids[index],
            last_input=flat.ControllerState(
                controls.throttle, controls.steer, controls.pitch, controls.yaw, controls.roll,
                controls.jump, controls.boost, controls.handbrake),
            has_jumped=state.has_jumped, has_double_jumped=state.has_double_jumped,
            has_dodged=state.has_flipped, dodge_elapsed=state.flip_time,
            # RocketSim keeps a dodge's torque, which is its direction turned a quarter.
            dodge_dir=flat.Vector2(torque.y, -torque.x))

    def _latest_touch(self, view: BotView, car: Car, state) -> flat.Touch | None:
        hit = state.ball_hit_info
        known = self._touches.get(car)
        if hit.is_valid and (known is None or known[0] != hit.tick_count_when_hit):
            ticks_ago = view.physics_tick - hit.tick_count_when_hit - 1
            away = hit.relative_pos_on_ball
            length = math.hypot(away.x, away.y, away.z) or 1.0
            ball = hit.ball_pos
            known = (hit.tick_count_when_hit, flat.Touch(
                (view.tick - ticks_ago) / view.ticks_per_second,
                flat.Vector3(ball.x + away.x, ball.y + away.y, ball.z + away.z),
                flat.Vector3(-away.x / length, -away.y / length, -away.z / length), 0))
            self._touches[car] = known
        return None if known is None else known[1]

    def _air_state(self, view: BotView, car: Car, state) -> flat.AirState:
        if not state.has_double_jumped:
            self._double_jump_ticks.pop(car, None)
        double_jump_tick = self._double_jump_ticks.setdefault(car, view.tick) \
            if state.has_double_jumped else None
        if state.is_on_ground:
            return flat.AirState.OnGround
        if state.is_jumping:
            return flat.AirState.Jumping
        if state.is_flipping:
            return flat.AirState.Dodging
        if double_jump_tick is not None and view.tick - double_jump_tick < DOUBLE_JUMP_TICKS:
            return flat.AirState.DoubleJumping
        return flat.AirState.InAir
