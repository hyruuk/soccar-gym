"""``Soccar-v0``: a whole soccar match, 1v1, 2v2 or 3v3: against scripted bots on this
computer, or with other players over a local network; or attempts at scenarios, one an
episode."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import gymnasium
import numpy as np

from .arena_geometry import HOMEMADE_ARENA_FOLDER, MANIFEST_FILE_NAME, read_manifest
from .boost_pads import BOOST_PADS
from .bots import BOT_FAILURE_POLICIES, DEFAULT_BOT
from .bots.policies.kilobyte import SKILLS as KILOBYTE_SKILLS
from .bots.registry import BotDescription, resolve
from .bots.recorded import RecordedDriver
from .camera import CameraSettings
from .controls import (ANALOG_HIGH, ANALOG_LOW, BUTTON_COUNT, NO_CONTROLS, Controls,
                       ControllerSettings,
                       InputMode, Pad, buttons_from_action, controls_from_pad, pad_from_analog,
                       pad_from_buttons)
from .lan.client import ClientStatus, LanClient
from .lan.protocol import TICKS_PER_STEP, ProtocolError, RoomStatus, ServerFrame, Setup
from .match import (TEAMS, TICKS_PER_SECOND, Car, CarBody, Phase, Team, match_car_bodies,
                    match_cars)
from .scenarios.files import Pack, find
from .scenarios.model import INPUT_NAMES
from .scenarios.rules import ATTEMPT_STARTS
from .snapshot import Snapshot
from .view import Notice, SoccarView

if TYPE_CHECKING:
    from .simulation import MatchSimulation

#: Cars a team, by match: 1v1, 2v2 and 3v3.
TEAM_SIZES = (1, 2, 3)
#: The car the agent drives: blue's first.
PLAYER = Car(Team.BLUE, 1)
#: The values in an observation: the ball's, each car's, each boost pad's and the match's.
BALL_VALUES, CAR_VALUES, BOOST_PAD_COUNT, MATCH_VALUES = 9, 20, 34, 4
#: The values an observation ends with in an attempt at a scenario: the next gate's position
#: and radius, and the gates left to pass; zeros when there is none.
SCENARIO_VALUES = 5
#: The orders a pack's scenarios are played in, one an episode.
SCENARIO_ORDERS = ("sequence", "shuffle")

#: A car's controls, in the order of a sample's ``input_*`` and ``returned_*`` fields.
_CONTROL_NAMES = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
_MATCH_SAMPLE_FIELDS = ("phase", "seconds_left", "overtime", "overtime_seconds", "blue_score",
                        "orange_score", "goal", "ball_cam", "ball_x", "ball_y", "ball_z",
                        "ball_vx", "ball_vy", "ball_vz")
_CAR_SAMPLE_FIELDS = ("x", "y", "z", "vx", "vy", "vz", "yaw", "pitch", "roll", "boost",
                      "on_ground", "supersonic", "demolished", "touch", "demolition",
                      "input_throttle", "input_steer", "input_pitch", "input_yaw", "input_roll",
                      "input_jump", "input_boost", "input_handbrake",
                      *(f"returned_{name}" for name in _CONTROL_NAMES), "bot_event")
#: What :meth:`SoccarEnv.sample` adds in a LAN match: the client's status and the room's, the
#: number of the server frame shown, and the delay of the player's controls, in frames.
LAN_SAMPLE_FIELDS = ("client", "room", "server_frame", "input_delay")
#: What :meth:`SoccarEnv.sample` adds in an attempt at a scenario: the scenario (``PACK/NAME``),
#: the attempt's outcome (``passed``, ``failed`` or "") and the mark that ended it, the seconds
#: it has been live for, the gates passed, the marks of the step, joined by spaces, and
#: whether the scenario's example drives the car in this attempt.
SCENARIO_SAMPLE_FIELDS = ("scenario", "scenario_outcome", "scenario_reason", "scenario_seconds",
                          "scenario_gates", "scenario_events", "scenario_example")
#: The steps of an env's staircase, the lowest and the highest: Kilobyte's skills.
STAIRCASE_LEVELS = KILOBYTE_SKILLS
#: What :meth:`SoccarEnv.sample` adds in an env with a staircase: the skill Kilobyte plays
#: at after the step.
STAIRCASE_SAMPLE_FIELDS = ("staircase_level",)
#: How an env starts an attempt: as the attempt's rules do, or ``"pages"``.
ENV_ATTEMPT_STARTS = ATTEMPT_STARTS + ("pages",)
#: When an env plays a scenario's example by itself: ``"never"``, or ``"first"``.
EXAMPLES = ("never", "first")
#: What a LAN player sees before the first frame of a match comes, by the client's status.
_NOTICES_WITHOUT_MATCH = {
    ClientStatus.JOINING: Notice("JOINING", "the match"),
    ClientStatus.WAITING: Notice("WAITING", "the room is playing another match"),
    ClientStatus.LIVE: Notice("JOINING", "the match"),
    ClientStatus.LOST: Notice("NO ANSWER", "from the server"),
    ClientStatus.GONE: Notice("DISCONNECTED", "the server is gone"),
}


def observation_size(team_size: int, scenario: bool = False) -> int:
    """The number of values in an observation of a match of ``team_size`` cars a team, or of
    an attempt at a ``scenario`` in such a match."""
    return (BALL_VALUES + 2 * team_size * CAR_VALUES + BOOST_PAD_COUNT + MATCH_VALUES
            + (SCENARIO_VALUES if scenario else 0))


def sample_fields(team_size: int) -> tuple[str, ...]:
    """The fields :meth:`SoccarEnv.sample` returns every step, in a match of ``team_size`` cars a
    team: the match's and the ball's, then each car's, after its name (``blue1_x``)."""
    return (*_MATCH_SAMPLE_FIELDS, *(f"{car.name}_{name}" for car in match_cars(team_size)
                                     for name in _CAR_SAMPLE_FIELDS))


def staircase_level_after(level: int, scored: bool) -> int:
    """The level after a goal at ``level``: a step up when the player's team ``scored`` it, a
    step down when the other team did, and no further than :data:`STAIRCASE_LEVELS`."""
    return min(max(level + (1 if scored else -1), STAIRCASE_LEVELS[0]), STAIRCASE_LEVELS[1])


def _bots(chosen: Mapping[str, str] | None, team_size: int) -> dict[Car, BotDescription]:
    """The bot of every car but the agent's, from the specs ``chosen`` by the cars' names."""
    cars = {car.name: car for car in match_cars(team_size) if car != PLAYER}
    chosen = dict(chosen or {})
    bots = {}
    for name, car in cars.items():
        try:
            bots[car] = resolve(chosen.pop(name, DEFAULT_BOT))
        except ValueError as error:
            raise ValueError(f"bots: {name}'s {error}") from error
    if chosen:
        raise ValueError(f"bots: {next(iter(chosen))!r} is not a car a bot drives in this "
                         f"match, {list(cars)}")
    return bots


def _car_bodies(chosen: Mapping[str, str] | None, team_size: int) -> dict[Car, CarBody]:
    """Every car's body, from the ones ``chosen`` by the cars' names and the bodies' names."""
    cars = {car.name: car for car in match_cars(team_size)}
    bodies = {body.value: body for body in CarBody}
    chosen = dict(chosen or {})
    for name, body in chosen.items():
        if name not in cars:
            raise ValueError(f"car_bodies: {name!r} is not a car of this match, {list(cars)}")
        if body not in bodies:
            raise ValueError(f"car_bodies: {name}'s body {body!r} is not one of {list(bodies)}")
    return match_car_bodies(team_size, {cars[name]: bodies[body]
                                        for name, body in chosen.items()})


def _settings(kind, values: Mapping[str, float] | None, name: str):
    """A player's settings of ``kind`` from ``values`` by name, the rest left at their defaults."""
    values = dict(values or {})
    unknown = sorted(set(values) - {field.name for field in dataclasses.fields(kind)})
    if unknown:
        raise ValueError(f"{name} settings {unknown}: not ones Rocket League has")
    return kind(**values)


class SoccarEnv(gymnasium.Env):
    """A Rocket League-style soccar match, 1v1, 2v2 or 3v3: the agent drives blue's first car,
    scripted bots every other one (:mod:`soccar_gym.bot`), on RocketSim physics and the
    homemade arena.

    The match follows Rocket League's rules (:mod:`soccar_gym.match`): a countdown before
    each kickoff, a clock that starts at the first touch, a pause after each goal, play to the
    ball's landing at 0:00, overtime on a tie, and demolished cars back after 3 s. The kickoff
    and respawn spots are drawn from the env's own random generator, seeded by ``reset``; the
    same seed and the same actions give the same match, a 2v2 and a 3v3 too: RocketSim steps
    an arena's cars in an order that hangs on where they are in memory, and every arena here
    is made with one order (:class:`~soccar_gym.engine.SoccarArena`).
    That holds while every bot is deterministic, as this package's are. A hosted bot is not
    taken to be: a match with one replays from its seed, its actions and the controls its
    bots returned, which each step's sample holds (:meth:`replay_bots_from`).
    ``provenance()["replay"]`` says which of the two a match needs.

    **LAN play**: given a ``server``, the env is instead one player's seat, ``seat``, in a match
    that a match server plays for the players on a local network (:mod:`soccar_gym.lan`), with
    bots in the seats no player has. Its action, observation, sample and frames are the same as
    on this computer, from its seat's car; ``reset`` joins the server's room, and the match starts
    once every seat's player is ready (from their first step). The reward is the seat's team's,
    and the episode terminates when the match ends, or is truncated when the experimenter ends it
    or the server is gone. The match's seed is the server's. Each step's ``info["server_frame"]``
    holds what the step showed, everything it returns follows from it, and :meth:`replay_from`
    shows such records again in place of the network's.

    **Scenarios**: given a ``scenario``, an episode is instead one attempt at a scenario
    (:mod:`soccar_gym.scenarios`): the ball and the cars start where it says, and the episode
    terminates when the attempt is passed or failed. The reward is +1 on the step that passes
    it and 0 otherwise. ``scenario`` names one scenario (``"basics/open-goal"``), which every
    episode then plays, or a pack (``"basics"``): ``reset(seed=s)`` then plays the pack's
    scenario number ``s % n`` of its n (``scenario_order="sequence"``) or, with
    ``"shuffle"``, each scenario once in every n seeds in a row, in an order the seeds fix; a
    ``reset`` without a seed plays the one after the last; and ``reset(options={"scenario":
    name or number})`` plays the one it names. So the same seed and actions give the same
    attempt. ``reset(options={"attempt_start": ...})`` sets how that one attempt starts.
    ``reset(options={"demonstrate": True})`` has the scenario's example drive the player's car
    for that attempt, whatever actions ``step`` is given (:mod:`soccar_gym.scenarios.demos`),
    with buttons alone where the action is buttons,
    and :meth:`step_with` plays a step with controls in place of an action. The observation ends with :data:`SCENARIO_VALUES` more values, its clock is the
    attempt's, ``info`` and :meth:`sample` say how the attempt goes
    (:data:`SCENARIO_SAMPLE_FIELDS`), and ``info["scenario_events"]`` lists the marks of the
    step.

    **Action**: a game controller, by ``input_mode`` (the tables are in
    :mod:`soccar_gym.controls`): ``"digital"``, twelve buttons each held or not
    (``MultiBinary(12)``), the sticks and triggers at full deflection; or ``"analog"``, the
    triggers and the stick as far as they are pushed and six buttons (``Box(10)``), through the
    player's ``controller`` settings. The car obeys it except in a countdown and while it is
    demolished; ``ball_cam`` switches the camera when pressed.

    **Observation**: :func:`observation_size` values, in Rocket League's units (uu, uu/s,
    rad/s), 87 in 1v1, 127 in 2v2 and 167 in 3v3:

    - 9 for the ball: position, velocity, angular velocity;
    - 20 for each car, blue's then orange's, each team's by number (the agent's first on this
      computer): position, velocity, angular velocity, forward direction, up direction, boost
      (0-100), on the ground, can jump or flip, supersonic, demolished;
    - 34 for the boost pads, in RocketSim's order, each 1 while it can be picked up;
    - 4 for the match: seconds left in regulation, blue's goals, orange's goals, 1 in overtime.

    **Reward**: +1 for each blue goal, -1 for each orange goal. The episode terminates when
    the match ends; overtime has no end but a goal.

    **Frames**: with ``render_mode="rgb_array"``, :meth:`render` returns the frame of the
    latest step, as Rocket League's camera behind the agent's car sees it: car cam, or ball cam
    (:mod:`soccar_gym.camera`), with Rocket League's on-screen display over it
    (:mod:`soccar_gym.hud`). The camera moves in ``step``; drawing changes nothing.

    :param match_seconds: regulation time.
    :param team_size: cars a team: 1, 2 or 3.
    :param ticks_per_step: physics ticks per step, at 120 ticks a second.
    :param render_mode: ``"rgb_array"`` to draw frames, or None.
    :param render_width: a frame's width, in pixels.
    :param render_height: a frame's height, in pixels.
    :param camera: the player's camera settings, by the names and in the units of
        :class:`~soccar_gym.camera.CameraSettings`; the ones left out keep their defaults.
    :param input_mode: ``"digital"`` or ``"analog"``.
    :param controller: the player's controller settings, by the names of
        :class:`~soccar_gym.controls.ControllerSettings`; the ones left out keep theirs.
    :param car_bodies: the body of a car, by the car's name, such as ``{"blue1": "dominus",
        "orange1": "merc"}``: ``"octane"``, ``"dominus"``, ``"plank"``, ``"breakout"``,
        ``"hybrid"`` or ``"merc"``, each with Rocket League's hitbox and wheels for it. A car
        left out keeps its default (:data:`~soccar_gym.match.DEFAULT_CAR_BODIES`): the
        agent's is an Octane, and up to 3v3 every car has a body of its own. A LAN match plays
        with the defaults.
    :param bots: the bot that drives a car, by the car's name, such as ``{"orange1":
        "beast"}`` (:mod:`soccar_gym.bots`): ``"chaser"``, the scripted one, which drives
        every car left out, or ``"beast"``, Beast from the East, a stronger bot of the RLBot
        community. ``"kilobyte?skill=7"`` is Kilobyte, a trained policy stronger still, at a
        skill from 1 to 22, once ``soccar-bots fetch kilobyte`` has put its weights on this
        computer. ``"rlbot:<agent id>"`` is a bot of RLBot's pack, which ``soccar-bots
        fetch`` puts on this computer, and ``"file:<path of a bot.toml>"`` any other bot
        written for RLBot (:mod:`soccar_gym.bots.registry`): its program, another person's,
        is started at each ``reset()`` and stopped at the next one and at ``close()``.
        ``"policy:<folder>"`` is a policy trained with RLGym
        (:mod:`soccar_gym.bots.policies.rlgym_policy`). The agent's car has none. In a LAN
        match the bots are the server's (``soccar-server --bot``), and a client names none.
    :param bot_wait_seconds: how long a step waits for hosted bots' answers. None, the
        default, waits for every answer, which is for matches stepped as fast as they go. A
        match stepped at its own speed, for a person, gives a part of a step's time, such as
        0.008: a car whose bot has not answered by then keeps its controls for the step
        (``bot_event`` in the step's sample says ``"late"``).
    :param on_bot_failure: what a step does when a hosted bot's program has failed:
        ``"raise"``, the default, raises :class:`~soccar_gym.bots.rlbot_launch.BotFailure`;
        ``"idle"`` leaves its car alone for the rest of the match and ``"chaser"`` hands it
        to the scripted chaser (``bot_event`` says ``"failed"`` at that step).
    :param server: for a LAN match, its server: ``"auto"`` to find the one on the network, or
        ``"HOST"`` or ``"HOST:PORT"``; None, the default, plays on this computer against bots.
    :param seat: in a LAN match, the player's car, such as ``"orange1"``.
    :param seats: in a LAN match, the cars players drive; bots drive the others.
    :param scenario: a scenario or a pack to play attempts at: ``PACK`` or ``PACK/SCENARIO``,
        PACK a pack's name or the path of its ``.toml`` file; None plays matches.
        ``match_seconds`` then counts for nothing, and ``bots`` names a bot over the one a
        scenario gives a car.
    :param scenario_order: ``"sequence"`` or ``"shuffle"``: the order of a pack's scenarios.
    :param attempt_start: how an attempt starts: ``"input"``, on the player's first action
        that is not neutral, everything still until then; ``"countdown"``, after
        ``attempt_countdown`` seconds; ``"now"``; or ``"pages"``, for a player who reads the
        frames and has the action's buttons and nothing else: the attempt waits, its
        explanation is shown a paragraph at a time, a press of the jump button shows the next
        one and past the last begins the attempt, and a press of the powerslide button shows
        the one before. The car takes nothing until the jump button that began the attempt is
        let go, so it does not jump.
    :param examples: ``"never"``, or ``"first"``: the first time through the pack, each
        scenario is played twice in a row, its example
        (``reset(options={"demonstrate": True})``) and then the player's attempt. Of the
        pack's n scenarios, ``reset(seed=s)`` plays number ``s // 2`` for s below 2n, the
        example when s is even, and from 2n on number ``(s - 2n) % n``, the player's
        attempts only. A seed says which, so an attempt replays from its seed and actions.
        With ``attempt_start="pages"`` an example waits to be read, and the attempt after it
        opens on the last page.
    :param input_names: what holds each input for the player who reads the frames,
        ``{"jump": "A", "boost": "X"}`` (:meth:`name_inputs`).
    :param staircase: whether the bots follow the score: every car that ``bots`` does not
        name is driven by Kilobyte at one skill, 1 at first, one more after each goal blue
        scores and one less after each goal orange scores, from 1 to 22. The skill changes
        in the match, at the goal, and the kickoff that follows is played at the new one.
        The level is the env's own, kept from one ``reset`` to the next
        (:attr:`staircase_level`).
    :param show_outcome: whether the frames say how an attempt or a match ended: PASSED or
        FAILED and why, or who wins. False for a program that says it in its own way: the
        last frames are then those of play.
    :param attempt_countdown: the seconds a ``"countdown"`` start holds everything still.
    :raises ValueError: an argument is out of range, a bot is none this computer has, or a
        pack's file does not make a pack.
    :raises RuntimeError: frames are asked for, and no OpenGL 3.3 context opens.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, match_seconds: float = 300.0, team_size: int = 1, ticks_per_step: int = 2,
                 render_mode: str | None = None, render_width: int = 1024,
                 render_height: int = 576, camera: Mapping[str, float] | None = None,
                 input_mode: str = "digital",
                 controller: Mapping[str, float] | None = None,
                 car_bodies: Mapping[str, str] | None = None,
                 bots: Mapping[str, str] | None = None, server: str | None = None,
                 seat: str | None = None, seats: Sequence[str] | None = None,
                 bot_wait_seconds: float | None = None,
                 on_bot_failure: str = "raise",
                 scenario: str | None = None, scenario_order: str = "sequence",
                 attempt_start: str = "input", attempt_countdown: float = 3.0,
                 examples: str = "never",
                 input_names: Mapping[str, str] | None = None,
                 show_outcome: bool = True, staircase: bool = False) -> None:
        if bot_wait_seconds is not None and (
                isinstance(bot_wait_seconds, bool)
                or not isinstance(bot_wait_seconds, (int, float)) or bot_wait_seconds < 0):
            raise ValueError(f"bot_wait_seconds {bot_wait_seconds!r}: None, or a number of "
                             f"seconds, zero or more")
        if on_bot_failure not in BOT_FAILURE_POLICIES:
            raise ValueError(f"on_bot_failure {on_bot_failure!r}: one of "
                             f"{list(BOT_FAILURE_POLICIES)}")
        self._bot_wait_seconds, self._on_bot_failure = bot_wait_seconds, on_bot_failure
        if (isinstance(match_seconds, bool) or not isinstance(match_seconds, (int, float))
                or round(match_seconds * TICKS_PER_SECOND) < 1):
            raise ValueError(f"match_seconds {match_seconds!r}: a positive number of seconds, "
                             f"at least one tick")
        if (isinstance(team_size, bool) or not isinstance(team_size, int)
                or team_size not in TEAM_SIZES):
            raise ValueError(f"team_size {team_size!r}: one of {list(TEAM_SIZES)}")
        if isinstance(ticks_per_step, bool) or not isinstance(ticks_per_step, int) \
                or ticks_per_step < 1:
            raise ValueError(f"ticks_per_step {ticks_per_step!r}: a positive whole number")
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode {render_mode!r}: None or 'rgb_array'")
        for name, size in (("render_width", render_width), ("render_height", render_height)):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"{name} {size!r}: a positive whole number of pixels")
        setup = _lan_setup(server, seat, seats, team_size, match_seconds, ticks_per_step)
        self._car_bodies = _car_bodies(car_bodies, team_size)
        if setup is not None and car_bodies:
            raise ValueError("car_bodies: a LAN match plays with the default bodies")
        self._bots = _bots(bots, team_size)
        if setup is not None and bots:
            raise ValueError("bots: in a LAN match the bots are the server's "
                             "(soccar-server --bot CAR=BOT), and a client names none")
        self._chosen_bots = {car: bot for car, bot in self._bots.items()
                             if car.name in (bots or {})}
        if not isinstance(staircase, bool):
            raise ValueError(f"staircase {staircase!r}: True or False")
        if staircase and (setup is not None or scenario is not None):
            raise ValueError("staircase: for matches on this computer, not a LAN match or "
                             "scenarios")
        # Kilobyte at each skill, the skill it plays at, and the one the match began at.
        self._staircase_bots: dict[int, BotDescription] = {}
        self._staircase_level = self._staircase_start_level = STAIRCASE_LEVELS[0]
        self._match_plays_staircase = False
        if staircase:
            self._staircase_bots = {
                level: resolve(f"kilobyte?skill={level}")
                for level in range(STAIRCASE_LEVELS[0], STAIRCASE_LEVELS[1] + 1)}
            self._bots = self._bots_at(self._staircase_level)
        self._scenario_bots: dict[str, dict[Car, BotDescription]] = {}
        self._pack: Pack | None = None
        self._only_scenario: int | None = None
        self._scenario_order, self._attempt_start = scenario_order, attempt_start
        self._scenario_place = -1
        self._demo: Any = None
        self._demo_taps: Any = None
        if examples not in EXAMPLES:
            raise ValueError(f"examples {examples!r}: one of {list(EXAMPLES)}")
        self._examples = examples
        # An attempt whose pages the buttons turn: whether it is one, the two buttons as
        # they were at the last step, and whether the press that began it is still held.
        self._turns_pages, self._begin_is_held = False, False
        self._page_buttons_were = (True, True)
        self._turned_pages = False
        if not isinstance(show_outcome, bool):
            raise ValueError(f"show_outcome {show_outcome!r}: True or False")
        self._shows_outcome = show_outcome
        self._input_names = dict(input_names or {})
        unknown = sorted(set(self._input_names) - set(INPUT_NAMES))
        if unknown or not all(isinstance(name, str) for name in self._input_names.values()):
            raise ValueError(f"input_names {input_names!r}: a name for any of "
                             f"{sorted(INPUT_NAMES)}")
        if scenario is not None:
            if setup is not None:
                raise ValueError("scenario: scenarios are played on this computer, not in a "
                                 "LAN match")
            self._pack, self._only_scenario = find(scenario)
            self._check_scenarios(team_size, scenario_order, attempt_start, attempt_countdown)
            self._countdown_ticks = round(attempt_countdown * TICKS_PER_SECOND)
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": TICKS_PER_SECOND / ticks_per_step}
        self._match_ticks = round(match_seconds * TICKS_PER_SECOND)
        self._team_size = team_size
        self._cars = match_cars(team_size)
        #: the fields :meth:`sample` returns (:func:`sample_fields`, and in a LAN match
        #: :data:`LAN_SAMPLE_FIELDS`)
        self.sample_fields = (sample_fields(team_size)
                              + (STAIRCASE_SAMPLE_FIELDS if staircase else ())
                              + (() if setup is None else LAN_SAMPLE_FIELDS)
                              + (() if self._pack is None else SCENARIO_SAMPLE_FIELDS))
        self._ticks_per_step = ticks_per_step
        self._server, self._setup = server, setup
        self._lan: LanClient | None = None
        car = PLAYER
        if setup is None:
            from .simulation import load_homemade_arena
            self._collision_meshes = load_homemade_arena()
        else:
            self._collision_meshes = read_manifest(HOMEMADE_ARENA_FOLDER / MANIFEST_FILE_NAME)
            self._lan, car = LanClient(server, setup, seat, self._collision_meshes), setup.car(seat)
        try:
            self._input_mode = InputMode(input_mode)
        except ValueError:
            raise ValueError(f"input_mode {input_mode!r}: 'digital' or 'analog'") from None
        if self._input_mode is InputMode.DIGITAL:
            self.action_space = gymnasium.spaces.MultiBinary(BUTTON_COUNT)
        else:
            self.action_space = gymnasium.spaces.Box(ANALOG_LOW, ANALOG_HIGH, dtype=np.float32)
        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (observation_size(team_size, self._pack is not None),), np.float32)
        self._simulation: MatchSimulation | None = None
        self._snapshot: Snapshot | None = None
        self._is_reset = self._is_over = False
        self._replay: deque[bytes] | None = None
        self._recorded_bots: dict[Car, list[Controls]] | None = None
        self._shown: ServerFrame | None = None
        self._client_status = ClientStatus.JOINING
        self._camera_settings = _settings(CameraSettings, camera, "camera")
        self._controller_settings = _settings(ControllerSettings, controller, "controller")
        self._view = SoccarView(car, self._camera_settings,
                                (render_width, render_height) if render_mode else None,
                                BOOST_PADS, self._car_bodies)
        self.name_inputs(self._input_names)
        self._view.show_outcome(show_outcome)

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._is_reset, self._is_over = True, False
        if self._lan is not None:
            if self._replay is None:
                self._lan.reset()
            self._snapshot, self._shown = None, None
            self._client_status = ClientStatus.JOINING
            self._view.show_notice(_NOTICES_WITHOUT_MATCH[ClientStatus.JOINING])
            return self._observation(), self._info()
        recorded = self._recorded_bots
        was_read: bool | None = None
        if self._pack is not None:
            from .scenarios.attempt import attempt_simulation
            place = self._place_of_scenario(seed, options)
            start = (options or {}).get("attempt_start", self._attempt_start)
            if start not in ENV_ATTEMPT_STARTS:
                raise ValueError(f"options: attempt_start {start!r}: one of "
                                 f"{list(ENV_ATTEMPT_STARTS)}")
            index, is_example, was_shown = self._attempt_at(place, options)
            scenario = self._pack.scenarios[index]
            clients, bots, self._demo = (PLAYER,), self._chosen_bots, None
            from .scenarios.demos import BotAtTheWheel, Taps, driver_for
            if (options or {}).get("demonstrate", is_example):
                # The scenario's example has the player's car, from the scenario's start.
                self._demo = driver_for(scenario)
                if self._demo is None:
                    raise ValueError(f"options: demonstrate: scenario {scenario.name} has no "
                                     f"example")
                # An example begins by itself, or when its pages are read.
                start = "pages" if start == "pages" and not isinstance(
                    self._demo, BotAtTheWheel) else "now"
                # With buttons for an action, the example has buttons too: what it shows is
                # what the player can give.
                self._demo_taps = Taps() if self._input_mode is InputMode.DIGITAL else None
                if isinstance(self._demo, BotAtTheWheel):
                    clients, bots = (), {**(bots or {}), PLAYER: self._demo.bot}
            if self._simulation is not None:
                self._simulation.close()
            self._scenario_place = place
            self._turns_pages, self._begin_is_held = start == "pages", False
            # A button held over from the attempt before turns no page.
            self._page_buttons_were = (True, True)
            if self._turns_pages:
                self._view.show_pages(self._input_names.get("jump") or "jump",
                                      self._input_names.get("powerslide") or "powerslide")
            elif self._turned_pages:
                self._view.hide_pages()
            self._turned_pages = self._turns_pages
            if self._turns_pages:
                was_read = was_shown and self._demo is None
            self._simulation = attempt_simulation(
                scenario, self._team_size, self._ticks_per_step, clients, self.np_random,
                self._car_bodies, bots, "input" if self._turns_pages else start,
                self._countdown_ticks, self._bot_wait_seconds, self._on_bot_failure, recorded)
        else:
            from .simulation import MatchSimulation
            if self._simulation is not None:
                self._simulation.close()
            self._staircase_start_level = self._staircase_level
            # A match replayed from the controls its bots returned has no Kilobyte to change.
            self._match_plays_staircase = bool(self._staircase_bots) and recorded is None
            self._simulation = MatchSimulation(self._team_size, self._match_ticks,
                                               self._ticks_per_step, (PLAYER,), self.np_random,
                                               self._car_bodies, self._bots if recorded is None
                                               else None, self._bot_wait_seconds,
                                               self._on_bot_failure)
            for car, controls in (recorded or {}).items():
                self._simulation.set_driver(car, self._bots[car].spec,
                                            RecordedDriver(controls))
            if "beast" in self._simulation.bots.values():
                # Here, where a match is being set up, and not in its first kickoff's first
                # step: 0.7 s that a match played at its own speed would stop for.
                self._simulation.warm_up()
        self._snapshot = self._simulation.snapshot()
        # An example's frames name what its driver holds. Pages that the buttons turn open
        # where the seed says, whatever was played before: on the last one after an example.
        self._view.start(self._snapshot, example=self._demo is not None, was_read=was_read)
        return self._observation(), self._info()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._lan is not None:
            return self._step_in_lan_match(action)
        self._check_it_can_step()
        pad = self._pad(action)
        self._view.press_ball_cam(pad.ball_cam)
        if self._turns_pages and self._pages_take(pad):
            return self._step_with(NO_CONTROLS)
        if self._demo is not None:
            # A demonstration: the example drives, and the action's ball cam button looks on.
            if self._player_is_a_bots:
                return self._step_with(None)
            controls = self._demo.controls(self._snapshot)
            if self._demo_taps is not None:
                controls = controls_from_pad(pad_from_buttons(self._demo_taps.action(controls)),
                                             self._controller_settings)
            return self._step_with(controls)
        return self._step_with(controls_from_pad(pad, self._controller_settings))

    def _pages_take(self, pad: Pad) -> bool:
        """Turn the pages of an attempt that waits by ``pad``'s jump and powerslide buttons,
        a press each, and begin it past the last page; whether the car is to take nothing
        this step: while the attempt waits, and until the jump button that began it is let go.
        """
        jump_was, powerslide_was = self._page_buttons_were
        self._page_buttons_were = (pad.jump, pad.powerslide)
        if not self._snapshot.scenario.waiting:
            self._begin_is_held = self._begin_is_held and pad.jump
            return self._begin_is_held
        if pad.jump and not jump_was and not self._view.turn_page(1):
            self._begin_is_held = True
            self.begin()
        elif pad.powerslide and not powerslide_was:
            self._view.turn_page(-1)
        return True

    def step_with(self, controls: Controls) -> tuple[np.ndarray, float, bool, bool,
                                                    dict[str, Any]]:
        """Play one step with ``controls`` at the player's car, in place of an action's: how a
        demonstration drives it (:mod:`soccar_gym.scenarios.demos`), with values a digital
        action cannot hold. What it returns is what :meth:`step` returns.

        :raises ValueError: the match is a LAN match, has ended, or was not reset.
        """
        if self._lan is not None:
            raise ValueError("step_with: a LAN match's server takes each player's controls")
        self._check_it_can_step()
        if self._player_is_a_bots:
            raise ValueError("step_with: a bot demonstrates this attempt and has the car")
        return self._step_with(controls)

    @property
    def _player_is_a_bots(self) -> bool:
        """Whether a bot drives the player's car: in a demonstration by a built-in bot."""
        return self._demo is not None and hasattr(self._demo, "bot")

    @property
    def snapshot(self) -> Snapshot | None:
        """The match as it is after the latest ``reset`` or ``step``: what a demonstration's
        driver reads. None before the first ``reset``, and in a LAN match before its first
        frame."""
        return self._snapshot

    def _check_it_can_step(self) -> None:
        if self._simulation is None:
            raise ValueError("call reset before step")
        if self._simulation.has_ended:
            raise ValueError("the match has ended: call reset")

    def _step_with(self, controls: Controls | None) -> tuple[np.ndarray, float, bool, bool,
                                                     dict[str, Any]]:
        score_before = self._snapshot.match.score
        self._simulation.step({} if controls is None else {PLAYER: controls})
        self._snapshot = self._simulation.snapshot()
        self._view.advance(self._snapshot, self._ticks_per_step / TICKS_PER_SECOND)
        score = self._snapshot.match.score
        if self._snapshot.scenario is not None:
            reward = int(self._snapshot.scenario.outcome == "passed")
        else:
            reward = (score[Team.BLUE] - score_before[Team.BLUE]
                      - (score[Team.ORANGE] - score_before[Team.ORANGE]))
        if self._staircase_bots and self._snapshot.goal is not None:
            self._set_staircase_level(staircase_level_after(
                self._staircase_level, self._snapshot.goal is Team.BLUE))
        return self._observation(), float(reward), self._simulation.has_ended, False, self._info()

    def render(self) -> np.ndarray | None:
        """The frame of the latest ``reset`` or ``step``, ``(render_height, render_width, 3)``
        RGB bytes with the on-screen display, read-only; drawn once, however often it is asked
        for. None without a render mode."""
        if not self._view.draws_frames:
            gymnasium.logger.warn("render_mode is None: this env draws no frame")
            return None
        if not self._is_reset:
            raise ValueError("call reset before render")
        return self._view.frame()

    def begin(self) -> None:
        """Start an attempt that waits for the player's first input (``attempt_start="input"``)
        without one: the next step is its first. The play window calls it when the player
        presses the key that begins an attempt, and gives the car nothing until then. It is
        no action: an attempt started this way is replayed from the step it
        became live at, which its samples show (``phase``). It changes nothing in a match, nor
        in an attempt that counts down, is live or is over."""
        if self._pack is not None and self._simulation is not None:
            self._simulation.begin_attempt()

    def show_pages(self, next_key: str, previous_key: str) -> None:
        """Have the frames show a scenario's explanation a paragraph at a time while its
        attempt waits, each in a box of its own, with what turns the pages named under it:
        ``show_pages("A", "B")`` reads "Press A to continue", on the last page "Press A to
        begin", and from the second on "B: previous page". For a player who reads them: the play
        window, which then turns them with :meth:`turn_page` and starts the attempt with
        :meth:`begin`. Without it the whole explanation is in one box."""
        self._view.show_pages(next_key, previous_key)

    def turn_page(self, step: int) -> bool:
        """Show the explanation's next page (``step`` 1) or the one before (-1); False if
        there is none, as on the last page, or if no attempt waits."""
        return self._view.turn_page(step)

    def name_inputs(self, names: Mapping[str, str]) -> None:
        """Say what holds each input for the player who watches the frames, ``{"boost": "X",
        "steer": "the left stick"}``: a scenario's text that names an input in braces,
        "Hold {boost}", then shows it by that, and by
        :data:`~soccar_gym.scenarios.model.INPUT_NAMES` for an input left out. The play
        window says so from its bindings. An attempt whose pages the buttons turn
        (``attempt_start="pages"``) names the jump and powerslide buttons by them from its
        next ``reset``."""
        self._input_names = dict(names)
        self._view.name_inputs(names)

    def sample(self) -> dict[str, Any]:
        """The state to log for analysis, after the latest ``reset`` or ``step``: each of
        :attr:`sample_fields`, with what happened during that step (``goal``, the scoring
        team's name or ""; each car's ``touch`` and ``demolition``), the controls each car
        obeyed on the step's last tick (``input_*``) and the controls its bot or its player
        gave for the step (``returned_*``, which a match replays from) and what happened to
        its hosted bot (``bot_event``: ``"late"`` when its answer had not come and the car kept
        its controls, ``"failed"`` at the step its program failed, else ``""``), both None in
        a LAN match, whose server keeps them; in a LAN match, before its first frame has
        come, None for each."""
        if not self._is_reset:
            raise ValueError("call reset before sample")
        values = self._snapshot_values()
        if self._staircase_bots:
            values.append(self._staircase_level)
        if self._lan is not None:
            values += self._lan_values()
        if self._pack is not None:
            values += list(self._scenario_values().values())
        return dict(zip(self.sample_fields, values, strict=True))

    @property
    def staircase_level(self) -> int | None:
        """In an env with a staircase, the skill Kilobyte plays at; None without one. A goal
        changes it, and ``reset`` keeps it. Set it to carry a staircase on from an earlier
        env: Kilobyte plays at that skill at once, and the staircase goes on from it.

        :raises ValueError: set in an env without a staircase, or to no skill of Kilobyte.
        """
        return self._staircase_level if self._staircase_bots else None

    @staircase_level.setter
    def staircase_level(self, level: int) -> None:
        if level not in self._staircase_bots:
            raise ValueError(f"staircase_level {level!r}: a whole number from "
                             f"{STAIRCASE_LEVELS[0]} to {STAIRCASE_LEVELS[1]}, in an env made "
                             f"with staircase=True")
        self._set_staircase_level(level)

    @property
    def staircase_start_level(self) -> int | None:
        """In an env with a staircase, the skill the match in play began at: with its seed
        and its actions, what the match is played again from. None without a staircase."""
        return self._staircase_start_level if self._staircase_bots else None

    def _set_staircase_level(self, level: int) -> None:
        """Have Kilobyte play at ``level``, in the match in play too."""
        self._staircase_level = level
        self._bots = self._bots_at(level)
        if self._simulation is None or not self._match_plays_staircase:
            return
        for car, bot in self._bots.items():
            if car not in self._chosen_bots:
                self._simulation.set_kilobyte_skill(car, bot)

    def _bots_at(self, level: int) -> dict[Car, BotDescription]:
        """Every car's bot in a match of the staircase at ``level``."""
        return {car: self._chosen_bots.get(car, self._staircase_bots[level])
                for car in self._bots}

    @property
    def pack(self) -> Pack | None:
        """The pack whose scenarios the env plays attempts at, or None when it plays matches."""
        return self._pack

    def _check_scenarios(self, team_size: int, order: str, start: str,
                         countdown: float) -> None:
        """Refuse scenario arguments that are out of range, and a pack this match cannot play."""
        if order not in SCENARIO_ORDERS:
            raise ValueError(f"scenario_order {order!r}: one of {list(SCENARIO_ORDERS)}")
        if start not in ENV_ATTEMPT_STARTS:
            raise ValueError(f"attempt_start {start!r}: one of {list(ENV_ATTEMPT_STARTS)}")
        if (isinstance(countdown, bool) or not isinstance(countdown, (int, float))
                or round(countdown * TICKS_PER_SECOND) < 1):
            raise ValueError(f"attempt_countdown {countdown!r}: a positive number of seconds, "
                             f"at least one tick")
        for scenario in self._pack.scenarios:
            if scenario.team_size > team_size:
                raise ValueError(f"scenario {self._pack.name}/{scenario.name} takes "
                                 f"{scenario.team_size} cars a team: team_size {team_size}")
            for car, start_of_car in scenario.cars.items():
                if start_of_car.bot is None or car in self._chosen_bots:
                    continue
                try:
                    bot = resolve(start_of_car.bot)
                except ValueError as error:
                    raise ValueError(f"scenario {self._pack.name}/{scenario.name}: "
                                     f"{car.name}'s {error}") from error
                self._scenario_bots.setdefault(scenario.name, {})[car] = bot

    def _place_of_scenario(self, seed: int | None, options: dict[str, Any] | None) -> int:
        """Where in the order of the pack's scenarios this episode is: the place its options
        name, else its seed, else the one after the last episode's."""
        chosen = (options or {}).get("scenario")
        if chosen is not None:
            index = self._pack.index(chosen)
            if self._only_scenario is not None or self._scenario_order == "sequence":
                return index
            block = max(self._scenario_place, 0) // len(self._pack.scenarios)
            return next(place for place in range(block * len(self._pack.scenarios),
                                                 (block + 1) * len(self._pack.scenarios))
                        if self._scenario_index(place) == index)
        return self._scenario_place + 1 if seed is None else seed

    def _attempt_at(self, place: int, options: dict[str, Any] | None) -> tuple[int, bool, bool]:
        """What is played at ``place``: the scenario's number in the pack, whether it is the
        scenario's example, and whether its example was played just before."""
        count = 1 if self._only_scenario is not None else len(self._pack.scenarios)
        if self._examples == "never" or (options or {}).get("scenario") is not None:
            return self._scenario_index(place), False, False
        if place >= 2 * count:
            return self._scenario_index(place - count), False, False
        index = self._scenario_index(place // 2)
        has_example = self._pack.scenarios[index].demo is not None
        return index, has_example and place % 2 == 0, has_example and place % 2 == 1

    def _scenario_index(self, place: int) -> int:
        """The scenario played at ``place`` in the order of the pack's scenarios."""
        count = len(self._pack.scenarios)
        if self._only_scenario is not None:
            return self._only_scenario
        if self._scenario_order == "sequence":
            return place % count
        order = np.random.default_rng(place // count).permutation(count)
        return int(order[place % count])

    def _scenario_values(self) -> dict[str, Any]:
        """The values :data:`SCENARIO_SAMPLE_FIELDS` names, from the latest snapshot."""
        status = self._snapshot.scenario
        return {"scenario": f"{self._pack.name}/{status.scenario.name}",
                "scenario_outcome": status.outcome or "", "scenario_reason": status.reason,
                "scenario_seconds": status.seconds, "scenario_gates": status.gates_passed,
                "scenario_events": " ".join(status.events),
                "scenario_example": self._demo is not None}

    def replay_from(self, records: Sequence[bytes]) -> None:
        """Have a LAN match's steps show ``records``, in order, in place of what comes over the
        network: a player's records (each step's ``info["server_frame"]``) redraw exactly what
        that player saw, on the same machine. From now on, the env joins no server.

        :raises ValueError: the match is played on this computer, which replays from its seed
            and actions.
        """
        if self._lan is None:
            raise ValueError("a match played on this computer replays from its seed and actions")
        self._replay = deque(bytes(record) for record in records)

    def replay_bots_from(self, samples: Sequence[Mapping[str, Any]]) -> None:
        """From the next ``reset`` on, give every bot's car the controls its bot returned in a
        match that was played, in place of a bot: with that match's seed and actions, the
        match is played again, exactly in 1v1, and no bot's program is started.

        :param samples: the sample of each step of that match, in order, without the one
            its ``reset`` gave.
        :raises ValueError: the match is a LAN match, or a sample lacks a bot's car's
            returned controls.
        """
        if self._lan is not None:
            raise ValueError("a LAN match replays from its server's log, or from a player's "
                             "records (replay_from)")
        try:
            self._recorded_bots = {
                car: [Controls(*(sample[f"{car.name}_returned_{name}"]
                                 for name in _CONTROL_NAMES)) for sample in samples]
                for car in self._bots}
        except KeyError as error:
            raise ValueError(f"a sample has no {error.args[0]}: bots' cars replay from the "
                             f"controls their bots returned") from error

    def _snapshot_values(self) -> list[Any]:
        """The values :func:`sample_fields` names, from the latest snapshot."""
        if self._snapshot is None:
            return [None] * len(sample_fields(self._team_size))
        snapshot, match = self._snapshot, self._snapshot.match
        values: list[Any] = [
            match.phase.value, match.clock_ticks_left / TICKS_PER_SECOND, match.overtime,
            match.overtime_ticks / TICKS_PER_SECOND, match.score[Team.BLUE],
            match.score[Team.ORANGE], snapshot.goal.value if snapshot.goal else "",
            self._view.ball_cam, *snapshot.ball.position.tolist(),
            *snapshot.ball.velocity.tolist(),
        ]
        for car in snapshot.cars:
            controls = car.controls
            returned = (None,) * (len(_CONTROL_NAMES) + 1)
            if self._simulation is not None:
                returned = (*dataclasses.astuple(self._simulation.returned_controls[car.car]),
                            self._simulation.bot_events.get(car.car, ""))
            values += [*car.position.tolist(), *car.velocity.tolist(), car.yaw, car.pitch,
                       car.roll, car.boost, car.is_on_ground, car.is_supersonic,
                       car.is_demolished, car.touched_ball, car.was_demolished,
                       controls.throttle, controls.steer, controls.pitch, controls.yaw,
                       controls.roll, controls.jump, controls.boost, controls.handbrake,
                       *returned]
        return values

    def _lan_values(self) -> list[Any]:
        """The values :data:`LAN_SAMPLE_FIELDS` names, from the latest step's record."""
        frame = self._shown
        if frame is None:
            return [self._client_status.name.lower(), None, None, None]
        seat_index = match_cars(frame.team_size).index(self._view.car)
        return [self._client_status.name.lower(), frame.status.value, frame.number,
                frame.input_delays[seat_index]]

    def provenance(self) -> dict[str, Any]:
        """What a match depends on besides its seed and actions: the package versions, the
        collision meshes' SHA-256s, the cars a team and the tick rates; each car's bot, by
        its spec (``bots``) and in detail (``bot_details``: kind, id, version, the SHA-256
        of a hosted bot's folder, licence, whether it is deterministic, options); what a
        match replays from (``replay``: ``"seed and actions"``, or ``"seed, actions and
        returned controls"`` when a bot is not deterministic); in a LAN match, the server,
        how it was found, the seats, and each match's id and seed; with scenarios, the pack,
        its file's SHA-256, and the bot a scenario gives a car where ``bots`` names none."""
        every_bot = [*self._bots.values(), *(bot for bots in self._scenario_bots.values()
                                             for bot in bots.values())]
        provenance = {
            "soccar_gym_version": importlib.metadata.version("soccar-gym"),
            "rocketsim_version": _version_of("rocketsim"),
            "collision_meshes": dict(self._collision_meshes),
            "team_size": self._team_size,
            "car_bodies": {car.name: body.value for car, body in self._car_bodies.items()},
            "bots": {car.name: bot.spec for car, bot in self._bots.items()},
            "bot_details": {car.name: bot.record() for car, bot in self._bots.items()},
            "bot_wait_seconds": self._bot_wait_seconds,
            "on_bot_failure": self._on_bot_failure,
            "replay": ("seed and actions" if all(bot.deterministic for bot in every_bot)
                       else "seed, actions and returned controls"),
            "ticks_per_second": TICKS_PER_SECOND,
            "ticks_per_step": self._ticks_per_step,
            "gl_renderer": self._view.gl_renderer,
            "camera": dataclasses.asdict(self._camera_settings),
            "show_outcome": self._shows_outcome,
            "staircase": (None if not self._staircase_bots else
                          {"levels": list(STAIRCASE_LEVELS),
                           "start_level": self._staircase_start_level,
                           "level": self._staircase_level}),
            "input_mode": self._input_mode.value,
            "controller": dataclasses.asdict(self._controller_settings),
        }
        if self._pack is not None:
            provenance["scenarios"] = {
                "pack": self._pack.name, "sha256": self._pack.sha256,
                "names": [scenario.name for scenario in self._pack.scenarios],
                "bots": {name: {car.name: bot.spec for car, bot in bots.items()}
                         for name, bots in self._scenario_bots.items()},
                "only": (None if self._only_scenario is None
                         else self._pack.scenarios[self._only_scenario].name),
                "order": self._scenario_order, "attempt_start": self._attempt_start,
                "examples": self._examples,
                "attempt_countdown": self._countdown_ticks / TICKS_PER_SECOND}
        if self._lan is not None:
            provenance |= {
                "server": self._server, "server_address": self._lan.address,
                "server_found": self._lan.found, "seat": self._view.car.name,
                "seats": list(self._setup.seats),
                "matches": {f"{match_id:08x}": seed for match_id, seed in self._lan.seeds.items()},
            }
        return provenance

    def close(self) -> None:
        self._view.close()
        if self._lan is not None:
            self._lan.close()
        if self._simulation is not None:
            self._simulation.close()
        self._simulation = None
        self._snapshot = None
        self._is_reset = False

    def _pad(self, action: Any) -> Pad:
        """The pad ``action`` holds, as the input mode reads it."""
        if self._input_mode is InputMode.DIGITAL:
            return pad_from_buttons(buttons_from_action(action))
        return pad_from_analog(action)

    def _step_in_lan_match(self, action: Any) -> tuple[np.ndarray, float, bool, bool,
                                                        dict[str, Any]]:
        if not self._is_reset:
            raise ValueError("call reset before step")
        if self._is_over:
            raise ValueError("the match has ended: call reset")
        pad = self._pad(action)
        self._view.press_ball_cam(pad.ball_cam)
        if self._replay is None:
            record = self._lan.step(controls_from_pad(pad, self._controller_settings))
        elif self._replay:
            record = self._replay.popleft()
        else:
            raise ValueError("no recorded frame left to replay")
        return self._show(record)

    def _show(self, record: bytes) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Show a step's record (a LAN client's status, and the server frame it shows, if any)
        and say what it means for the episode."""
        status = ClientStatus(record[0])
        frame = ServerFrame.unpack(record[1:]) if len(record) > 1 else None
        self._client_status, self._shown = status, frame
        reward = 0.0
        if frame is None:
            self._view.show_notice(_NOTICES_WITHOUT_MATCH[status])
        else:
            reward = self._show_frame(frame, status)
        terminated = (frame is not None and frame.status is RoomStatus.ENDED
                      and self._snapshot.match.phase is Phase.ENDED)
        truncated = status is ClientStatus.GONE or (
            frame is not None and frame.status in (RoomStatus.STOPPED, RoomStatus.CLOSING))
        self._is_over = terminated or truncated
        return (self._observation(), reward, terminated, truncated,
                {**self._info(), "server_frame": record})

    def _show_frame(self, frame: ServerFrame, status: ClientStatus) -> float:
        """Show ``frame``'s snapshot from the seat's car; return the reward since the last."""
        snapshot = Snapshot.unpack(frame.snapshot)
        notice = _notice(frame, status)
        previous, self._snapshot = self._snapshot, snapshot
        if previous is None or snapshot.step < previous.step:
            self._view.start(snapshot, notice)
            return 0.0
        seconds = (snapshot.step - previous.step) * TICKS_PER_STEP / TICKS_PER_SECOND
        self._view.advance(snapshot, seconds, notice)
        team = self._view.car.team
        other = next(other for other in TEAMS if other is not team)
        return float(snapshot.match.score[team] - previous.match.score[team]
                     - (snapshot.match.score[other] - previous.match.score[other]))

    def _observation(self) -> np.ndarray:
        if self._snapshot is None:
            return np.zeros(self.observation_space.shape, np.float32)
        snapshot = self._snapshot
        ball = snapshot.ball
        values: list[float] = [*ball.position.tolist(), *ball.velocity.tolist(),
                               *ball.angular_velocity.tolist()]
        for car in snapshot.cars:
            values += [*car.position.tolist(), *car.velocity.tolist(),
                       *car.angular_velocity.tolist(), *car.forward.tolist(), *car.up.tolist(),
                       car.boost, car.is_on_ground, car.has_flip_or_jump, car.is_supersonic,
                       car.is_demolished]
        values += snapshot.pads_active
        match = snapshot.match
        values += [match.clock_ticks_left / TICKS_PER_SECOND, match.score[Team.BLUE],
                   match.score[Team.ORANGE], match.overtime]
        if snapshot.scenario is not None:
            gate, status = snapshot.scenario.next_gate, snapshot.scenario
            values += ([0.0] * SCENARIO_VALUES if gate is None else
                       [*gate.position, gate.radius,
                        len(status.scenario.gates) - status.gates_passed])
        return np.array(values, dtype=np.float32)

    def _info(self) -> dict[str, Any]:
        if self._snapshot is None:
            info: dict[str, Any] = {"phase": None, "blue_score": None, "orange_score": None}
        else:
            match = self._snapshot.match
            info = {"phase": match.phase.value, "blue_score": match.score[Team.BLUE],
                    "orange_score": match.score[Team.ORANGE]}
        if self._lan is not None:
            info["seat"] = self._view.car.name
        if self._staircase_bots:
            info["staircase_level"] = self._staircase_level
        if self._pack is not None:
            info |= self._scenario_values()
            info["scenario_events"] = list(self._snapshot.scenario.events)
        return info


def _lan_setup(server: str | None, seat: str | None, seats: Sequence[str] | None,
               team_size: int, match_seconds: float, ticks_per_step: int) -> Setup | None:
    """A LAN match's setup, from the env's arguments; None for a match on this computer.

    :raises ValueError: an argument that does not make a LAN match.
    """
    if server is None:
        if seat is not None or seats is not None:
            raise ValueError("seat and seats are for a LAN match: give its server too")
        return None
    if not isinstance(server, str) or not server:
        raise ValueError(f"server {server!r}: 'auto', 'HOST' or 'HOST:PORT'")
    if ticks_per_step != TICKS_PER_STEP:
        raise ValueError(f"ticks_per_step {ticks_per_step!r}: a LAN match plays "
                         f"{TICKS_PER_STEP} a step")
    if isinstance(seats, str) or not isinstance(seats, Sequence):
        raise ValueError(f"seats {seats!r}: the cars players drive, such as ['blue1', 'orange1']")
    try:
        setup = Setup(team_size, tuple(seats), match_seconds)
    except ProtocolError as error:
        raise ValueError(str(error)) from None
    if seat not in setup.seats:
        raise ValueError(f"seat {seat!r}: one of the seats players drive, {list(setup.seats)}")
    return setup


def _notice(frame: ServerFrame, status: ClientStatus) -> Notice | None:
    """What a LAN player's frame says over the match, from the client's status and the room's;
    None leaves the match's own banner."""
    if status is ClientStatus.LOST:
        return Notice("CONNECTION LOST", "waiting for the server")
    if status is ClientStatus.GONE:
        return Notice("DISCONNECTED", "the server is gone")
    names = ", ".join(car.name for car in match_cars(frame.team_size) if car in frame.waiting_for)
    if frame.status is RoomStatus.LOBBY:
        return Notice("WAITING", f"for {names}") if names else None
    if frame.status is RoomStatus.PAUSED:
        return Notice("PAUSED", f"waiting for {names}" if names else "")
    if frame.status is RoomStatus.RESUMING:
        return Notice(str(math.ceil(frame.status_ticks / TICKS_PER_SECOND)), "RESUMING")
    if frame.status is RoomStatus.STOPPED:
        return Notice("MATCH OVER", "ended by the experimenter")
    if frame.status is RoomStatus.CLOSING:
        return Notice("SERVER CLOSED")
    return None


def _version_of(package: str) -> str | None:
    """``package``'s installed version, or None where it is not installed."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
