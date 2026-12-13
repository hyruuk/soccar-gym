"""A scenario: one situation with a goal, played as one attempt.

A scenario says where the ball and the cars start, what passes an attempt, what fails it, and
how long it may last. What happens in an attempt is told in *marks*, the names of things the
player's car did or that happened to the ball during a tick (:data:`MARKS`):

================  ============================================================================
``goal``          the ball crossed orange's goal line
``conceded``      the ball crossed blue's goal line
``touch``         the player's car touched the ball
``aerial_touch``  it touched the ball while off its wheels (fewer than three of them on a
                  surface just before), the ball's centre above :data:`AERIAL_BALL_HEIGHT`
``ball_landed``   the ball came down onto the floor
``landed``        the player's car came down onto its wheels after
                  :data:`LANDING_AIR_SECONDS` or more in the air
``gates``         the player's car passed the last of the scenario's gates, each in its turn
``save``          :data:`SAVE_SECONDS` after the player's car last touched the ball, the ball
                  is not moving at the player's goal
``wall_touch``    it touched the ball while driving on a wall: on its wheels just before, on a
                  surface steeper than :data:`WALL_DEGREES`
``fast_aerial``   an ``aerial_touch`` by a car that jumped twice on its way up: the second
                  jump, not a dodge
``carry``         the ball rode on the car, which was on its wheels, for
                  :data:`CARRY_SECONDS`: its centre :data:`CARRY_ABOVE` over the car along the
                  car's up axis and less than :data:`CARRY_BESIDE` off that axis
``flick``         a touch in a dodge, at most :data:`FLICK_SECONDS` after a ``carry`` ended,
                  that left the ball at least :data:`FLICK_SPEED_GAIN` faster than it was when
                  the dodge began
``wavedash``      the car came down onto its wheels at most :data:`WAVEDASH_SECONDS` after it
                  dodged, at least :data:`WAVEDASH_SPEED_GAIN` faster over the floor than it
                  was just before the dodge
``half_flip``     at most :data:`HALF_FLIP_SECONDS` after a backward dodge the car was on its
                  wheels, facing at least :data:`HALF_FLIP_DEGREES` away from where it faced
                  when it dodged
``speed_flip``    the car came down onto its wheels at most :data:`SPEED_FLIP_SECONDS` after
                  a dodge :data:`SPEED_FLIP_DEGREES` off straight ahead, its nose never more
                  than :data:`SPEED_FLIP_NOSE_DEGREES` below level on the way: a diagonal
                  flip, cancelled
``reverse``       the car drove backward on its wheels, at :data:`REVERSE_SPEED` or more
``supersonic``    the car reached supersonic speed, which takes the boost
``drift``         the car slid for :data:`DRIFT_SECONDS` on its wheels with the powerslide
                  held: its path :data:`DRIFT_DEGREES` or more off its nose, at
                  :data:`DRIFT_SPEED` or more
``double_jump``   the car jumped a second time in the air, the stick let go
``dodge``         the car dodged: a second jump with the stick pushed, which flips it
``full_boost``    the car's boost came to 100, from less
``demolition``    another car was demolished
``time``          the time limit ran out (with ``after_time="until_ball_lands"``, the ball
                  then touched the floor, or still hangs where it was set, untouched)
================  ============================================================================

An attempt is passed on the first tick with one of the scenario's ``passes``, and failed on the
first with one of its ``fails`` or with ``time``; a tick with both passes. A goal that neither
passes nor fails it puts the ball back where it started. With
``after_time="pass"``, ``time`` passes it instead: the scenario is to hold out, a save say.

A pass or a fail can ask for how, not only for what: a *chain* is marks joined by ``then``,
``"aerial_touch then goal"``, and holds on the tick of its last mark if its marks came in that
order (:func:`chain_of`). After a mark that is a touch of the ball (:data:`TOUCH_MARKS`), a
touch that is not that mark again, nor the chain's next, takes the chain back to its start: so
the goal has to come off the touch in the air, not off a tap on the floor after it. A scenario
that passes on ``"aerial_touch then goal"`` and fails on ``"goal"`` is failed by a goal scored
any other way, since a tick with both passes.

A scenario's ``instructions`` and ``explanation`` can name the player's inputs in braces,
``"Hold {boost}"`` (:data:`INPUT_NAMES`): whoever shows the text puts in what holds that input
for this player, a key or a controller's button (:func:`worded`).

Where the numbers of the trick marks come from. ``carry``, ``flick`` and ``wavedash`` are as
rocket-drills and subtr-actor, two published analysers of Rocket League play, count them. The
others are this package's, set from what the mechanic does in RocketSim: a half-flip scripted
here lands 1.2 s after its dodge, facing 164 degrees away, where a plain backflip lands facing
the way it faced; a speed flip's nose stays within 26 degrees of level and it lands after
1.1 s, where the same flip left to turn tips the nose 68 degrees down or more. Guides to the speed flip
ask for a dodge 20 to 45 degrees off the line of travel.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..match import TICKS_PER_SECOND, Car, Team

Vector = tuple[float, float, float]

#: The car the player drives: blue's first.
PLAYER = Car(Team.BLUE, 1)
#: The height of the ball's centre when it rests on the floor, and of a car's origin on its
#: wheels (RocketSim's).
BALL_REST_Z, CAR_REST_Z = 93.15, 17.0
#: A touch is an aerial touch when the ball's centre is above this: out of a grounded car's
#: reach.
AERIAL_BALL_HEIGHT = 250.0
#: A car lands when its wheels come down after at least this long in the air.
LANDING_AIR_SECONDS = 0.25
#: A ball is saved when, this long after the player's car touched it, it does not move at the
#: player's goal.
SAVE_SECONDS = 1.0
#: A car drives on a wall when the surface under its wheels is steeper than this.
WALL_DEGREES = 60.0
#: The ball rides on a car while its centre is this far over the car's own, along the car's up
#: axis (it rests on an Octane's roof at 133), and less than this far off that axis.
CARRY_ABOVE, CARRY_BESIDE = (100.0, 230.0), 110.0
#: How long the ball has to ride for a carry.
CARRY_SECONDS = 1.0
#: A flick comes at most this long after a carry ended, and speeds the ball up by this (uu/s).
FLICK_SECONDS, FLICK_SPEED_GAIN = 0.7, 325.0
#: A wavedash lands at most this long after its dodge, this much faster (uu/s).
WAVEDASH_SECONDS, WAVEDASH_SPEED_GAIN = 0.3, 350.0
#: A half-flip has the car on its wheels this soon after a backward dodge, turned this far.
HALF_FLIP_SECONDS, HALF_FLIP_DEGREES = 1.5, 135.0
#: A speed flip's dodge is this far off straight ahead, lands this soon, and keeps the nose
#: at most this far below level.
SPEED_FLIP_DEGREES, SPEED_FLIP_SECONDS, SPEED_FLIP_NOSE_DEGREES = (15.0, 50.0), 1.25, 30.0
#: A car drives backward when it moves this fast (uu/s) against its nose, on its wheels.
REVERSE_SPEED = 300.0
#: A car drifts while, the powerslide held, it moves this far off its nose at this speed
#: (uu/s) or more, and has for this long. At full lock without the powerslide a car's path
#: is at most 4 degrees off its nose at 1400 uu/s, and 15 as it pulls away from rest.
DRIFT_DEGREES, DRIFT_SPEED, DRIFT_SECONDS = 25.0, 500.0, 0.2
#: What a scenario's ``passes`` and ``fails`` may name.
MARKS = ("goal", "conceded", "touch", "aerial_touch", "ball_landed", "landed", "gates",
         "save", "wall_touch", "fast_aerial", "carry", "flick", "wavedash", "half_flip",
         "speed_flip", "reverse", "supersonic", "drift", "double_jump", "dodge", "full_boost",
         "demolition")
#: The marks that take a ball.
BALL_MARKS = frozenset({"goal", "conceded", "touch", "aerial_touch", "ball_landed", "save",
                        "wall_touch", "fast_aerial", "carry", "flick"})
#: The marks that are a touch of the ball by the player's car: each comes with ``touch``.
TOUCH_MARKS = frozenset({"touch", "aerial_touch", "wall_touch", "fast_aerial", "flick"})
#: What joins a chain's marks in a scenario's ``passes`` and ``fails``.
THEN = "then"
#: What ``after_time`` may be: fail at 0:00, play on until the ball touches the floor and fail
#: then, or pass at 0:00.
AFTER_TIME = ("fail", "until_ball_lands", "pass")
#: The inputs a scenario's text can name in braces, and what each is called where nobody
#: says what holds it: for a player, the play window puts in the key or the button.
INPUT_NAMES: Mapping[str, str] = MappingProxyType({
    "throttle": "the throttle", "reverse": "reverse", "steer": "the stick",
    "pitch": "the stick", "forward": "the stick forward", "jump": "the jump button",
    "boost": "the boost button",
    "powerslide": "the powerslide button", "ball_cam": "the ball cam button",
    "air_roll_left": "air roll left", "air_roll_right": "air roll right", "any": "any key"})
_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*\Z")
_INPUT = re.compile(r"\{(\w*)\}")
_ZERO: Vector = (0.0, 0.0, 0.0)


def worded(text: str, names: Mapping[str, str] | None = None) -> str:
    """``text`` with each input it names in braces, ``{boost}``, put in words: by ``names``,
    and by :data:`INPUT_NAMES` for an input that ``names`` leaves out. The first letter of a
    sentence that starts with one is a capital.

    :raises ValueError: the text names in braces what is not an input.
    """
    def said(match: re.Match) -> str:
        name = match.group(1)
        if name not in INPUT_NAMES:
            raise ValueError(f"{{{name}}} is not an input: {sorted(INPUT_NAMES)}")
        word = (names or {}).get(name) or INPUT_NAMES[name]
        before = text[:match.start()].rstrip()
        return word[:1].upper() + word[1:] if not before or before[-1] in ".:!?\n" else word

    return _INPUT.sub(said, text)


def chain_of(entry: str) -> tuple[str, ...]:
    """The marks of an entry of a scenario's ``passes`` or ``fails``, in their order: one for
    a mark, several for a chain, ``"aerial_touch then goal"``."""
    words = entry.split()
    if len(words) % 2 == 0 or any(word != THEN for word in words[1::2]):
        return (entry,)                 # Not marks joined by ``then``: no mark at all.
    return tuple(words[::2])


class Chain:
    """How far a chain of marks has come in an attempt (:func:`chain_of`).

    :ivar steps: its marks.
    :ivar reached: how many of them have come, in their order.
    """

    def __init__(self, entry: str) -> None:
        self.steps = chain_of(entry)
        self.reached = 0

    def take(self, marks: frozenset[str] | set[str]) -> bool:
        """Take a tick's marks; whether the chain holds on this tick. A chain that held
        starts over."""
        latest = self.steps[self.reached - 1] if self.reached else None
        if (latest in TOUCH_MARKS and "touch" in marks and latest not in marks
                and self.steps[self.reached] not in marks):
            self.reached = 0            # Another touch of the ball came between.
        if self.steps[self.reached] in marks:
            self.reached += 1
        if self.reached == len(self.steps):
            self.reached = 0
            return True
        return False


def _vector(value, what: str) -> Vector:
    try:
        x, y, z = (float(number) for number in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} {value!r}: three numbers") from None
    if not all(math.isfinite(number) for number in (x, y, z)):
        raise ValueError(f"{what} {value!r}: three finite numbers")
    return (x, y, z)


def _number(value, what: str, lowest: float = -math.inf, highest: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not lowest <= value <= highest:
        raise ValueError(f"{what} {value!r}: a number from {lowest} to {highest}")
    return float(value)


@dataclass(frozen=True)
class BallStart:
    """Where the ball starts: its position (uu), velocity (uu/s) and angular velocity (rad/s).

    A ball started with no velocity stays where it is, in the air too, until a car touches it.
    """

    position: Vector = (0.0, 0.0, BALL_REST_Z)
    velocity: Vector = _ZERO
    angular_velocity: Vector = _ZERO

    def __post_init__(self) -> None:
        for name in ("position", "velocity", "angular_velocity"):
            object.__setattr__(self, name, _vector(getattr(self, name), f"the ball's {name}"))


@dataclass(frozen=True)
class CarStart:
    """Where a car starts.

    :ivar position: its origin, in uu; on its wheels it rests at :data:`CAR_REST_Z`.
    :ivar yaw, pitch, roll: its rotation, in radians.
    :ivar velocity, angular_velocity: in uu/s and rad/s.
    :ivar boost: 0 to 100; None for the scenario's ``boost``.
    :ivar jumped_ago: for a car that starts in the air: the seconds since it jumped. RocketSim
        takes a car set in the air for one that never jumped, which keeps its dodge until it
        lands; with this, it has what a car that jumped so long ago has left.
    :ivar bot: the bot that drives it (:data:`~soccar_gym.bots.BOT_NAMES`); None for the
        default one. The player's car has none.
    """

    position: Vector
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    velocity: Vector = _ZERO
    angular_velocity: Vector = _ZERO
    boost: float | None = None
    jumped_ago: float | None = None
    bot: str | None = None

    def __post_init__(self) -> None:
        for name in ("position", "velocity", "angular_velocity"):
            object.__setattr__(self, name, _vector(getattr(self, name), f"a car's {name}"))
        for name in ("yaw", "pitch", "roll"):
            object.__setattr__(self, name, _number(getattr(self, name), f"a car's {name}"))
        if self.boost is not None:
            object.__setattr__(self, "boost", _number(self.boost, "a car's boost", 0.0, 100.0))
        if self.jumped_ago is not None:
            object.__setattr__(self, "jumped_ago",
                               _number(self.jumped_ago, "a car's jumped_ago", 0.0))
        if self.bot is not None and not isinstance(self.bot, str):
            raise ValueError(f"a car's bot {self.bot!r}: a bot's name")


@dataclass(frozen=True)
class Gate:
    """A ring to pass through: a disc in the air, which nothing collides with.

    :ivar position: its centre, in uu.
    :ivar radius: in uu; the car's origin has to cross the disc.
    :ivar normal: the direction the disc faces.
    :ivar one_way: whether only a pass along ``normal`` counts; otherwise both ways do.
    """

    position: Vector
    radius: float = 250.0
    normal: Vector = (0.0, 1.0, 0.0)
    one_way: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _vector(self.position, "a gate's position"))
        object.__setattr__(self, "radius", _number(self.radius, "a gate's radius", 1.0))
        normal = _vector(self.normal, "a gate's normal")
        length = math.sqrt(sum(part * part for part in normal))
        if length < 1e-6:
            raise ValueError(f"a gate's normal {self.normal!r}: a direction, not zero")
        object.__setattr__(self, "normal", tuple(part / length for part in normal))
        if not isinstance(self.one_way, bool):
            raise ValueError(f"a gate's one_way {self.one_way!r}: true or false")


@dataclass(frozen=True)
class Scenario:
    """One situation with a goal.

    :ivar name: what it is called in files and logs: lower-case words joined by hyphens.
    :ivar title: its name on screen.
    :ivar instructions: one line that tells the player what to do.
    :ivar explanation: what a lesson has to say before the attempt starts, a paragraph a line;
        "" for none. A scenario with one is a lesson: its instructions stay on screen while
        it is played.
    :ivar cars: where each car that takes part starts; the player's (:data:`PLAYER`) always
        does. A car of the match that is left out is held out of play for the whole attempt.
    :ivar ball: where the ball starts, or None for a scenario without a ball.
    :ivar gates: the rings to pass, in order.
    :ivar passes, fails: the marks that pass and that fail an attempt (:data:`MARKS`).
    :ivar time_limit: seconds; None for no limit. A scenario with neither a limit nor a way to
        pass or fail never ends: free play.
    :ivar after_time: one of :data:`AFTER_TIME`.
    :ivar boost: the boost each car starts with, unless its start says otherwise.
    :ivar unlimited_boost: whether boosting uses none up.
    :ivar pads: whether the boost pads are there to pick up.
    :ivar ball_cam: whether the player's camera starts on ball cam; car cam if not. The
        player's ball cam button switches as ever.
    :ivar demo: the driver that demonstrates it and the driver's parameters,
        ``{"driver": "pilot", "aim": "shot"}`` (:mod:`soccar_gym.scenarios.demos`); None for
        a scenario without a demonstration.
    :raises ValueError: a value that does not make a scenario.
    """

    name: str
    cars: Mapping[Car, CarStart]
    ball: BallStart | None = field(default_factory=BallStart)
    title: str = ""
    instructions: str = ""
    explanation: str = ""
    gates: tuple[Gate, ...] = ()
    passes: tuple[str, ...] = ()
    fails: tuple[str, ...] = ()
    time_limit: float | None = 10.0
    after_time: str = "fail"
    boost: float = 100.0
    unlimited_boost: bool = True
    pads: bool = False
    ball_cam: bool = True
    demo: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise ValueError(f"scenario name {self.name!r}: lower-case letters and digits, in "
                             f"words joined by hyphens")
        what = f"scenario {self.name}"
        for name in ("title", "instructions", "explanation"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{what}: its {name} is text")
        for name in ("instructions", "explanation"):
            try:
                worded(getattr(self, name))
            except ValueError as error:
                raise ValueError(f"{what}: its {name}: {error}") from None
        cars = dict(self.cars)
        if PLAYER not in cars or not all(isinstance(car, Car) and isinstance(start, CarStart)
                                         for car, start in cars.items()):
            raise ValueError(f"{what}: cars and where each starts, {PLAYER.name}'s among them")
        if cars[PLAYER].bot is not None:
            raise ValueError(f"{what}: the player drives {PLAYER.name}, no bot does")
        object.__setattr__(self, "cars", MappingProxyType(cars))
        if self.ball is not None and not isinstance(self.ball, BallStart):
            raise ValueError(f"{what}: its ball is a BallStart, or None")
        object.__setattr__(self, "gates", tuple(self.gates))
        if not all(isinstance(gate, Gate) for gate in self.gates):
            raise ValueError(f"{what}: its gates are Gates")
        for name in ("passes", "fails"):
            marks = (getattr(self, name),) if isinstance(getattr(self, name), str) \
                else tuple(getattr(self, name))
            unknown = [mark for mark in marks if not isinstance(mark, str)
                       or not all(step in MARKS for step in chain_of(mark))]
            if unknown:
                raise ValueError(f"{what}: {name} {unknown} are not marks, {list(MARKS)}, "
                                 f"nor marks joined by {THEN!r}")
            object.__setattr__(self, name, tuple(f" {THEN} ".join(chain_of(mark))
                                                 for mark in marks))
        if set(self.passes) & set(self.fails):
            raise ValueError(f"{what}: {sorted(set(self.passes) & set(self.fails))} both pass "
                             f"and fail it")
        counted = {step for mark in self.passes + self.fails for step in chain_of(mark)}
        if "gates" in counted and not self.gates:
            raise ValueError(f"{what}: it counts on gates and has none")
        if self.ball is None and BALL_MARKS & counted:
            raise ValueError(f"{what}: it counts on the ball and has none")
        if self.time_limit is not None:
            limit = _number(self.time_limit, f"{what}: time_limit", 1.0 / TICKS_PER_SECOND)
            object.__setattr__(self, "time_limit", limit)
        if self.after_time not in AFTER_TIME:
            raise ValueError(f"{what}: after_time {self.after_time!r} is not one of "
                             f"{list(AFTER_TIME)}")
        if self.time_limit is None and self.after_time != "fail":
            raise ValueError(f"{what}: after_time {self.after_time!r}, and it has no time limit")
        if self.time_limit is not None and not self.passes and self.after_time != "pass":
            raise ValueError(f"{what}: with a time limit, something has to pass it")
        if self.after_time == "until_ball_lands" and self.ball is None:
            raise ValueError(f"{what}: until_ball_lands, and it has no ball")
        object.__setattr__(self, "boost", _number(self.boost, f"{what}: boost", 0.0, 100.0))
        for name in ("unlimited_boost", "pads", "ball_cam"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{what}: {name} is true or false")
        if self.demo is not None:
            if not isinstance(self.demo, Mapping) or not isinstance(self.demo.get("driver"), str):
                raise ValueError(f"{what}: demo {self.demo!r}: a driver's name, as driver, "
                                 f"and its parameters")
            object.__setattr__(self, "demo", MappingProxyType(dict(self.demo)))

    @property
    def time_limit_ticks(self) -> int | None:
        """The time limit in physics ticks, or None without one."""
        return None if self.time_limit is None else round(self.time_limit * TICKS_PER_SECOND)

    @property
    def team_size(self) -> int:
        """The cars a team a match needs for this scenario's cars."""
        return max(car.number for car in self.cars)


@dataclass(frozen=True)
class ScenarioStatus:
    """An attempt at one moment, as the on-screen display, the observation and the logs read it.

    :ivar waiting: whether the attempt has yet to start (it waits for the player's first input,
        or for its countdown).
    :ivar outcome: ``"passed"`` or ``"failed"`` once it is over, else None.
    :ivar reason: the mark that ended it.
    :ivar ticks: the physics ticks it has been live for.
    :ivar ticks_left: the ticks left of its time limit, or None without one.
    :ivar gates_passed: how many of its gates the player has passed.
    :ivar events: the marks of the latest step, in alphabetical order.
    """

    scenario: Scenario
    waiting: bool
    outcome: str | None
    reason: str
    ticks: int
    ticks_left: int | None
    gates_passed: int
    events: tuple[str, ...] = ()

    @property
    def seconds(self) -> float:
        """The seconds the attempt has been live for."""
        return self.ticks / TICKS_PER_SECOND

    @property
    def next_gate(self) -> Gate | None:
        """The gate to pass next, or None when none is left."""
        gates = self.scenario.gates
        return gates[self.gates_passed] if self.gates_passed < len(gates) else None
