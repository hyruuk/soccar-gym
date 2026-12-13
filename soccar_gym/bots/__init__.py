"""The bots: who drives each car that no client does.

A match names a bot for each such car (:data:`BOT_NAMES`); unless it does, the car's bot is the
scripted chaser this package began with (:mod:`soccar_gym.bot`). Each step, a bot's driver
reads the match (:class:`BotView`) and gives its car's controls.

- ``"chaser"``: goes for the ball when it is its team's nearest car, and waits behind the ball
  otherwise. It jumps only to come free.
- ``"beast"``: Beast from the East, a bot of the RLBot community by NicEastvillage
  (:mod:`soccar_gym.bots.beast`, MIT licence). It dodges into its shots, clears, saves,
  carries the ball and collects boost. It plays for itself: with teammates, it does not rotate.

A match can also name a bot that this package does not hold, one of RLBot's pack or any bot
written for RLBot, whose program then runs beside the match
(:mod:`soccar_gym.bots.registry`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..controls import Controls
from ..match import Car, CarBody, MatchState

#: The bots a match can name, and the one that drives a car when it names none.
BOT_NAMES = ("chaser", "beast")
DEFAULT_BOT = "chaser"
#: Nobody at the wheel: a car that stands where it was put, for a scenario that needs one. A
#: scenario's file can name it; the menus offer the bots that play.
PARKED = "parked"
#: What a match can do with a car whose hosted bot's program has failed: raise the failure,
#: leave the car idle, or hand it to the chaser.
BOT_FAILURE_POLICIES = ("raise", "idle", "chaser")


@dataclass(frozen=True)
class BotView:
    """A match as a bot reads it, at the start of a step.

    :ivar cars: every car, blue's then orange's.
    :ivar car_states: each car's state, RocketSim's ``CarState``.
    :ivar ball: the ball's state, RocketSim's ``BallState``.
    :ivar pads_active, pad_cooldowns: for each boost pad, in RocketSim's order, whether it can be
        picked up and the seconds until it can.
    :ivar pad_spots: each boost pad's position (uu) and whether it is big.
    :ivar match: the phase, the clock and the score.
    :ivar takes_controls: whether each car obeys its controls now: not in a countdown, and not
        while demolished.
    :ivar tick: physics ticks' worth of steps the match has played.
    :ivar ticks_per_second, ticks_per_step: the match's tick rates.
    :ivar predict_ball: the ball's coming states, ``predict_ball(count, ticks_apart)``, with
        nothing but the arena in its way.
    :ivar physics_tick: the ticks physics has run for, which a countdown holds still; RocketSim
        dates a car's latest ball hit by it (``CarState.ball_hit_info``).
    :ivar car_bodies: each car's body.
    """

    cars: tuple[Car, ...]
    car_states: Mapping[Car, Any]
    ball: Any
    pads_active: Sequence[bool]
    pad_cooldowns: Sequence[float]
    pad_spots: Sequence[tuple[tuple[float, float, float], bool]]
    match: MatchState
    takes_controls: Mapping[Car, bool]
    tick: int
    ticks_per_second: int
    ticks_per_step: int
    predict_ball: Callable[[int, int], list]
    physics_tick: int
    car_bodies: Mapping[Car, CarBody]

    @property
    def seconds(self) -> float:
        """How long the match has been played, in seconds."""
        return self.tick / self.ticks_per_second

    @property
    def step_seconds(self) -> float:
        """How long a step's controls last, in seconds."""
        return self.ticks_per_step / self.ticks_per_second


class Driver(Protocol):
    """A bot at the wheel of one car."""

    def controls(self, view: BotView) -> Controls:
        """The controls for its car over the step that starts at ``view``."""


class ParkedDriver:
    """Nobody at the wheel: the car is left alone."""

    def controls(self, view: BotView) -> Controls:
        return Controls()


def make_driver(name: str, car: Car, cars: Sequence[Car]) -> Driver:
    """The bot ``name`` at the wheel of ``car``, one of a match's ``cars``.

    :raises ValueError: ``name`` is not one of :data:`BOT_NAMES`, nor :data:`PARKED`.
    """
    if name == PARKED:
        return ParkedDriver()
    if name == "chaser":
        from .chaser import ChaserDriver
        return ChaserDriver(car)
    if name == "beast":
        from .beast_driver import BeastDriver
        return BeastDriver(car, cars)
    raise ValueError(f"bot {name!r}: one of {list(BOT_NAMES)}")
