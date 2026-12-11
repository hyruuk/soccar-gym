"""An attempt at a scenario, as a simulation: a match's, with the attempt's rules, start and
watch in place of a match's."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from ..bots import DEFAULT_BOT
from ..bots.recorded import RecordedDriver
from ..bots.registry import BotDescription, resolve
from ..controls import Controls
from ..match import COUNTDOWN_TICKS, Car, CarBody
from ..simulation import MatchSimulation
from .model import PLAYER, Scenario
from .rules import ScenarioRules
from .start import place
from .watch import Watch


def attempt_simulation(scenario: Scenario, team_size: int = 1, ticks_per_step: int = 2,
                       client_cars: Iterable[Car] = (PLAYER,),
                       rng: np.random.Generator | None = None,
                       car_bodies: Mapping[Car, CarBody] | None = None,
                       bots: Mapping[Car, str | BotDescription] | None = None,
                       start: str = "input", countdown_ticks: int = COUNTDOWN_TICKS,
                       bot_wait_seconds: float | None = None, on_bot_failure: str = "raise",
                       recorded: Mapping[Car, Sequence[Controls]] | None = None,
                       ) -> MatchSimulation:
    """A simulation of one attempt at ``scenario``.

    :param team_size: cars a team; the scenario's cars have to be among them.
    :param client_cars: the cars clients drive; bots drive the others that take part.
    :param bots: the bot of a car, over the one the scenario names for it; a spec, or what
        one resolved to (:mod:`~soccar_gym.bots.registry`).
    :param start: how the attempt starts (:data:`~soccar_gym.scenarios.rules.ATTEMPT_STARTS`).
    :param countdown_ticks: how long a ``"countdown"`` start holds everything still.
    :param bot_wait_seconds: how long a step waits for hosted bots, as a simulation takes it.
    :param on_bot_failure: what a step does when a hosted bot's program failed, likewise.
    :param recorded: the controls the bot of each car returned, step by step, in an attempt
        that was played: the cars are given them again, and no bot's program is started.
    :raises ValueError: the scenario does not fit the match, or an argument is not one of a
        simulation's.
    """
    client_cars = tuple(client_cars)
    named = {car: car_start.bot for car, car_start in scenario.cars.items()
             if car_start.bot is not None and car not in client_cars}
    chosen = {**named, **(bots or {})}
    simulation = MatchSimulation(
        team_size, 1, ticks_per_step, client_cars,
        np.random.default_rng(0) if rng is None else rng, car_bodies,
        chosen if recorded is None else None, bot_wait_seconds, on_bot_failure,
        rules=ScenarioRules(scenario, start, countdown_ticks),
        start=lambda arena: place(arena, scenario), watch=Watch(scenario))
    for car, controls in (recorded or {}).items():
        simulation.set_driver(car, resolve(chosen.get(car, DEFAULT_BOT)).spec,
                              RecordedDriver(controls))
    return simulation
