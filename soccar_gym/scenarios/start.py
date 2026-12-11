"""Setting an arena up for an attempt: the scenario's start, written into a new arena."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model import Scenario

if TYPE_CHECKING:
    from ..engine import SoccarArena


def place(arena: SoccarArena, scenario: Scenario) -> None:
    """Write ``scenario``'s start into ``arena``: the ball, each car that takes part, the boost
    and the pads; the arena's other cars are held out of play.

    :raises ValueError: the scenario has a car the arena has not.
    """
    missing = [car.name for car in scenario.cars if car not in arena.cars]
    if missing:
        raise ValueError(f"scenario {scenario.name}: this match has no {missing}; it takes "
                         f"{scenario.team_size} cars a team")
    arena.set_boost_use(unlimited=scenario.unlimited_boost)
    arena.set_pads(scenario.pads)
    if scenario.ball is None:
        arena.remove_ball()
    else:
        arena.place_ball(scenario.ball.position, scenario.ball.velocity,
                         scenario.ball.angular_velocity)
    for car in arena.cars:
        start = scenario.cars.get(car)
        if start is None:
            arena.hold_out(car)
        else:
            arena.place_car(car, start.position, start.yaw, start.pitch, start.roll,
                            start.velocity, start.angular_velocity,
                            scenario.boost if start.boost is None else start.boost,
                            start.jumped_ago)
