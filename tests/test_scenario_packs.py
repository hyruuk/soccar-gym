"""The packs that come with soccar-gym: each scenario can be passed, not by doing nothing, and
not by the plain way round the mechanic it is there to teach."""

import pytest
from scripted import (Aerial, Carry, DodgeShot, DriveAtBall, HalfFlip, Pilot, SpeedFlip,
                      Wavedash, fly)

from soccar_gym.controls import NO_CONTROLS
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.files import BUILT_IN_FOLDER, load_pack

#: The scripted driver that passes a scenario, where it is not the pilot going straight at its
#: target.
PILOTS = {
    "basics/open-goal": lambda: Pilot(aim="shot"),
    "basics/rolling-ball": lambda: Pilot(aim="shot"),
    "basics/double-jump": lambda: Pilot(jumps=2),
    "basics/aerial-shot": lambda: Pilot(aim="shot"),
    "basics/save": lambda: Pilot(aim="block"),
    "mechanics/power-shot": DodgeShot,
    "mechanics/wall-touch": DriveAtBall,
    "mechanics/half-flip": HalfFlip,
    "mechanics/fast-aerial": Aerial,
    "mechanics/wavedash": Wavedash,
    "mechanics/carry": Carry,
    "mechanics/catch": Carry,
    "mechanics/flick": lambda: Carry(flick_at=90),
    "mechanics/speed-flip": SpeedFlip,
    "mechanics/kickoff": SpeedFlip,
}
#: Ways round a mechanic, which must not pass the scenario that teaches it.
PLAIN_WAYS = {
    "mechanics/power-shot": {"driving into the ball": DriveAtBall},
    "mechanics/half-flip": {"a backflip left to turn": lambda: HalfFlip(cancel=False)},
    "mechanics/fast-aerial": {"one jump": lambda: Aerial(second_jump_at=None, cruise=1200.0)},
    "mechanics/wavedash": {"a dodge high in the air": lambda: Wavedash(dodge_below=200.0)},
    "mechanics/carry": {"driving off under the ball": lambda: SpeedFlip(flip=False)},
    "mechanics/flick": {"carrying on": Carry},
    "mechanics/speed-flip": {
        "a diagonal flip left to turn": lambda: SpeedFlip(cancel=False),
        "a flip straight ahead, cancelled": lambda: SpeedFlip(degrees=0.0)},
    "mechanics/kickoff": {
        "driving": lambda: SpeedFlip(flip=False),
        "a front flip": lambda: SpeedFlip(degrees=0.0, cancel=False),
        "a diagonal flip left to turn": lambda: SpeedFlip(cancel=False)},
}
SCENARIOS = [(pack.name, scenario)
             for pack in map(load_pack, sorted(BUILT_IN_FOLDER.glob("*.toml")))
             for scenario in pack.scenarios if scenario.time_limit is not None]


@pytest.mark.parametrize("pack, scenario", SCENARIOS,
                         ids=[f"{pack}/{scenario.name}" for pack, scenario in SCENARIOS])
def test_a_scenario_is_passed_by_the_scripted_pilot_and_failed_by_doing_nothing(pack, scenario):
    pilot = PILOTS.get(f"{pack}/{scenario.name}", Pilot)()
    flown = fly(attempt_simulation(scenario, start="now"), pilot).scenario
    assert flown.outcome == "passed", (flown.reason, flown.seconds, flown.gates_passed)
    idle = attempt_simulation(scenario, start="now")
    while not idle.has_ended:
        idle.step({PLAYER: NO_CONTROLS})
    assert idle.snapshot().scenario.outcome == "failed"


PLAIN = [(name, way) for name, ways in PLAIN_WAYS.items() for way in ways]


@pytest.mark.parametrize("name, way", PLAIN, ids=[f"{name}: {way}" for name, way in PLAIN])
def test_a_mechanics_scenario_is_not_passed_the_plain_way(name, way):
    scenario = next(scenario for pack, scenario in SCENARIOS if f"{pack}/{scenario.name}" == name)
    flown = fly(attempt_simulation(scenario, start="now"), PLAIN_WAYS[name][way]()).scenario
    assert flown.outcome == "failed", (flown.reason, flown.seconds)


def test_the_mechanics_pack_teaches_in_the_order_of_the_ranks():
    pack = load_pack(BUILT_IN_FOLDER / "mechanics.toml")
    assert [scenario.name for scenario in pack.scenarios] == [
        "power-shot", "wall-touch", "half-flip", "fast-aerial", "wavedash", "carry", "catch",
        "flick", "speed-flip", "kickoff"]


def test_a_scenario_without_a_time_limit_or_a_goal_never_ends():
    scenario, = load_pack(BUILT_IN_FOLDER / "free-play.toml").scenarios
    simulation = attempt_simulation(scenario, start="now")
    snapshot = fly(simulation, Pilot(), steps=1200)
    assert not simulation.has_ended and snapshot.scenario.outcome is None
    assert snapshot.scenario.ticks == 2400 and snapshot.scenario.ticks_left is None
