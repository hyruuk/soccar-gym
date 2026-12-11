"""The packs that come with soccar-gym: each scenario can be passed, and not by doing nothing."""

import pytest
from scripted import Pilot, fly

from soccar_gym.controls import NO_CONTROLS
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.files import BUILT_IN_FOLDER, load_pack

#: How the scripted pilot goes at a scenario, where it is not straight at its target.
PILOTS = {
    "basics/open-goal": dict(aim="shot"), "basics/rolling-ball": dict(aim="shot"),
    "basics/double-jump": dict(jumps=2), "basics/aerial-shot": dict(aim="shot"),
    "basics/save": dict(aim="block"),
}
SCENARIOS = [(pack.name, scenario)
             for pack in map(load_pack, sorted(BUILT_IN_FOLDER.glob("*.toml")))
             for scenario in pack.scenarios if scenario.time_limit is not None]


@pytest.mark.parametrize("pack, scenario", SCENARIOS,
                         ids=[f"{pack}/{scenario.name}" for pack, scenario in SCENARIOS])
def test_a_scenario_is_passed_by_the_scripted_pilot_and_failed_by_doing_nothing(pack, scenario):
    pilot = Pilot(**PILOTS.get(f"{pack}/{scenario.name}", {}))
    flown = fly(attempt_simulation(scenario, start="now"), pilot).scenario
    assert flown.outcome == "passed", (flown.reason, flown.seconds, flown.gates_passed)
    idle = attempt_simulation(scenario, start="now")
    while not idle.has_ended:
        idle.step({PLAYER: NO_CONTROLS})
    assert idle.snapshot().scenario.outcome == "failed"


def test_a_scenario_without_a_time_limit_or_a_goal_never_ends():
    scenario, = load_pack(BUILT_IN_FOLDER / "free-play.toml").scenarios
    simulation = attempt_simulation(scenario, start="now")
    snapshot = fly(simulation, Pilot(), steps=1200)
    assert not simulation.has_ended and snapshot.scenario.outcome is None
    assert snapshot.scenario.ticks == 2400 and snapshot.scenario.ticks_left is None
