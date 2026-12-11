"""The packs that come with soccar-gym: each scenario has a demonstration, which passes it;
doing nothing does not, nor does the plain way round the mechanic it is there to teach."""

import dataclasses

import pytest
from scripted import Aerial, Carry, DriveAtBall, HalfFlip, Pilot, SpeedFlip, Wavedash, fly

from soccar_gym.env import SoccarEnv
from soccar_gym.scenarios.demos import (BotAtTheWheel, Demonstration, analog_action, driver_for,
                                        make_driver)

from soccar_gym.controls import NO_CONTROLS
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.files import BUILT_IN_FOLDER, load_pack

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
def test_a_scenario_is_passed_by_its_demonstration_and_failed_by_doing_nothing(pack, scenario):
    flown = fly(attempt_simulation(scenario, start="now"), driver_for(scenario)).scenario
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


@pytest.mark.parametrize("pack", ["basics", "mechanics"])
def test_the_demonstrations_pass_through_the_envs_analog_actions_too(pack):
    env = SoccarEnv(scenario=pack, input_mode="analog", attempt_start="now")
    for place, scenario in enumerate(env.pack.scenarios):
        env.reset(seed=place)
        driver, terminated = driver_for(scenario), False
        while not terminated:
            _, reward, terminated, _, info = env.step(analog_action(driver.controls(env.snapshot)))
        assert (info["scenario"], reward) == (f"{pack}/{scenario.name}", 1.0), \
            info["scenario_reason"]
    assert env.action_space.contains(analog_action(driver.controls(env.snapshot)))


def test_an_env_steps_with_a_demonstrations_controls_whatever_its_input_mode():
    env = SoccarEnv(scenario="mechanics/carry")                  # digital: twelve buttons
    env.reset(seed=0, options={"attempt_start": "now"})
    assert env.snapshot.scenario.waiting is False               # the option started it
    driver, terminated = driver_for(env.pack.scenarios[env.pack.index("carry")]), False
    throttles = set()
    while not terminated:
        _, reward, terminated, _, info = env.step_with(driver.controls(env.snapshot))
        throttles.add(env.sample()["blue1_returned_throttle"])
    assert reward == 1.0 and info["scenario_outcome"] == "passed"
    assert throttles - {0.0, 1.0, -1.0}                         # values no button holds
    with pytest.raises(ValueError, match="the match has ended"):
        env.step_with(driver.controls(env.snapshot))
    with pytest.raises(ValueError, match="attempt_start 'soon'"):
        env.reset(options={"attempt_start": "soon"})


def test_the_env_plays_a_scenarios_example_itself_whatever_the_actions():
    env = SoccarEnv(scenario="mechanics/speed-flip")            # digital, starts on an input
    env.reset(seed=0, options={"demonstrate": True})
    assert env.snapshot.scenario.waiting is False
    nothing, terminated = env.action_space.sample() * 0, False
    while not terminated:
        _, reward, terminated, _, info = env.step(nothing)
    assert (reward, info["scenario_reason"]) == (1.0, "speed_flip")
    env.reset(seed=0)                                           # the next attempt is the player's
    assert env.snapshot.scenario.waiting and env.step(nothing)[2] is False
    free = SoccarEnv(scenario="free-play")
    with pytest.raises(ValueError, match="demonstrate: scenario free-play has no example"):
        free.reset(options={"demonstrate": True})


def test_a_built_in_bot_can_be_a_scenarios_example_and_then_drives_the_players_car():
    scenario = dataclasses.replace(load_pack(BUILT_IN_FOLDER / "basics.toml").scenarios[0],
                                   demo={"driver": "beast"})
    assert isinstance(driver_for(scenario), BotAtTheWheel)
    with pytest.raises(ValueError, match="reads the match as bots do"):
        driver_for(scenario).controls(None)
    with pytest.raises(ValueError, match="driver 'beast' takes no"):
        make_driver({"driver": "beast", "aim": "shot"})
    shown = Demonstration(scenario)
    status = shown.play()
    assert shown.simulation.bots[PLAYER] == "beast" and status.outcome in ("passed", "failed")
    assert shown.simulation.returned_controls[PLAYER] is not None
    with pytest.raises(ValueError, match="has no example"):
        Demonstration(dataclasses.replace(scenario, demo=None))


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
