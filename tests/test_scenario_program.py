"""Programs and runs: the order of a pack's scenarios, and what follows each attempt."""

import json

import numpy as np
import pytest

from soccar_gym.controls import BUTTON_COUNT, Button
from soccar_gym.env import SoccarEnv
from soccar_gym.scenarios.files import find
from soccar_gym.scenarios.program import Program, Run

PACK, _ = find("basics")
NAMES = [scenario.name for scenario in PACK.scenarios]


def names(run, outcomes):
    """The scenarios ``run`` plays when its attempts end as ``outcomes`` say, in turn."""
    played = []
    for outcome in outcomes:
        if run.finished:
            break
        played.append(NAMES[run.current])
        run.record(outcome, 1.0)
    return played


def test_a_run_goes_through_the_pack_once_and_a_fail_plays_the_same_again():
    run = Run(Program(), PACK)
    assert names(run, ["passed", "failed", "failed", "passed", "passed"]) == [
        "open-goal", "rolling-ball", "rolling-ball", "rolling-ball", "slalom"]
    assert not run.finished and NAMES[run.current] == "jump"
    assert names(run, ["passed"] * 20) == NAMES[3:]
    assert run.finished and run.current is None
    with pytest.raises(ValueError, match="finished"):
        run.record("passed")


def test_a_run_plays_the_scenarios_it_names_in_their_order():
    run = Run(Program(scenarios=("save", 0, "jump")), PACK)
    assert names(run, ["passed"] * 5) == ["save", "open-goal", "jump"]
    with pytest.raises(ValueError, match="has no scenario 'shave'"):
        Run(Program(scenarios=("shave",)), PACK)


def test_a_scenario_is_left_after_its_passes_or_its_attempts():
    run = Run(Program(scenarios=("jump", "save"), passes=2, attempts=4), PACK)
    assert names(run, ["passed", "failed", "passed", "failed", "failed", "failed", "failed"]) == [
        "jump", "jump", "jump", "save", "save", "save", "save"]
    assert run.finished


def test_on_fail_next_gives_each_scenario_one_attempt():
    run = Run(Program(scenarios=("jump", "save", "slalom"), on_fail="next"), PACK)
    assert names(run, ["failed", "passed", "failed"]) == ["jump", "save", "slalom"]
    assert run.finished


def test_rounds_repeat_the_scenarios_and_none_never_ends():
    run = Run(Program(scenarios=("jump", "save"), rounds=2), PACK)
    assert names(run, ["passed"] * 9) == ["jump", "save", "jump", "save"]
    endless = Run(Program(scenarios=("jump", "save"), rounds=None), PACK)
    assert names(endless, ["passed"] * 7) == ["jump", "save"] * 3 + ["jump"]
    assert not endless.finished and endless.round == 3


def test_shuffled_each_round_has_its_own_order_that_the_seed_fixes():
    def rounds(seed):
        run = Run(Program(rounds=3, shuffle=True, seed=seed), PACK)
        played = names(run, ["passed"] * 30)
        return [played[start:start + 10] for start in (0, 10, 20)]
    first = rounds(5)
    assert all(sorted(order) == sorted(NAMES) for order in first)
    assert first[0] != first[1] and first[0] != NAMES
    assert rounds(5) == first and rounds(6) != first


def test_stepping_leaves_a_scenario_for_the_next_or_the_one_before():
    run = Run(Program(passes=3), PACK)
    run.record("passed")
    run.step(1)
    assert (NAMES[run.current], run.passes, run.attempts) == ("rolling-ball", 0, 0)
    run.step(-1)
    run.step(-1)
    assert NAMES[run.current] == "open-goal"
    run.step(len(NAMES))
    assert run.finished


def test_each_attempt_has_its_own_seed_and_is_kept_with_its_outcome():
    run = Run(Program(scenarios=("jump",), passes=2, seed=40), PACK)
    assert run.seed == 40
    run.record("failed", 6.0, "time")
    assert run.seed == 41
    run.record("passed", 2.5, "gates")
    run.record("passed", 1.5, "gates")
    assert [(attempt.outcome, attempt.seed, attempt.reason) for attempt in run.results] == [
        ("failed", 40, "time"), ("passed", 41, "gates"), ("passed", 42, "gates")]
    assert run.summary() == {"jump": {"attempts": 3, "passes": 2, "best_seconds": 1.5}}


def test_a_run_goes_on_from_its_state_in_another_run():
    program = Program(passes=2, attempts=3, rounds=2, shuffle=True, seed=9)
    run = Run(program, PACK)
    names(run, ["passed", "failed", "passed", "failed", "failed"])
    again = Run.resume(json.loads(json.dumps(run.state())), PACK)
    assert again.program == program and again.results == run.results
    assert (again.round, again.position, again.passes, again.attempts) == (
        run.round, run.position, run.passes, run.attempts)
    outcomes = ["failed", "passed", "passed"] * 20
    assert names(again, outcomes) == names(run, outcomes)


def test_a_state_of_another_pack_or_of_no_run_is_refused():
    state = Run(Program(), PACK).state()
    with pytest.raises(ValueError, match="not of 'free-play' as it is now"):
        Run.resume(state, find("free-play")[0])
    with pytest.raises(ValueError, match="not the state of a run"):
        Run.resume({**state, "position": -1}, PACK)
    with pytest.raises(ValueError, match="not the state of a run"):
        Run.resume({"pack": "basics"}, PACK)
    with pytest.raises(ValueError, match="not the state of a run: position 99"):
        Run.resume({**state, "position": 99}, PACK)


@pytest.mark.parametrize("rules, problem", [
    (dict(passes=0), "passes 0"), (dict(attempts=0), "attempts 0"), (dict(rounds=0), "rounds 0"),
    (dict(on_fail="stop"), "on_fail 'stop'"), (dict(seed=-1), "seed -1"),
    (dict(passes=3, attempts=2), "fewer than its passes"), (dict(passes=None), "passes None"),
])
def test_rules_out_of_range_are_refused(rules, problem):
    with pytest.raises(ValueError, match=problem):
        Program(**rules)


def test_a_run_plays_through_an_env_by_its_resets_options():
    env = SoccarEnv(scenario="basics", attempt_start="now")
    full_speed = np.zeros(BUTTON_COUNT, np.int8)
    full_speed[[Button.THROTTLE, Button.BOOST]] = 1
    run = Run(Program(scenarios=("open-goal", "jump"), attempts=2), env.pack)
    played = []
    while not run.finished:
        _, info = env.reset(seed=run.seed, options={"scenario": run.current})
        played.append(info["scenario"])
        terminated = False
        while not terminated:
            *_, terminated, _, info = env.step(full_speed)
        run.record(info["scenario_outcome"], info["scenario_seconds"], info["scenario_reason"])
    assert played == ["basics/open-goal", "basics/jump", "basics/jump"]
    assert [attempt.outcome for attempt in run.results] == ["passed", "failed", "failed"]
    assert run.summary()["open-goal"]["best_seconds"] == run.results[0].seconds > 0
