"""An attempt at a scenario in the simulation: its start, its rules, and that it replays."""

import hashlib
import math
import os
import subprocess
import sys
import textwrap

import pytest

from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.match import TICKS_PER_SECOND, Car, Phase, Team
from soccar_gym.scenarios import PLAYER, BallStart, CarStart, Gate, Scenario
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.rules import ScenarioRules
from soccar_gym.scenarios.watch import ScenarioEvents, crosses

ORANGE1 = Car(Team.ORANGE, 1)
FACING_ORANGE = math.pi / 2
FULL_SPEED = Controls(throttle=1.0, boost=True)


def open_goal(**changes):
    """The ball at rest before orange's open goal, the player's car behind it."""
    values = dict(name="open-goal", ball=BallStart((0.0, 4000.0, 93.15)),
                  cars={PLAYER: CarStart((0.0, 2500.0, 17.0), yaw=FACING_ORANGE)},
                  passes=("goal",), time_limit=8.0)
    return Scenario(**{**values, **changes})


def play(simulation, controls, steps=2000):
    for _ in range(steps):
        if simulation.has_ended:
            break
        simulation.step({PLAYER: controls})
    return simulation.snapshot()


def test_driving_the_ball_into_the_goal_passes_the_attempt():
    snapshot = play(attempt_simulation(open_goal(), start="now"), FULL_SPEED)
    assert snapshot.match.phase is Phase.ENDED
    assert (snapshot.scenario.outcome, snapshot.scenario.reason) == ("passed", "goal")
    assert snapshot.match.score[Team.BLUE] == 1
    assert 0 < snapshot.scenario.seconds < 8


def test_doing_nothing_fails_the_attempt_when_its_time_is_up():
    simulation = attempt_simulation(open_goal(), start="now")
    snapshot = play(simulation, NO_CONTROLS)
    assert (snapshot.scenario.outcome, snapshot.scenario.reason) == ("failed", "time")
    assert snapshot.scenario.ticks == 8 * TICKS_PER_SECOND
    assert snapshot.scenario.ticks_left == 0
    with pytest.raises(ValueError, match="ended"):
        simulation.step({PLAYER: NO_CONTROLS})


def test_a_car_the_scenario_leaves_out_stays_out_of_play():
    simulation = attempt_simulation(open_goal(), start="now")
    for _ in range(40):
        simulation.step({PLAYER: FULL_SPEED})
        car = simulation.snapshot().car(ORANGE1)
        assert car.is_demolished and not car.was_demolished and car.controls == NO_CONTROLS


def test_an_attempt_waits_for_the_players_first_input():
    simulation = attempt_simulation(open_goal(), start="input")
    for _ in range(60):
        simulation.step({PLAYER: NO_CONTROLS})
    waiting = simulation.snapshot()
    assert waiting.scenario.waiting and waiting.match.phase is Phase.COUNTDOWN
    assert waiting.scenario.ticks == 0 and waiting.scenario.ticks_left == 8 * TICKS_PER_SECOND
    assert tuple(waiting.car(PLAYER).position) == (0.0, 2500.0, 17.0)
    simulation.step({PLAYER: Controls(throttle=1.0)})
    simulation.step({PLAYER: NO_CONTROLS})
    live = simulation.snapshot()
    assert not live.scenario.waiting and live.match.phase is Phase.PLAY
    assert live.scenario.ticks == 3


def test_an_attempt_can_start_after_a_countdown():
    simulation = attempt_simulation(open_goal(), start="countdown", countdown_ticks=60)
    for _ in range(29):
        simulation.step({PLAYER: FULL_SPEED})
    assert simulation.snapshot().scenario.waiting
    simulation.step({PLAYER: FULL_SPEED})
    assert not simulation.snapshot().scenario.waiting
    assert simulation.snapshot().scenario.ticks == 0


def test_the_way_an_attempt_starts_is_one_of_three():
    with pytest.raises(ValueError, match="attempt start"):
        ScenarioRules(open_goal(), "whenever")


def test_a_goal_conceded_fails_an_attempt_that_says_so():
    shot = open_goal(name="save", ball=BallStart((0.0, -3000.0, 93.15), (0.0, -2000.0, 0.0)),
                     cars={PLAYER: CarStart((2000.0, 0.0, 17.0))}, passes=("touch",),
                     fails=("conceded",))
    snapshot = play(attempt_simulation(shot, start="now"), NO_CONTROLS)
    assert (snapshot.scenario.outcome, snapshot.scenario.reason) == ("failed", "conceded")
    assert snapshot.match.score[Team.ORANGE] == 1


def test_until_the_ball_lands_an_attempt_plays_on_past_its_time():
    lob = open_goal(name="lob", ball=BallStart((0.0, 0.0, 500.0), (0.0, 0.0, 1500.0)),
                    time_limit=1.0, after_time="until_ball_lands")
    snapshot = play(attempt_simulation(lob, start="now"), NO_CONTROLS)
    assert snapshot.scenario.ticks > 3 * TICKS_PER_SECOND
    assert (snapshot.scenario.outcome, snapshot.scenario.reason) == ("failed", "time")
    strict = open_goal(name="lob", ball=lob.ball, time_limit=1.0)
    snapshot = play(attempt_simulation(strict, start="now"), NO_CONTROLS)
    assert (snapshot.scenario.reason, snapshot.scenario.ticks) == ("time", TICKS_PER_SECOND)


def test_gates_are_passed_in_their_order():
    gates = (Gate((0.0, 3000.0, 17.0), 200.0), Gate((0.0, 3600.0, 17.0), 200.0))
    course = open_goal(name="course", ball=None, gates=gates, passes=("gates",))
    simulation = attempt_simulation(course, start="now")
    seen = []
    while not simulation.has_ended:
        simulation.step({PLAYER: FULL_SPEED})
        seen += simulation.snapshot().scenario.events
    assert seen == ["gate:1", "gate:2", "gates"]
    status = simulation.snapshot().scenario
    assert (status.outcome, status.reason, status.gates_passed) == ("passed", "gates", 2)
    assert status.next_gate is None


def test_a_gate_counts_only_a_path_through_its_disc():
    gate = Gate((0.0, 0.0, 500.0), 200.0)
    assert crosses(gate, (50.0, -10.0, 450.0), (50.0, 10.0, 450.0))
    assert crosses(gate, (50.0, 10.0, 450.0), (50.0, -10.0, 450.0))
    assert not crosses(gate, (300.0, -10.0, 500.0), (300.0, 10.0, 500.0))
    assert not crosses(gate, (0.0, -30.0, 500.0), (0.0, -10.0, 500.0))
    one_way = Gate((0.0, 0.0, 500.0), 200.0, one_way=True)
    assert crosses(one_way, (0.0, -10.0, 500.0), (0.0, 10.0, 500.0))
    assert not crosses(one_way, (0.0, 10.0, 500.0), (0.0, -10.0, 500.0))
    half_a_tick = 2300.0 / TICKS_PER_SECOND / 2
    assert crosses(gate, (0.0, -half_a_tick, 500.0), (0.0, half_a_tick, 500.0))


def test_the_rules_read_marks_and_nothing_else():
    rules = ScenarioRules(open_goal(passes=("aerial_touch",), fails=("ball_landed",)), "now")
    rules.tick(ScenarioEvents(marks=frozenset({"touch"})))
    assert rules.phase is Phase.PLAY
    rules.tick(ScenarioEvents(marks=frozenset({"aerial_touch", "ball_landed"})))
    assert (rules.outcome, rules.reason) == ("passed", "aerial_touch")


def test_a_scenario_refuses_what_does_not_make_one():
    with pytest.raises(ValueError, match="name"):
        open_goal(name="Open Goal")
    with pytest.raises(ValueError, match="not marks"):
        open_goal(passes=("score",))
    with pytest.raises(ValueError, match="blue1"):
        open_goal(cars={ORANGE1: CarStart((0.0, 0.0, 17.0))})
    with pytest.raises(ValueError, match="has none"):
        open_goal(passes=("gates",))
    with pytest.raises(ValueError, match="something has to pass"):
        open_goal(passes=())
    with pytest.raises(ValueError, match="no \\['blue2'\\]"):
        attempt_simulation(open_goal(cars={PLAYER: CarStart((0.0, 0.0, 17.0)),
                                           Car(Team.BLUE, 2): CarStart((500.0, 0.0, 17.0))}))


_REPLAY = """
    import hashlib, math
    import numpy as np
    from soccar_gym.controls import Controls
    from soccar_gym.scenarios import PLAYER, BallStart, CarStart, Scenario
    from soccar_gym.scenarios.attempt import attempt_simulation
    from soccar_gym.simulation import load_homemade_arena
    load_homemade_arena()
    scenario = Scenario("bounce", ball=BallStart((300.0, 1500.0, 600.0), (-200.0, -300.0, 400.0)),
                        cars={PLAYER: CarStart((0.0, 0.0, 17.0), yaw=math.pi / 2)},
                        passes=("goal",), time_limit=10.0)
    simulation = attempt_simulation(scenario, start="now")
    controls, digest = np.random.default_rng(4), hashlib.sha256()
    while not simulation.has_ended:
        throttle, steer, pitch = controls.uniform(-1, 1, 3)
        jump, boost = controls.integers(2, size=2)
        simulation.step({PLAYER: Controls(throttle=throttle, steer=steer, pitch=pitch,
                                          jump=bool(jump), boost=bool(boost))})
        snapshot = simulation.snapshot()
        for values in (snapshot.ball.position, snapshot.ball.velocity,
                       snapshot.car(PLAYER).position, snapshot.car(PLAYER).velocity):
            digest.update(values.tobytes())
    print(digest.hexdigest(), snapshot.scenario.ticks)
"""


def test_an_attempt_replays_from_its_controls_in_another_process():
    def run(hash_seed):
        result = subprocess.run([sys.executable, "-c", textwrap.dedent(_REPLAY)], check=True,
                                capture_output=True, text=True,
                                env={**os.environ, "PYTHONHASHSEED": hash_seed})
        return result.stdout
    first, second = run("1"), run("2")
    assert first == second
    assert len(first.split()[0]) == len(hashlib.sha256().hexdigest())
