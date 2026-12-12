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
from soccar_gym.hud import scenario_hud_for
from soccar_gym.scenarios import PLAYER, BallStart, CarStart, Gate, Scenario
from soccar_gym.scenarios.model import Chain, chain_of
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


def aerial_shot(**changes):
    """A ball hanging in the air: to be scored off a touch in the air, and no other way."""
    return open_goal(**{**dict(name="aerial-shot", ball=BallStart((0.0, 3000.0, 600.0)),
                               passes=("aerial_touch then goal",), fails=("goal",)), **changes})


def ticked(rules, *marks):
    """Tick ``rules`` once with ``marks``; the attempt's outcome and reason after it."""
    rules.tick(ScenarioEvents(marks=frozenset(marks)))
    return rules.outcome, rules.reason


def test_a_chain_holds_when_its_marks_come_in_their_order():
    assert chain_of("goal") == ("goal",)
    assert chain_of("  aerial_touch  then   goal ") == ("aerial_touch", "goal")
    chain = Chain("carry then flick then goal")
    told = [chain.take(marks) for marks in (
        {"goal"}, {"flick", "touch"}, {"carry"}, {"touch"}, set(), {"flick", "touch"}, set(),
        {"goal"}, {"goal"})]
    # Neither the goal nor the flick counts before the carry; the ball riding on the roof
    # touches the car and breaks nothing; and a chain that held starts over.
    assert told == [False] * 7 + [True, False]


def test_another_touch_of_the_ball_takes_a_chain_back_to_its_start():
    chain = Chain("aerial_touch then goal")
    assert not chain.take({"touch", "aerial_touch"})
    assert not chain.take({"touch", "aerial_touch"})            # again in the air: still on
    assert not chain.take({"ball_landed"}) and chain.reached == 1
    assert not chain.take({"touch"}) and chain.reached == 0     # a tap on the floor
    assert not chain.take({"goal"})
    assert not chain.take({"touch", "aerial_touch", "fast_aerial"})
    assert chain.take({"goal"})


def test_a_scenario_names_marks_and_chains_of_marks_and_nothing_else():
    scenario = aerial_shot(passes=("fast_aerial   then goal", "save"))
    assert scenario.passes == ("fast_aerial then goal", "save")
    for passes in (("aerial_touch then",), ("then goal",), ("aerial_touch goal",),
                   ("magic then goal",), ("aerial_touch and goal",), (3,)):
        with pytest.raises(ValueError, match="are not marks, .* nor marks joined by 'then'"):
            aerial_shot(passes=passes)
    with pytest.raises(ValueError, match="both pass and fail"):
        aerial_shot(fails=("aerial_touch then goal",))
    with pytest.raises(ValueError, match="counts on the ball and has none"):
        aerial_shot(ball=None, fails=(), after_time="fail")
    with pytest.raises(ValueError, match="counts on gates and has none"):
        aerial_shot(passes=("gates then goal",))


def test_a_goal_off_a_touch_in_the_air_passes_and_a_goal_scored_another_way_fails():
    rules = ScenarioRules(aerial_shot(), start="now")
    assert ticked(rules, "touch", "aerial_touch") == (None, "")
    assert ticked(rules, "ball_landed") == (None, "")
    assert ticked(rules, "goal") == ("passed", "aerial_touch then goal")
    assert rules.tick_marks == {"goal"}                 # the marks stay the marks
    rules = ScenarioRules(aerial_shot(), start="now")
    ticked(rules, "touch", "aerial_touch")
    ticked(rules, "touch")                              # then pushed in along the floor
    assert ticked(rules, "goal") == ("failed", "goal")
    rules = ScenarioRules(aerial_shot(), start="now")
    assert ticked(rules, "goal") == ("failed", "goal")


def test_the_display_says_how_a_chain_ended_an_attempt():
    def caption(*ticks):
        rules = ScenarioRules(aerial_shot(), start="now")
        for marks in ticks:
            rules.tick(ScenarioEvents(marks=frozenset(marks)))
        return scenario_hud_for(rules.status(), rules.state(), 100.0).caption

    assert caption({"touch", "aerial_touch"}, {"goal"}) \
        == "Touched the ball in the air, then goal  0.02 s"
    assert caption({"goal"}) == "Goal, but not as asked"
    # A fail that no pass asks for another way is said as it is.
    rules = ScenarioRules(open_goal(passes=("goal",), fails=("ball_landed",)), start="now")
    rules.tick(ScenarioEvents(marks=frozenset({"ball_landed"})))
    assert scenario_hud_for(rules.status(), rules.state(), 100.0).caption == "The ball landed"


def test_a_real_aerial_touch_then_goal_passes_in_the_simulation():
    from soccar_gym.scenarios.demos import AerialShot, DriveAtBall
    scenario = aerial_shot(ball=BallStart((0.0, 3400.0, 600.0)), time_limit=6.0,
                           cars={PLAYER: CarStart((0.0, 1200.0, 17.0), yaw=FACING_ORANGE)},
                           after_time="until_ball_lands")
    for driver, outcome in ((AerialShot(max_flight=1.5), ("passed", "aerial_touch then goal")),
                            (DriveAtBall(), ("failed", "time"))):
        simulation = attempt_simulation(scenario, start="now")
        while not simulation.has_ended:
            simulation.step({PLAYER: driver.controls(simulation.snapshot())})
        status = simulation.snapshot().scenario
        assert (status.outcome, status.reason) == outcome
