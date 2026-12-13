"""The marks of the mechanics, each for the mechanic done by rote in the simulator and not for
what looks like it. A scenario of the pack shows the mark in play
(``test_scenario_packs.py``); these are the cases the pack does not have."""

import math

import pytest
from scripted import (Carry, DriftTurn, DriveAtBall, FrontFlip, Idle, Pilot, Script, SpeedFlip,
                      Straight)

from soccar_gym.controls import Controls
from soccar_gym.match import Car, Team
from soccar_gym.scenarios import MARKS, PLAYER, BallStart, CarStart, Gate, Scenario
from soccar_gym.scenarios.attempt import attempt_simulation

FACING_ORANGE = math.pi / 2


def marks_of(scenario, driver, steps=420):
    """Every mark of an attempt at ``scenario`` driven by ``driver``, with the step it first
    came on."""
    simulation = attempt_simulation(scenario, start="now")
    seen = {}
    for step in range(steps):
        if simulation.has_ended:
            break
        simulation.step({PLAYER: driver.controls(simulation.snapshot())})
        for mark in simulation.snapshot().scenario.events:
            seen.setdefault(mark, step)
    return seen


def on_the_roof(speed=600.0, **more):
    """The ball on the roof of a car that rolls toward orange's goal."""
    return Scenario("roof", {PLAYER: CarStart((0, -3000, 17), FACING_ORANGE,
                                              velocity=(0, speed, 0))},
                    BallStart((0, -2985, 150), (0, speed, 0)), passes=("goal",),
                    time_limit=7.0, **more)


def test_a_ball_kept_on_the_roof_for_a_second_is_a_carry_and_one_that_rolls_off_is_not():
    assert marks_of(on_the_roof(), Carry())["carry"] == 59         # a second, at 60 steps each
    assert "carry" not in marks_of(on_the_roof(), Idle())          # it rolls off in less


def test_a_ball_that_drops_onto_a_still_car_and_bounces_off_is_not_carried():
    # Onto the nose of the car, from high up: it bounces away.
    scenario = Scenario("bounce", {PLAYER: CarStart((0, 0, 17), FACING_ORANGE)},
                        BallStart((0, 110, 1500), (0, 0, -1)), passes=("goal",), time_limit=6.0)
    marks = marks_of(scenario, Idle())
    assert "touch" in marks and "ball_landed" in marks and "carry" not in marks


def test_a_flick_takes_a_carry_first_and_a_dodge():
    assert "flick" in marks_of(on_the_roof(), Carry(flick_at=90))
    # Before the ball has ridden for a second, the same flip is no flick.
    assert "flick" not in marks_of(on_the_roof(), Carry(flick_at=30))

    class Hop(Script):
        def at(self, step, snapshot):
            return Carry().at(step, snapshot) if step < 90 \
                else Controls(throttle=1.0, jump=step < 102)

    hopped = marks_of(on_the_roof(), Hop())
    assert "carry" in hopped and "flick" not in hopped


def test_a_touch_from_the_floor_is_no_wall_touch():
    scenario = Scenario("floor", {PLAYER: CarStart((0, 0, 17), FACING_ORANGE)},
                        BallStart((0, 1500, 93.15)), passes=("goal",), time_limit=4.0)
    marks = marks_of(scenario, DriveAtBall())
    assert "touch" in marks and "wall_touch" not in marks


@pytest.mark.parametrize("degrees, counts", [(0.0, False), (10.0, False), (20.0, True),
                                             (31.0, True), (45.0, True), (60.0, False)])
def test_a_speed_flips_dodge_is_diagonal(degrees, counts):
    scenario = Scenario("flip", {PLAYER: CarStart((0, -4000, 17), FACING_ORANGE)}, None,
                        passes=("speed_flip",), time_limit=3.0)
    assert ("speed_flip" in marks_of(scenario, SpeedFlip(degrees=degrees))) is counts


def at_blues_goal(car, yaw, launch=(0.0, -800.0, 0.0)):
    """A ball before blue's goal, rolling at it unless ``launch`` says otherwise."""
    return Scenario("save", {PLAYER: CarStart(car, yaw)},
                    BallStart((0, -2000, 93.15), launch), passes=("save",),
                    fails=("conceded",), time_limit=8.0, after_time="pass")


def test_a_ball_sent_back_from_the_goal_is_saved_a_second_after_the_touch():
    marks = marks_of(at_blues_goal((0, -4500, 17), FACING_ORANGE), DriveAtBall())
    assert marks["save"] >= marks["touch"] + 59 and "conceded" not in marks


def test_a_ball_let_in_or_driven_into_the_own_goal_is_not_saved():
    assert set(marks_of(at_blues_goal((3000, 0, 17), FACING_ORANGE), Idle())) == {"conceded"}
    own_goal = marks_of(at_blues_goal((0, -500, 17), -FACING_ORANGE, launch=(0.0, 0.0, 0.0)),
                        DriveAtBall())
    assert "touch" in own_goal and "conceded" in own_goal and "save" not in own_goal


def test_marks_that_take_a_ball_are_refused_without_one():
    for mark in ("wall_touch", "fast_aerial", "carry", "flick"):
        assert mark in MARKS
        with pytest.raises(ValueError, match="counts on the ball and has none"):
            Scenario("none", {PLAYER: CarStart((0, 0, 17))}, None, passes=(mark,))
    for mark in ("wavedash", "half_flip", "speed_flip"):
        Scenario("none", {PLAYER: CarStart((0, 0, 17))}, None, passes=(mark,))


def on_the_floor(**more):
    """A car alone on the floor, facing orange's goal, for ``more``."""
    car = more.pop("car", {})
    return Scenario("floor", {PLAYER: CarStart((0, -3000, 17), FACING_ORANGE, **car), **more.pop(
        "others", {})}, None, time_limit=None, **more)


def test_driving_backward_is_marked_once_it_is_fast_enough_and_driving_forward_never():
    backward = marks_of(on_the_floor(), Straight(throttle=-1.0), steps=90)
    assert 10 <= backward["reverse"] <= 20                      # 300 uu/s, soon after it set off
    assert "reverse" not in marks_of(on_the_floor(), Straight(), steps=90)
    # A car that flies backward does not drive backward.
    thrown = Scenario("thrown", {PLAYER: CarStart((0, -3000, 400), FACING_ORANGE,
                                                  velocity=(0, -900, 0))}, None, time_limit=None)
    assert "reverse" not in marks_of(thrown, Idle(), steps=20)


def test_supersonic_takes_the_boost():
    assert marks_of(on_the_floor(), Straight(boost=True), steps=200)["supersonic"] == 95
    assert "supersonic" not in marks_of(on_the_floor(), Straight(), steps=300)
    # A front flip adds its burst to the engine's top speed, and still falls short.
    assert "supersonic" not in marks_of(on_the_floor(car={"velocity": (0, 1400, 0)}),
                                        FrontFlip(), steps=200)


def test_a_drift_is_a_slide_with_the_powerslide_held():
    behind = (Gate((700, -4700, 150), 350.0),)
    rolling = on_the_floor(car={"velocity": (0, 1200, 0)}, gates=behind)
    assert "drift" in marks_of(rolling, DriftTurn(), steps=120)
    assert "drift" not in marks_of(rolling, DriftTurn(slide=False), steps=240)

    class HeldStraight(Script):                                 # the button alone: no slide
        def at(self, step, snapshot):
            return Controls(throttle=1.0, handbrake=True)

    assert "drift" not in marks_of(rolling, HeldStraight(), steps=120)


def test_a_second_jump_is_a_double_jump_or_a_dodge_by_the_stick():
    flipped = marks_of(on_the_floor(), FrontFlip(), steps=120)
    assert "dodge" in flipped and "double_jump" not in flipped
    assert flipped["landed"] > flipped["dodge"]
    jumped = marks_of(on_the_floor(), FrontFlip(stick=False), steps=160)
    assert "double_jump" in jumped and "dodge" not in jumped

    class OneJump(Script):
        def at(self, step, snapshot):
            return Controls(jump=step < 12)

    once = marks_of(on_the_floor(), OneJump(), steps=160)
    assert "landed" in once and not {"dodge", "double_jump"} & set(once)


def test_a_boost_is_full_once_it_comes_to_100_from_less():
    # Over the big pad on the halfway line, from an empty tank.
    to_the_pad = on_the_floor(boost=0.0, unlimited_boost=False, pads=True,
                              car={}, gates=(Gate((3584, 0, 110), 260.0),))
    assert "full_boost" in marks_of(to_the_pad, Pilot(boost=False), steps=600)
    # A tank that starts full never comes to full; nor does one that no pad fills.
    assert "full_boost" not in marks_of(on_the_floor(boost=100.0, pads=True), Straight(),
                                        steps=120)
    assert "full_boost" not in marks_of(on_the_floor(boost=40.0, unlimited_boost=False),
                                        Straight(), steps=120)


def test_a_demolition_takes_a_supersonic_hit_and_a_bump_is_none():
    parked = {Car(Team.ORANGE, 1): CarStart((0, 500, 17), 0.0, bot="parked")}
    at_speed = marks_of(on_the_floor(others=parked), Straight(boost=True), steps=300)
    assert at_speed["demolition"] > at_speed["supersonic"]
    bumped = marks_of(on_the_floor(others=parked), Straight(), steps=300)
    assert "demolition" not in bumped


def test_the_driving_marks_need_no_ball():
    for mark in ("reverse", "supersonic", "drift", "double_jump", "dodge", "full_boost",
                 "demolition"):
        assert mark in MARKS
        Scenario("none", {PLAYER: CarStart((0, 0, 17))}, None, passes=(mark,))
