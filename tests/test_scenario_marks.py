"""The marks of the mechanics, each for the mechanic done by rote in the simulator and not for
what looks like it. A scenario of the pack shows the mark in play
(``test_scenario_packs.py``); these are the cases the pack does not have."""

import math

import pytest
from scripted import Carry, DriveAtBall, Idle, Script, SpeedFlip

from soccar_gym.controls import Controls
from soccar_gym.scenarios import MARKS, PLAYER, BallStart, CarStart, Scenario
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


def test_marks_that_take_a_ball_are_refused_without_one():
    for mark in ("wall_touch", "fast_aerial", "carry", "flick"):
        assert mark in MARKS
        with pytest.raises(ValueError, match="counts on the ball and has none"):
            Scenario("none", {PLAYER: CarStart((0, 0, 17))}, None, passes=(mark,))
    for mark in ("wavedash", "half_flip", "speed_flip"):
        Scenario("none", {PLAYER: CarStart((0, 0, 17))}, None, passes=(mark,))
