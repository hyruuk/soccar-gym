"""The camera's rig: where car cam and ball cam put the eye, and how the rig follows the car."""

import math

import numpy as np
import pytest

from soccar_gym.camera import (FLOOR_CLEARANCE, TRANSITION_SECONDS, CameraSettings,
                               advance_rig, camera_view, start_rig)

SETTINGS = CameraSettings()
STEP = 1 / 60
CAR = np.array([0.0, -3000.0, 17.0])
FACING_Y, FACING_X = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
#: A car on the side wall at x = 4096, halfway up it.
WALL_CAR = np.array([4079.0, 0.0, 1000.0])


def follow(rig, seconds, car_forward=FACING_Y, on_ground=True, ball=None, ball_cam=False,
           car=CAR, settings=SETTINGS, speed=0.0):
    for step in range(round(seconds / STEP)):
        position = car + FACING_Y * speed * STEP * (step + 1)
        rig = advance_rig(rig, position, car_forward, on_ground, ball, ball_cam, STEP, settings)
    return rig


def on_screen(camera, point):
    """Where ``point`` lands on a 16:9 screen, from -1 to 1 across it and up it; None behind
    the camera."""
    forward, up = np.array(camera.forward), np.array(camera.up)
    offset = np.asarray(point) - np.array(camera.position)
    depth = offset @ forward
    if depth <= 0:
        return None
    half_width = depth * math.tan(math.radians(camera.field_of_view) / 2)
    return offset @ np.cross(up, forward) / half_width, offset @ up / (half_width * 9 / 16)


def in_sight(camera, point):
    spot = on_screen(camera, point)
    return spot is not None and abs(spot[0]) < 1 and abs(spot[1]) < 1


def horizon_slope(camera):
    """How much the screen's right rises: 0 when the arena stands upright on the screen."""
    return np.cross(camera.up, camera.forward)[2]


def test_car_cam_hangs_behind_and_above_the_car_looking_slightly_down():
    camera = camera_view(start_rig(CAR, FACING_Y, UP, ball_cam=False), CAR, None, SETTINGS)
    assert camera.position == pytest.approx(tuple(CAR + (0, -270, 100)))
    assert math.degrees(math.asin(camera.forward[2])) == pytest.approx(-3)
    assert np.dot(camera.forward, camera.up) == pytest.approx(0, abs=1e-12)


def test_the_rig_turns_with_the_car():
    rig = follow(start_rig(CAR, FACING_Y, UP, ball_cam=False), 1.0, car_forward=FACING_X)
    assert rig.forward == pytest.approx(tuple(FACING_X), abs=1e-3)


def test_the_rig_turns_round_to_a_heading_straight_behind_it():
    rig = follow(start_rig(CAR, FACING_Y, UP, ball_cam=False), 1.0, car_forward=-FACING_Y)
    assert rig.forward == pytest.approx(tuple(-FACING_Y), abs=1e-3)


def test_ball_cam_turns_the_rig_to_the_ball_and_back_in_a_quarter_second():
    ball = CAR + (2000, 0, 75)
    rig = follow(start_rig(CAR, FACING_Y, UP, ball_cam=False), 1.0, ball=ball, ball_cam=True)
    assert rig.ball_cam == 1 and rig.forward == pytest.approx(tuple(FACING_X), abs=1e-3)
    rig = follow(rig, TRANSITION_SECONDS, ball=ball, ball_cam=False)
    assert rig.ball_cam == 0


def test_ball_cam_looks_up_at_a_ball_above_the_horizon_and_keeps_the_car_in_sight():
    rig = start_rig(CAR, FACING_Y, UP, ball_cam=True)
    ball = CAR + (0, 1500, 700)
    camera = camera_view(rig, CAR, ball, SETTINGS)
    car_cam = camera_view(rig, CAR, None, SETTINGS)
    assert camera.forward[2] > car_cam.forward[2] + 0.3
    to_car = CAR - np.array(camera.position)
    below = math.degrees(math.atan2(-to_car @ np.array(camera.up), to_car @ np.array(camera.forward)))
    half_height = math.degrees(math.atan(math.tan(math.radians(SETTINGS.field_of_view) / 2) * 9 / 16))
    assert 0 < below < half_height
    assert camera.position[2] > CAR[2]


def test_a_ball_out_of_play_leaves_ball_cam_on_the_car():
    rig = start_rig(CAR, FACING_Y, UP, ball_cam=True)
    assert camera_view(rig, CAR, None, SETTINGS) == camera_view(
        start_rig(CAR, FACING_Y, UP, ball_cam=False), CAR, None, SETTINGS)


def test_along_a_wall_car_cam_shows_the_arena_upright_and_the_car_on_its_side():
    rig = follow(start_rig(WALL_CAR, FACING_X, UP, ball_cam=False), 1.0, car=WALL_CAR)
    camera = camera_view(rig, WALL_CAR, None, SETTINGS)
    assert camera.position == pytest.approx(tuple(WALL_CAR + (0, -270, 100)), abs=0.01)
    assert camera.up[2] > 0.99 and horizon_slope(camera) == pytest.approx(0, abs=1e-9)


def test_up_a_wall_car_cam_looks_up_it_from_under_the_car_and_in_the_air_it_levels():
    rig = follow(start_rig(WALL_CAR, FACING_X, UP, ball_cam=False), 1.0, car=WALL_CAR,
                 car_forward=UP)
    camera = camera_view(rig, WALL_CAR, None, SETTINGS)
    # The rig keeps the heading it came to the wall with: a nose straight up has none.
    assert rig.forward == pytest.approx(tuple(FACING_X))
    assert camera.position == pytest.approx(tuple(WALL_CAR + (-100, 0, -270)), abs=1)
    assert math.degrees(math.asin(camera.forward[2])) == pytest.approx(90 + SETTINGS.angle, abs=0.1)
    assert horizon_slope(camera) == pytest.approx(0, abs=1e-9)
    rig = follow(rig, 4.0, car=WALL_CAR, car_forward=UP, on_ground=False)
    assert rig.pitch == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("ball", [(0.0, 0.0, 93.0), (0.0, 0.0, 1900.0), (3900.0, 2500.0, 1000.0),
                                  (3900.0, 300.0, 1900.0), (3000.0, -2000.0, 93.0)],
                         ids=["centre", "high", "along", "above", "behind"])
def test_on_a_wall_ball_cam_shows_the_arena_upright_with_the_car_and_the_ball_in_sight(ball):
    ball = np.array(ball)
    rig = follow(start_rig(WALL_CAR, FACING_X, UP, ball_cam=True), 1.0, car=WALL_CAR, ball=ball,
                 ball_cam=True)
    camera = camera_view(rig, WALL_CAR, ball, SETTINGS)
    assert camera.up[2] > 0 and horizon_slope(camera) == pytest.approx(0, abs=1e-9)
    assert in_sight(camera, WALL_CAR) and in_sight(camera, ball)
    assert abs(on_screen(camera, ball)[0]) < 0.01


def test_ball_cam_looks_down_at_a_ball_under_a_car_in_the_air():
    car, ball = np.array([0.0, -2000.0, 900.0]), np.array([0.0, -1200.0, 93.0])
    rig = follow(start_rig(car, FACING_Y, UP, ball_cam=True), 1.0, car=car, on_ground=False,
                 ball=ball, ball_cam=True)
    camera = camera_view(rig, car, ball, SETTINGS)
    assert camera.position[2] > car[2] + 200 and camera.forward[2] < -0.6
    assert in_sight(camera, car) and in_sight(camera, ball)


def test_only_the_floor_stops_the_camera_swinging_under_the_car():
    rig = start_rig(CAR, FACING_Y, UP, ball_cam=True)
    for height in range(0, 3000, 100):
        camera = camera_view(rig, CAR, CAR + (0, 600, height), SETTINGS)
        assert camera.position[2] >= FLOOR_CLEARANCE - 1e-9
    high = np.array([0.0, -3000.0, 1000.0])
    camera = camera_view(start_rig(high, FACING_Y, UP, ball_cam=True), high, high + (0, 1, 800),
                         SETTINGS)
    assert camera.position[2] < high[2] - 250
    assert math.degrees(math.asin(camera.forward[2])) == pytest.approx(90 + SETTINGS.angle, abs=0.1)


def _most_turned_in_a_flip(way, with_up=True, flip_seconds=0.65):
    """The most degrees car cam's rig turns from its heading while a car in the air goes once
    round nose over tail: ``way`` 1 for a front flip, -1 for a backflip."""
    rig, most = start_rig(CAR, FACING_Y, UP, ball_cam=False), 0.0
    steps = round(flip_seconds / STEP)
    for step in range(1, steps + 1):
        angle = way * 2 * math.pi * step / steps
        forward = np.array([0.0, math.cos(angle), -math.sin(angle)])
        up = np.array([0.0, math.sin(angle), math.cos(angle)])
        rig = advance_rig(rig, CAR, forward, False, None, False, STEP, SETTINGS,
                          up if with_up else None)
        most = max(most, math.degrees(math.acos(min(1.0, float(np.array(rig.forward) @ FACING_Y)))))
    return most


@pytest.mark.parametrize("way", [1, -1])
def test_a_flip_nose_over_tail_does_not_take_car_cam_round(way):
    assert _most_turned_in_a_flip(way) < 1.0
    # What the nose's heading alone would do: on its back the car points where it came from.
    assert _most_turned_in_a_flip(way, with_up=False) > 90.0


def test_car_cam_follows_the_nose_of_a_car_that_rolled_onto_its_back_in_the_air():
    rig = start_rig(CAR, FACING_Y, UP, ball_cam=False)
    for step in range(1, 61):                  # A turn of 135 degrees in a second, wheels up.
        angle = math.radians(135) * step / 60
        forward = np.array([math.sin(angle), math.cos(angle), 0.0])
        rig = advance_rig(rig, CAR, forward, False, None, False, STEP, SETTINGS, -UP)
    assert np.array(rig.forward) @ forward > math.cos(math.radians(15))


def test_the_camera_never_rolls_and_never_turns_the_arena_upside_down():
    random = np.random.default_rng(0)
    for _ in range(300):
        car = random.uniform((-4000, -5000, 17), (4000, 5000, 2030))
        ball = random.uniform((-4000, -5000, 93), (4000, 5000, 1950))
        ball_cam, on_ground = bool(random.integers(2)), bool(random.integers(2))
        rig = start_rig(car, FACING_Y, UP, ball_cam)
        for _ in range(int(random.integers(1, 40))):
            forward = random.normal(size=3)
            rig = advance_rig(rig, car, forward / np.linalg.norm(forward), on_ground, ball,
                              ball_cam, STEP, SETTINGS)
        camera = camera_view(rig, car, ball, SETTINGS)
        assert horizon_slope(camera) == pytest.approx(0, abs=1e-9)
        assert camera.up[2] >= -1e-9 and camera.position[2] >= FLOOR_CLEARANCE - 1e-9
        assert np.dot(camera.forward, camera.up) == pytest.approx(0, abs=1e-9)


def _distance_behind(stiffness):
    """How far behind a car at supersonic speed its camera hangs, at ``stiffness``."""
    settings = CameraSettings(stiffness=stiffness)
    rig = follow(start_rig(CAR, FACING_Y, UP, ball_cam=False), 1.0, settings=settings,
                 speed=2300.0)
    car = CAR + FACING_Y * 2300.0 * 1.0
    return float((car - np.array(camera_view(rig, car, None, settings).position)) @ FACING_Y)


def test_below_full_stiffness_the_camera_pulls_back_at_speed():
    assert _distance_behind(1.0) == pytest.approx(SETTINGS.distance)
    assert SETTINGS.distance + 60 < _distance_behind(0.0) < SETTINGS.distance + 150


def test_a_placed_car_takes_the_camera_with_it():
    settings = CameraSettings(stiffness=0.0)
    rig = start_rig(CAR, FACING_Y, UP, ball_cam=False)
    kickoff = np.array([2048.0, -2560.0, 17.0])
    rig = advance_rig(rig, kickoff, FACING_Y, True, None, False, STEP, settings)
    assert rig.anchor == pytest.approx(tuple(kickoff))


@pytest.mark.parametrize("setting", [
    {"field_of_view": 120}, {"distance": 50}, {"height": 250}, {"angle": 5}, {"stiffness": 1.5},
    {"transition_speed": 0.5}, {"field_of_view": "110"}, {"angle": True},
])
def test_settings_outside_rocket_leagues_ranges_are_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        CameraSettings(**setting)
