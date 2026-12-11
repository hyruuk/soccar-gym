"""What an attempt at a scenario shows: its on-screen display, its gates, and no ball without
one."""

import math

import numpy as np
import pytest

from soccar_gym.arena_geometry import (HOMEMADE_ARENA_FOLDER, collision_mesh_files,
                                       read_collision_mesh_file)
from soccar_gym.camera import CameraSettings
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.engine import SoccarArena
from soccar_gym.hud import FAILED, PASSED, HudPainter, hud_for, scenario_hud_for
from soccar_gym.match import Match
from soccar_gym.renderer import GATE, Camera, GateRing, Renderer, Scene
from soccar_gym.scenarios import PLAYER, BallStart, CarStart, Gate, Scenario
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.view import SoccarView

WIDTH, HEIGHT = 640, 360
FULL_SPEED = Controls(throttle=1.0, boost=True)
CAR = {PLAYER: CarStart((0.0, 2500.0, 17.0), yaw=math.pi / 2)}
OPEN_GOAL = Scenario("open-goal", ball=BallStart((0.0, 4000.0, 93.15)), cars=CAR,
                     title="Open goal", instructions="Drive the ball into the goal",
                     passes=("goal",), time_limit=8.0)
GATES = (Gate((0.0, 3000.0, 150.0), 200.0), Gate((300.0, 3600.0, 150.0), 200.0))
COURSE = Scenario("course", ball=None, cars=CAR, title="Course", instructions="Through both",
                  gates=GATES, passes=("gates",), time_limit=8.0)


def hud_after(scenario, controls, steps, start="now"):
    simulation = attempt_simulation(scenario, start=start)
    for _ in range(steps):
        if simulation.has_ended:
            break
        simulation.step({PLAYER: controls})
    snapshot = simulation.snapshot()
    return scenario_hud_for(snapshot.scenario, snapshot.match, 100.0)


def test_a_waiting_attempt_shows_its_title_and_instructions_and_its_whole_time():
    hud = hud_after(OPEN_GOAL, NO_CONTROLS, 30, start="input")
    assert (hud.banner, hud.caption) == ("Open goal", "Drive the ball into the goal")
    assert (hud.clock, hud.label, hud.scores) == ("0:08", "Open goal", False)
    assert hud.banner_size < hud_for(Match(600).state(), 0.0).banner_size


def test_a_countdown_shows_its_seconds_over_the_instructions():
    hud = hud_after(OPEN_GOAL, NO_CONTROLS, 30, start="countdown")
    assert (hud.banner, hud.caption) == ("3", "Drive the ball into the goal")
    assert hud_after(OPEN_GOAL, NO_CONTROLS, 170, start="countdown").banner == "1"


def test_a_live_attempt_shows_its_clock_and_the_gates_passed():
    hud = hud_after(OPEN_GOAL, NO_CONTROLS, 90)
    assert (hud.banner, hud.caption, hud.clock) == ("", "", "0:07")
    assert hud_after(COURSE, NO_CONTROLS, 1).label == "Course  0/2"
    assert hud_after(COURSE, FULL_SPEED, 60).label == "Course  1/2"


def test_an_attempt_that_is_over_says_passed_or_failed_and_why():
    passed = hud_after(OPEN_GOAL, FULL_SPEED, 2000)
    assert (passed.banner, passed.banner_color) == ("PASSED", PASSED)
    assert passed.caption.startswith("Goal  ") and passed.caption.endswith(" s")
    failed = hud_after(OPEN_GOAL, NO_CONTROLS, 2000)
    assert (failed.banner, failed.banner_color, failed.caption) == ("FAILED", FAILED,
                                                                     "Out of time")
    assert failed.clock == "0:00"


def test_a_scenario_without_a_time_limit_counts_the_time_played():
    free = Scenario("free", cars=CAR, time_limit=None)
    assert hud_after(free, NO_CONTROLS, 60 * 65).clock == "1:05"


def test_the_painter_paints_an_attempts_display_without_scores():
    painter, frame = HudPainter(WIDTH, HEIGHT), np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    waiting = painter.paint(frame, hud_after(OPEN_GOAL, NO_CONTROLS, 1, start="input"))
    match = painter.paint(frame, hud_for(Match(600).state(), 100.0))
    blue_box = (slice(8, 30), slice(WIDTH // 2 - 105, WIDTH // 2 - 40))
    assert match[blue_box].any() and not waiting[blue_box].any()
    assert waiting[HEIGHT // 3 - 20:HEIGHT // 3 + 20].any()
    passed = painter.paint(frame, hud_after(OPEN_GOAL, FULL_SPEED, 2000))
    green = (passed[..., 1].astype(int) > 180) & (passed[..., 0] < 120)
    assert green[HEIGHT // 3 - 30:HEIGHT // 3 + 30].sum() > 500


def view_of(scenario, steps=0, controls=NO_CONTROLS):
    simulation = attempt_simulation(scenario, start="now")
    view = SoccarView(PLAYER, CameraSettings())
    view.start(simulation.snapshot())
    for _ in range(steps):
        simulation.step({PLAYER: controls})
        view.advance(simulation.snapshot(), 2 / 120)
    return view


def test_a_scene_holds_the_gates_still_to_pass_the_next_one_marked():
    scene, _ = view_of(COURSE).contents()
    assert scene.gates == (GateRing((0.0, 3000.0, 150.0), 200.0, (0.0, 1.0, 0.0), True),
                           GateRing((300.0, 3600.0, 150.0), 200.0, (0.0, 1.0, 0.0), False))
    scene, hud = view_of(COURSE, 60, FULL_SPEED).contents()
    assert scene.gates == (GateRing((300.0, 3600.0, 150.0), 200.0, (0.0, 1.0, 0.0), True),)
    assert hud.label == "Course  1/2"
    assert view_of(OPEN_GOAL).contents()[0].gates == ()


def test_a_scenario_without_a_ball_shows_none_and_ball_cam_looks_at_the_next_gate():
    turned = Scenario("turned", ball=None, cars={PLAYER: CarStart((0.0, 0.0, 17.0))},
                      gates=(Gate((0.0, 2000.0, 300.0), 200.0),), passes=("gates",))
    scene, _ = view_of(turned, 120).contents()
    assert scene.ball_position is None
    toward_gate = np.array([0.0, 2000.0, 300.0]) - scene.camera.position
    assert scene.camera.forward @ toward_gate / np.linalg.norm(toward_gate) > 0.95
    assert view_of(OPEN_GOAL).contents()[0].ball_position == (0.0, 4000.0, 93.15)


def test_a_scenario_starts_on_ball_cam_unless_it_says_car_cam():
    on_the_roof = Scenario("roof", ball=BallStart((0.0, 2515.0, 150.0)), cars=CAR,
                           passes=("goal",), ball_cam=False)
    view = view_of(on_the_roof)
    assert not view.ball_cam and view_of(OPEN_GOAL).ball_cam
    # Car cam looks where the car faces: at orange's goal, not up at the ball on its roof.
    assert view.contents()[0].camera.forward[1] > 0.99
    view.press_ball_cam(True)
    assert view.ball_cam


@pytest.fixture(scope="module")
def renderer():
    meshes = [read_collision_mesh_file(path)
              for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
    try:
        renderer = Renderer(WIDTH, HEIGHT, meshes, SoccarArena().pad_spots())
    except RuntimeError as error:
        pytest.skip(str(error))
    yield renderer
    renderer.close()


def test_a_gate_is_drawn_as_a_ring_the_next_one_in_its_own_color(renderer):
    camera = Camera((0.0, -2000.0, 300.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 90.0)
    pads = (False,) * len(SoccarArena().pad_spots())
    empty = renderer.draw(Scene(camera, None, (), pads))

    def ring(is_next):
        gate = GateRing((0.0, 0.0, 300.0), 250.0, (0.0, 1.0, 0.0), is_next)
        frame = renderer.draw(Scene(camera, None, (), pads, gates=(gate,)))
        return (frame != empty).any(axis=2), frame

    changed, frame = ring(True)
    rows, columns = np.nonzero(changed[:HEIGHT // 2 + 20])
    # A ring around the middle of the screen: wider than its tube, and hollow.
    assert abs(columns.mean() - WIDTH / 2) < 3 and columns.max() - columns.min() > 60
    assert not changed[HEIGHT // 2 - 8:HEIGHT // 2 + 8, WIDTH // 2 - 8:WIDTH // 2 + 8].any()
    color = frame[changed & (frame.max(axis=2) > 200)].mean(axis=0) / 255
    assert color == pytest.approx(GATE[True], abs=0.12)
    later, later_frame = ring(False)
    assert (later == changed).mean() > 0.999
    assert not np.array_equal(later_frame[changed], frame[changed])
