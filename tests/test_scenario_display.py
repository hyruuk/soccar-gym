"""What an attempt at a scenario shows: its on-screen display, its gates, and no ball without
one."""

import dataclasses
import math

import numpy as np
import pytest

from soccar_gym.arena_geometry import (HOMEMADE_ARENA_FOLDER, collision_mesh_files,
                                       read_collision_mesh_file)
from soccar_gym.camera import CameraSettings
from soccar_gym.controls import NO_CONTROLS, Button, Controls
from soccar_gym.engine import SoccarArena
from soccar_gym.env import SoccarEnv
from soccar_gym.hud import (FAILED, PASSED, HudPainter, held_inputs, hud_for, input_words,
                            page_of, scenario_hud_for)
from soccar_gym.match import Match
from soccar_gym.renderer import GATE, Camera, GateRing, Renderer, Scene
from soccar_gym.scenarios import PLAYER, BallStart, CarStart, Gate, Scenario
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.model import INPUT_NAMES, worded
from soccar_gym.settings import Bindings, input_names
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


LESSON = Scenario("boost", ball=None, cars=CAR, title="Boost",
                  instructions="Hold {boost} until the car is supersonic",
                  explanation="Hold {boost} with {throttle}.\n\n{steer} is not needed here.",
                  passes=("supersonic",), time_limit=6.0)
ON_A_CONTROLLER = input_names(Bindings(), on_controller=True)


def test_a_lesson_shows_its_explanation_until_it_starts_and_its_instructions_as_it_is_played():
    simulation = attempt_simulation(LESSON, start="input")
    status, match = simulation.snapshot().scenario, simulation.snapshot().match
    waiting = scenario_hud_for(status, match, 100.0, ON_A_CONTROLLER)
    assert (waiting.banner, waiting.caption) == ("Boost", "Hold X until the car is supersonic")
    assert waiting.text == ("Hold X with the right trigger.", "The left stick is not needed here.")
    assert waiting.hint == ""
    # Nobody said what holds what: the inputs by their own names.
    assert scenario_hud_for(status, match, 100.0).text[0] == \
        "Hold the boost button with the throttle."
    simulation.step({PLAYER: Controls(throttle=1.0)})
    playing = simulation.snapshot()
    played = scenario_hud_for(playing.scenario, playing.match, 100.0, ON_A_CONTROLLER)
    assert (played.text, played.hint) == ((), "Hold X until the car is supersonic")
    # A scenario that is no lesson keeps the screen clear while it is played.
    assert hud_after(OPEN_GOAL, NO_CONTROLS, 30).hint == ""


def test_a_player_reads_a_lessons_explanation_a_page_at_a_time_and_begins_on_the_last():
    simulation = attempt_simulation(LESSON, start="input")
    status, match = simulation.snapshot().scenario, simulation.snapshot().match

    def page(number):
        hud = scenario_hud_for(status, match, 100.0, ON_A_CONTROLLER, number, ("A", "B"))
        return hud.text, hud.hint

    assert page(0) == (("Hold X with the right trigger.",), "1/2   ·   Press A to continue")
    assert page(1) == (("The left stick is not needed here.",),
                       "2/2   ·   Press A to begin   ·   B: previous page")
    # A scenario with nothing to read says what begins it; one page has no count.
    waiting = attempt_simulation(OPEN_GOAL, start="input").snapshot()
    assert scenario_hud_for(waiting.scenario, waiting.match, 0.0, None, 0,
                            ("Enter", "Backspace")).hint == "Press Enter to begin"
    assert page_of(["One."], 0, "A", "B") == (("One.",), "Press A to begin")
    # A countdown is nobody's to begin: the whole text, and no key.
    counting = attempt_simulation(LESSON, start="countdown").snapshot()
    hud = scenario_hud_for(counting.scenario, counting.match, 0.0, None, 0, ("A", "B"))
    assert (len(hud.text), hud.hint, hud.banner) == (2, "", "3")


def test_a_view_turns_the_pages_and_opens_a_scenario_played_again_on_its_last_page():
    view = SoccarView(PLAYER, CameraSettings())
    simulation = attempt_simulation(LESSON, start="input")
    view.start(simulation.snapshot())
    assert len(view.contents()[1].text) == 2 and not view.contents()[1].hint
    view.show_pages("A", "B")
    assert view.contents()[1].hint == "1/2   ·   Press A to continue"
    assert not view.turn_page(-1) and view.turn_page(1) and not view.turn_page(1)
    assert view.contents()[1].text == ("The stick is not needed here.",)
    assert view.turn_page(-1) and view.contents()[1].hint == "1/2   ·   Press A to continue"
    # The same scenario again: it was read. Another one: from its first page.
    view.start(attempt_simulation(LESSON, start="input").snapshot())
    assert view.contents()[1].hint == "2/2   ·   Press A to begin   ·   B: previous page"
    view.start(attempt_simulation(OPEN_GOAL, start="input").snapshot())
    assert view.contents()[1].hint == "Press A to begin" and not view.turn_page(1)
    view.start(attempt_simulation(LESSON, start="input").snapshot())
    assert view.contents()[1].hint == "1/2   ·   Press A to continue"
    # Nothing to turn once the attempt is live.
    simulation = attempt_simulation(LESSON, start="now")
    view.start(simulation.snapshot())
    assert not view.turn_page(-1)
    env = SoccarEnv(scenario="tutorial-controls/steer")
    env.reset(seed=0)
    env.show_pages("Enter", "Backspace")
    assert env.turn_page(1) and not env.turn_page(1)
    assert env._view.contents()[1].hint == "2/2   ·   Press Enter to begin   ·   Backspace: previous page"


def test_an_attempt_that_waits_can_be_begun_without_an_input():
    simulation = attempt_simulation(LESSON, start="input")
    simulation.step({PLAYER: NO_CONTROLS})
    assert simulation.snapshot().scenario.waiting
    simulation.begin_attempt()
    simulation.step({PLAYER: NO_CONTROLS})
    assert not simulation.snapshot().scenario.waiting
    assert simulation.snapshot().scenario.ticks == 2
    # A countdown is not cut short, and a match has nothing to begin.
    counting = attempt_simulation(LESSON, start="countdown")
    counting.begin_attempt()
    counting.step({PLAYER: NO_CONTROLS})
    assert counting.snapshot().scenario.waiting
    env = SoccarEnv(scenario="tutorial-controls/drive")
    nothing = env.action_space.sample() * 0
    env.reset(seed=0)
    assert env.step(nothing)[4]["phase"] == "countdown"
    env.begin()
    assert env.step(nothing)[4]["phase"] == "play"
    match = SoccarEnv()
    match.reset(seed=0)
    match.begin()
    assert match.step(match.action_space.sample() * 0)[4]["phase"] == "countdown"


def _buttons(*pressed):
    action = np.zeros(len(Button), np.int8)
    action[list(pressed)] = 1
    return action


def test_an_env_turns_the_pages_with_the_jump_and_powerslide_buttons_and_the_car_does_not_jump():
    """For a player who has the action's buttons and nothing else."""
    names = {"jump": "A", "powerslide": "B"}
    env = SoccarEnv(scenario="tutorial-controls/boost", attempt_start="pages", input_names=names)
    hint = lambda: env._view.contents()[1].hint                           # noqa: E731
    played = []

    def step(*pressed):
        played.append(_buttons(*pressed))
        return env.step(played[-1])

    env.reset(seed=0)
    assert hint() == "1/3   ·   Press A to continue"
    step(Button.JUMP)                           # Held from before the attempt: no press.
    assert hint() == "1/3   ·   Press A to continue"
    for _ in range(5):                          # The car's controls do not start it.
        step(Button.THROTTLE, Button.BOOST)
    assert env.snapshot.scenario.waiting
    step(Button.JUMP), step(Button.JUMP), step()                          # One press, one page.
    assert hint() == "2/3   ·   Press A to continue   ·   B: previous page"
    step(Button.POWERSLIDE), step()
    assert hint() == "1/3   ·   Press A to continue"
    step(Button.JUMP), step(), step(Button.JUMP), step()
    assert hint() == "3/3   ·   Press A to begin   ·   B: previous page"
    assert step(Button.JUMP)[4]["phase"] == "play"                        # Past the last page.
    # The press that began it is not the car's, nor is anything else until it is let go.
    for _ in range(10):
        step(Button.JUMP, Button.THROTTLE, Button.BOOST)
    car = env.snapshot.car(PLAYER)
    assert car.is_on_ground and np.abs(car.velocity).max() < 1.0  # It settles on its wheels.
    step()
    terminated = False
    while not terminated:
        _, reward, terminated, _, info = step(Button.THROTTLE, Button.BOOST)
    assert (reward, info["scenario_reason"], info["scenario_example"]) == (1.0, "supersonic", False)
    # The actions are all there is to it: the attempt is the same again from them.
    again = SoccarEnv(scenario="tutorial-controls/boost", attempt_start="pages")
    again.reset(seed=0)
    assert again._view.contents()[1].hint == "1/3   ·   Press jump to continue"
    for action in played:
        last = again.step(action)
    assert last[2] and again.sample() == env.sample()
    # For one attempt, then as the env starts them: the whole text and no key.
    plain = SoccarEnv(scenario="tutorial-controls/boost")
    plain.reset(seed=0, options={"attempt_start": "pages"})
    assert plain._view.contents()[1].hint == "1/3   ·   Press jump to continue"
    plain.reset(seed=0)
    assert not plain._view.contents()[1].hint and len(plain._view.contents()[1].text) == 3
    with pytest.raises(ValueError, match="attempt_start 'page': one of"):
        SoccarEnv(scenario="basics", attempt_start="page")
    with pytest.raises(ValueError, match="input_names"):
        SoccarEnv(input_names={"turbo": "X"})


def test_an_env_leaves_how_an_attempt_ended_out_of_its_frames_when_asked():
    def ended(**arguments):
        env = SoccarEnv(scenario="tutorial-controls/drive", attempt_start="now", **arguments)
        _, info = env.reset(seed=0, options={"demonstrate": True})
        terminated = False
        while not terminated:
            _, _, terminated, _, info = env.step(_buttons())
        return env, info

    env, info = ended()
    assert env._view.contents()[1].banner == "PASSED" and env.provenance()["show_outcome"]
    env, info = ended(show_outcome=False)
    hud = env._view.contents()[1]
    assert info["scenario_outcome"] == "passed" and env.provenance()["show_outcome"] is False
    assert (hud.banner, hud.caption) == ("", "") and hud.hint     # As in play: what to do.
    with pytest.raises(ValueError, match="show_outcome"):
        SoccarEnv(show_outcome="no")


def test_an_env_plays_each_scenarios_example_before_the_players_first_attempt_at_it():
    """By the seed, and by nothing the env played before: an attempt replays from its seed."""
    make = lambda: SoccarEnv(scenario="tutorial-controls", attempt_start="pages",   # noqa: E731
                             examples="first", input_names={"jump": "A", "powerslide": "B"})
    env = make()
    assert env.provenance()["scenarios"]["examples"] == "first"
    count, nothing = len(env.pack.scenarios), _buttons()
    hint = lambda of: of._view.contents()[1].hint                         # noqa: E731

    def begin():
        while env.snapshot.scenario.waiting:
            env.step(_buttons(Button.JUMP)), env.step(nothing)

    _, info = env.reset(seed=0)
    assert info["scenario_example"] and hint(env) == "Press A to see an example"   # One page.
    _, info = env.reset(seed=2)                           # The second lesson, of two pages.
    assert info["scenario_example"] and env.snapshot.scenario.waiting      # It waits to be read.
    assert hint(env) == "1/2   ·   Press A to continue"
    env.turn_page(1)
    assert hint(env) == "2/2   ·   Press A to see an example   ·   B: previous page"
    begin()
    terminated = False
    while not terminated:                       # The example drives: the player gives nothing.
        _, reward, terminated, _, info = env.step(nothing)
    assert (reward, info["scenario_outcome"], info["scenario_example"]) == (1.0, "passed", True)
    # The seed after it is the player's attempt at the same scenario, open where its text ends.
    _, info = env.reset(seed=3)
    assert (info["scenario"], info["scenario_example"]) == ("tutorial-controls/steer", False)
    assert hint(env) == "2/2   ·   Press A to begin   ·   B: previous page"
    begin()
    assert not env.step(nothing)[2] and env.sample()["blue1_returned_throttle"] == 0.0
    # An env that has played nothing gives the same for the same seed.
    fresh = make()
    assert fresh.reset(seed=3)[1]["scenario_example"] is False
    assert hint(fresh) == "2/2   ·   Press A to begin   ·   B: previous page"
    names = [scenario.name for scenario in env.pack.scenarios]
    played = [(fresh.reset(seed=seed)[1]["scenario"].split("/")[1],
               fresh.sample()["scenario_example"]) for seed in range(3 * count)]
    # Each scenario's example and then the player's attempt, then the pack again without.
    assert played[:2 * count] == [(name, example) for name in names for example in (True, False)]
    assert played[2 * count:] == [(name, False) for name in names]
    assert hint(fresh).startswith("1/")                                    # Not after an example.
    # Asked for or refused by name, whatever the seed.
    assert env.reset(seed=1, options={"demonstrate": True})[1]["scenario_example"] is True
    assert env.reset(seed=0, options={"demonstrate": False})[1]["scenario_example"] is False
    assert env.reset(seed=0, options={"scenario": "jump"})[1] == {
        **env._info(), "scenario": "tutorial-controls/jump", "scenario_example": False}
    # Without pages an example begins by itself; a scenario without one is the player's.
    now = SoccarEnv(scenario="basics/jump", examples="first")
    assert now.reset(seed=0)[1]["scenario_example"] and not now.snapshot.scenario.waiting
    assert [now.reset(seed=seed)[1]["scenario_example"] for seed in (1, 2, 3)] == [False] * 3
    free = SoccarEnv(scenario="free-play", examples="first")
    assert free.reset(seed=0)[1]["scenario_example"] is False
    with pytest.raises(ValueError, match="examples 'always': one of"):
        SoccarEnv(scenario="basics", examples="always")


def test_a_scenarios_text_names_inputs_there_are():
    assert worded("Press {jump}. {jump} jumps: {jump}", {"jump": "the right mouse button"}) == (
        "Press the right mouse button. The right mouse button jumps: The right mouse button")
    assert set(ON_A_CONTROLLER) == set(INPUT_NAMES) == set(input_names(Bindings(), False))
    with pytest.raises(ValueError, match=r"scenario boost: its explanation: \{turbo\} is not "
                                         r"an input"):
        Scenario("boost", cars=CAR, explanation="Hold {turbo}")
    with pytest.raises(ValueError, match="its instructions"):
        Scenario("boost", cars=CAR, instructions="Hold {}")


def test_the_painter_paints_a_lessons_words_in_a_box_and_its_hint_low_on_the_screen():
    painter, frame = HudPainter(WIDTH, HEIGHT), np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    simulation = attempt_simulation(LESSON, start="input")
    snapshot = simulation.snapshot()
    plain = painter.paint(frame, hud_after(OPEN_GOAL, NO_CONTROLS, 1, start="input"))
    lesson = painter.paint(frame, scenario_hud_for(snapshot.scenario, snapshot.match, 100.0))
    # The box is wider than its words: its left edge, where no banner reaches.
    box = (slice(int(HEIGHT * 0.33), int(HEIGHT * 0.42)), slice(125, 160))
    assert lesson[box].any() and not plain[box].any()
    # With words under it the banner sits higher than it does alone.
    rows = lesson[:, WIDTH // 2 - 40:WIDTH // 2 + 40].max(axis=(1, 2)) > 200
    assert rows[int(HEIGHT * 0.14):int(HEIGHT * 0.25)].any()
    simulation.step({PLAYER: Controls(throttle=1.0)})
    snapshot = simulation.snapshot()
    played = painter.paint(frame, scenario_hud_for(snapshot.scenario, snapshot.match, 0.0))
    hint = (slice(int(HEIGHT * 0.82), int(HEIGHT * 0.88)), slice(WIDTH // 4, 3 * WIDTH // 4))
    assert played[hint].any() and not played[box].any()
    # A long paragraph is wrapped: more lines, a taller box.
    wordy = painter.paint(frame, dataclasses.replace(
        scenario_hud_for(snapshot.scenario, snapshot.match, 0.0), banner="Boost",
        text=("word " * 60,)))
    assert wordy[int(HEIGHT * 0.5):int(HEIGHT * 0.6), 125:160].any()


def test_what_a_car_is_held_with_is_named_as_a_player_holds_it():
    drift = Controls(throttle=1.0, steer=-1.0, handbrake=True)
    assert held_inputs(drift, on_ground=True) == ("throttle", "left", "powerslide")
    assert input_words(held_inputs(drift, True), ON_A_CONTROLLER) == (
        "Throttle: right trigger", "Left", "Powerslide: B")
    # In the air the stick tilts and turns, and a roll is the powerslide with the stick aside.
    assert held_inputs(Controls(pitch=-1.0, jump=True), on_ground=False) == ("forward", "jump")
    assert held_inputs(Controls(roll=1.0), on_ground=False) == ("right", "powerslide")
    assert held_inputs(Controls(throttle=-1.0, boost=True, pitch=1.0), True) == ("reverse",
                                                                                 "boost")
    assert input_words(("jump", "forward")) == ("Jump", "Forward")
    assert held_inputs(NO_CONTROLS, True) == ()


def test_an_examples_frames_name_what_its_driver_holds_and_a_players_attempt_does_not():
    env = SoccarEnv(scenario="tutorial-controls/flip")
    env.name_inputs(input_names(Bindings(), on_controller=False))
    nothing = env.action_space.sample() * 0
    env.reset(seed=0, options={"demonstrate": True})
    shown = []
    for _ in range(40):
        env.step(nothing)
        shown.append(env._view.contents()[1].inputs)
    assert shown[5] == ("Throttle: W",)
    assert shown[22] == ("Throttle: W", "Jump: right mouse button")
    # The second press, with the stick forward; it stays up a moment after it was let go.
    assert shown[28] == shown[35] == ("Throttle: W", "Jump: right mouse button", "Forward")
    assert env._view.contents()[1].hint.startswith("Jump, then hold W and press the right")
    env.reset(seed=0)
    throttle = nothing.copy()
    throttle[0] = 1
    env.step(throttle)
    assert env._view.contents()[1].inputs == ()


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


def test_a_scenario_without_a_ball_shows_none_and_is_seen_on_car_cam_whatever_its_gates():
    # The car faces +x; its gate is aside, toward orange's goal. Ball cam looks at the ball
    # only: without one the camera looks where the car points, not at the gate.
    turned = Scenario("turned", ball=None, cars={PLAYER: CarStart((0.0, 0.0, 17.0))},
                      gates=(Gate((0.0, 2000.0, 300.0), 200.0),), passes=("gates",))
    scene, _ = view_of(turned, 120).contents()
    assert scene.ball_position is None
    assert scene.camera.forward[0] > 0.95 and abs(scene.camera.forward[1]) < 0.05
    assert len(scene.gates) == 1                                # it is drawn all the same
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
