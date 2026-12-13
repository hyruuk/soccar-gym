"""The packs that come with soccar-gym: each scenario has a demonstration, which passes it;
doing nothing does not, nor does the plain way round the mechanic it is there to teach."""

import dataclasses
import math
import re

import numpy as np
import pytest
from scripted import (Aerial, Carry, DriftTurn, DriveAtBall, FrontFlip, HalfFlip, Hop,
                      JumpOffTheRoof, Pilot, SpeedFlip, Straight, Wavedash, fly)

from soccar_gym.env import SoccarEnv
from soccar_gym.scenarios.demos import (TRIGGER_TAP_STEPS, AerialShot, BotAtTheWheel,
                                        Demonstration, Recorded, Taps, analog_action,
                                        controls_array, driver_for, make_driver, read_take,
                                        write_takes)

from soccar_gym.controls import NO_CONTROLS, Button, Controls
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.attempt import attempt_simulation
from soccar_gym.scenarios.files import (BUILT_IN_FOLDER, TEACHING_ORDER, TUTORIAL,
                                        ScenarioFileError, load_pack, pack_files)
from soccar_gym.scenarios.model import INPUT_NAMES, worded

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
    "aerial-shots/lob-ahead": {"driving it in along the floor": DriveAtBall},
    "aerial-shots/fast-aerial-shot": {"an aerial with one jump": lambda: AerialShot(jumps=1)},
    # The tutorial: each lesson asks for the control it teaches.
    "tutorial-controls/reverse": {"turning round and driving through": lambda: DriftTurn(
        slide=False)},
    "tutorial-controls/boost": {"the throttle alone": Straight},
    "tutorial-controls/drift": {"a turn without a slide": lambda: DriftTurn(slide=False)},
    "tutorial-controls/double-jump": {"one jump": lambda: Hop(within=900.0)},
    "tutorial-controls/flip": {"a second jump, the stick let go": lambda: FrontFlip(stick=False),
                               "driving": Straight},
    "tutorial-controls/air-control": {"landing on the roof and jumping off it": JumpOffTheRoof},
    "tutorial-rules/demolition": {"running into it without boost": Straight},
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


@pytest.mark.parametrize("pack", ["tutorial-controls", "tutorial-rules", "basics", "mechanics",
                                  "aerial-shots"])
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


@pytest.mark.parametrize("pack", ["tutorial-controls", "tutorial-rules", "basics", "mechanics",
                                  "aerial-shots"])
def test_an_env_of_buttons_plays_every_example_with_buttons_and_the_example_passes(pack):
    """A player who has the 12 buttons and nothing else is shown what buttons can do."""
    env = SoccarEnv(scenario=pack)                              # digital
    nothing = env.action_space.sample() * 0
    for place, scenario in enumerate(env.pack.scenarios):
        env.reset(seed=place, options={"demonstrate": True})
        terminated, held = False, set()
        while not terminated:
            _, _, terminated, _, info = env.step(nothing)
            sample = env.sample()
            held |= {sample[f"blue1_returned_{axis}"]
                     for axis in ("throttle", "steer", "pitch", "yaw", "roll")}
        assert info["scenario_outcome"] == "passed", (scenario.name, info["scenario_reason"])
        assert held <= {0.0, 1.0, -1.0}, scenario.name


def test_taps_hold_a_button_for_the_part_of_the_time_a_driver_asks_of_its_travel():
    taps = Taps()
    actions = np.array([taps.action(Controls(throttle=0.3, steer=-0.25, pitch=1.0, roll=0.0))
                        for _ in range(120)])
    assert set(np.unique(actions)) == {0, 1}
    held = actions.mean(axis=0)
    assert abs(held[Button.THROTTLE] - 0.3) < 0.03 and held[Button.REVERSE] == 0
    assert abs(held[Button.STICK_LEFT] - 0.25) < 0.02 and held[Button.STICK_RIGHT] == 0
    assert held[Button.STICK_DOWN] == 1 and held[Button.STICK_UP] == 0
    assert held[Button.AIR_ROLL_LEFT] == held[Button.AIR_ROLL_RIGHT] == 0
    # A trigger's tap is TRIGGER_TAP_STEPS steps at least, held or let go.
    throttle = actions[:, Button.THROTTLE]
    changes = np.flatnonzero(np.diff(throttle)) + 1
    assert np.diff(changes).min() >= TRIGGER_TAP_STEPS
    # The buttons and the rest go through as they are.
    action = Taps().action(Controls(jump=True, boost=True, handbrake=True, roll=-1.0))
    assert [Button(i).name for i in np.flatnonzero(action)] == [
        "JUMP", "BOOST", "POWERSLIDE", "AIR_ROLL_LEFT"]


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


def test_a_recording_gives_an_attempts_controls_again_and_passes_as_the_attempt_did(tmp_path):
    scenario = load_pack(BUILT_IN_FOLDER / "mechanics.toml").scenarios[0]
    driver, steps = driver_for(scenario), []
    played = attempt_simulation(scenario, start="now")
    while not played.has_ended:
        steps.append(driver.controls(played.snapshot()))
        played.step({PLAYER: steps[-1]})
    first = played.snapshot().scenario
    assert first.outcome == "passed"
    again = Demonstration(scenario, Recorded.of(steps)).play()
    assert (again.outcome, again.reason, again.seconds) == (first.outcome, first.reason,
                                                            first.seconds)
    # In a file, beside others, under a name; a pack names the file from its own folder.
    file = tmp_path / "examples" / "mine.npz"
    write_takes(file, {"other": controls_array([NO_CONTROLS] * 3)})
    write_takes(file, {"flip": controls_array(steps)})
    assert read_take(file, "other").shape == (3, 8) and len(read_take(file, "flip")) == len(steps)
    text = (BUILT_IN_FOLDER / "mechanics.toml").read_text()
    line = next(line for line in text.splitlines() if line.startswith("demo = "))
    (tmp_path / "mine.toml").write_text(text.replace(
        line, 'demo = { driver = "recorded", file = "examples/mine.npz", take = "flip", '
              'by = "me" }', 1))
    mine = load_pack(tmp_path / "mine.toml").scenarios[0]
    assert mine.demo["file"] == str(file) and driver_for(mine).by == "me"
    assert Demonstration(mine).play().seconds == first.seconds
    # Past its end a recording lets the car go; one that is not there says so when asked.
    short = Recorded.of(steps[:2])
    assert [short.controls(None) for _ in range(3)][-1] == NO_CONTROLS
    with pytest.raises(ValueError, match="the recording 'flop' cannot be read from"):
        Recorded(str(file), "flop").controls(None)
    with pytest.raises(ValueError, match="cannot be read from"):
        Recorded(str(tmp_path / "none.npz"), "flip").controls(None)
    for named in ('"/etc/passwd"', '"../mine.npz"', "'C:\\mine.npz'", "'\\mine.npz'",
                  "'examples\\..\\..\\mine.npz'", '""', "3"):
        (tmp_path / "bad.toml").write_text(text.replace(
            line, f'demo = {{ driver = "recorded", file = {named}, take = "flip" }}', 1))
        with pytest.raises(ScenarioFileError, match="demo: file: a file's path from the pack"):
            load_pack(tmp_path / "bad.toml")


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


def test_the_tutorial_is_two_sequences_of_lessons_played_before_every_other_pack():
    assert TUTORIAL == ("tutorial-controls", "tutorial-rules")
    assert TEACHING_ORDER[:2] == TUTORIAL and list(pack_files())[:3] == [*TUTORIAL, "basics"]
    controls, rules = (load_pack(BUILT_IN_FOLDER / f"{name}.toml") for name in TUTORIAL)
    assert (controls.title, rules.title) == ("Controls", "Rules")
    assert [scenario.name for scenario in controls.scenarios] == [
        "drive", "steer", "reverse", "boost", "drift", "jump", "double-jump", "flip",
        "air-control", "ball-cam"]
    assert [scenario.name for scenario in rules.scenarios] == [
        "score", "defend", "kickoff", "walls", "boost-pads", "demolition", "overtime"]
    # What each control lesson passes on is the control it teaches.
    assert {scenario.name: scenario.passes[0] for scenario in controls.scenarios
            if scenario.passes != ("gates",)} == {
        "reverse": "reverse then gates", "boost": "supersonic", "drift": "drift then gates",
        "flip": "dodge then landed", "air-control": "landed", "ball-cam": "touch"}
    assert controls.scenarios[-1].ball_cam is False             # it starts on car cam
    for scenario in controls.scenarios + rules.scenarios:
        # A lesson: words to read first, that fit their box, and name inputs there are.
        paragraphs = scenario.explanation.splitlines()
        assert 1 <= len(paragraphs) <= 3 and len(scenario.explanation) <= 520, scenario.name
        assert "{" not in worded(scenario.explanation) + worded(scenario.instructions)
        assert len(worded(scenario.instructions, {
            name: "the right mouse button" for name in INPUT_NAMES})) <= 80, scenario.name
    # The two lessons whose ring was behind the car show it from the start: on car cam, which
    # is what a scenario without a ball is seen on, a ring behind the car is out of view.
    for name in ("reverse", "drift"):
        lesson = next(scenario for scenario in controls.scenarios if scenario.name == name)
        car = lesson.cars[PLAYER]
        for gate in lesson.gates:
            ahead = gate.position[1] - car.position[1]
            aside = abs(gate.position[0] - car.position[0])
            assert ahead > 0 and math.degrees(math.atan2(aside, ahead)) < 40, name
    # No lesson before the boost's has any boost to hold.
    assert [scenario.boost for scenario in controls.scenarios[:3]] == [0.0, 0.0, 0.0]


#: Verbs in "-ing" that are a thing's name, not a verb's form.
_NAMES_IN_ING = {"ring", "ceiling"}


def test_the_tutorials_words_keep_to_the_writing_rules_of_simplified_technical_english():
    """What can be counted of ASD-STE100's writing rules: a sentence that says what to do has
    20 words at most and one that describes 25, a paragraph 6 sentences, no contraction, no
    verb in -ing, nothing in brackets, no semicolon."""
    for name in TUTORIAL:
        pack = load_pack(BUILT_IN_FOLDER / f"{name}.toml")
        texts = [pack.description]
        for scenario in pack.scenarios:
            words = worded(scenario.instructions)
            assert len(words.split()) <= 20, (scenario.name, words)
            texts += [words, *worded(scenario.explanation).splitlines()]
        for paragraph in texts:
            sentences = [part for part in re.split(r"(?<=[.!?])\s+", paragraph) if part]
            assert len(sentences) <= 6, paragraph
            for sentence in sentences:
                assert len(sentence.split()) <= 25, sentence
            assert not re.search(r"[;()']", paragraph), paragraph
            in_ing = {word.lower() for word in re.findall(r"[A-Za-z]+ings?\b", paragraph)}
            assert in_ing <= _NAMES_IN_ING | {"rings"}, (paragraph, in_ing)


def test_the_aerial_shots_pack_asks_for_a_goal_off_a_touch_in_the_air():
    pack = load_pack(BUILT_IN_FOLDER / "aerial-shots.toml")
    assert [scenario.name for scenario in pack.scenarios] == [
        "jump-shot", "low-aerial", "high-aerial", "from-the-side", "dropping-ball", "lob-ahead",
        "cross", "fast-aerial-shot"]
    for scenario in pack.scenarios:
        asked = "fast_aerial" if scenario.name == "fast-aerial-shot" else "aerial_touch"
        assert (scenario.passes, scenario.fails) == ((f"{asked} then goal",), ("goal",))
        assert scenario.demo["driver"] == "aerial_shot"
    # The still balls hang until they are touched: no way to score but off a jump.
    assert [scenario.name for scenario in pack.scenarios
            if not any(scenario.ball.velocity)] == ["jump-shot", "low-aerial", "high-aerial",
                                                    "from-the-side", "fast-aerial-shot"]


def test_the_aerial_shot_driver_reads_a_balls_fall_and_bounce_and_takes_one_or_two_jumps():
    from types import SimpleNamespace

    from soccar_gym.scenarios.demos import _ball_after
    hanging = SimpleNamespace(position=(0.0, 0.0, 600.0), velocity=(0.0, 0.0, 0.0))
    assert tuple(_ball_after(hanging, 2.0)) == (0.0, 0.0, 600.0)
    falling = SimpleNamespace(position=(0.0, 0.0, 743.15), velocity=(100.0, 0.0, 0.0))
    assert _ball_after(falling, 1.0) == pytest.approx((100.0, 0.0, 418.15))
    # Down after 1.414 s at 919 uu/s; up again at 0.6 of that.
    after = _ball_after(falling, 2.0)
    assert after[2] == pytest.approx(93.15 + 0.6 * 919.24 * 0.5858 - 325 * 0.5858 ** 2, abs=1.0)
    with pytest.raises(ValueError, match="jumps: 1 or 2"):
        AerialShot(jumps=3)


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
