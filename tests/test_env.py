"""The env: Gymnasium's contract, the match it plays, what it logs, and that a match replays."""

import dataclasses
import json
import math
import os
import subprocess
import sys
import textwrap

import gymnasium
import numpy as np
import pytest
import RocketSim as rs
from gymnasium.utils.env_checker import check_env

import soccar_gym  # noqa: F401  (registers Soccar-v0)
from soccar_gym.arena_geometry import HOMEMADE_ARENA_FOLDER, MANIFEST_FILE_NAME, read_manifest
from soccar_gym.controls import ANALOG_HIGH, ANALOG_LOW, BUTTON_COUNT, Button, analog_from_buttons
from soccar_gym.env import TEAM_SIZES, SoccarEnv, observation_size, sample_fields
from soccar_gym.match import COUNTDOWN_TICKS, Car, Team
from soccar_gym.renderer import DEMOLITION_SECONDS

IDLE = np.zeros(BUTTON_COUNT, np.int8)


def press(*buttons):
    action = IDLE.copy()
    action[list(buttons)] = 1
    return action


# A physics state has no natural bound; Gymnasium's own MuJoCo envs leave theirs infinite too.
@pytest.mark.filterwarnings("ignore:.*Box observation space m")
def test_it_passes_gymnasiums_env_checker():
    check_env(SoccarEnv(match_seconds=5), skip_render_check=True)


@pytest.mark.filterwarnings("ignore:.*Box observation space m")
@pytest.mark.parametrize("team_size", [2, 3])
def test_a_team_match_passes_gymnasiums_env_checker(team_size):
    check_env(SoccarEnv(match_seconds=5, team_size=team_size), skip_render_check=True)


@pytest.mark.parametrize("team_size, size", [(1, 87), (2, 127), (3, 167)])
def test_gymnasium_makes_it_by_its_id_in_each_team_size(team_size, size):
    env = gymnasium.make("Soccar-v0", match_seconds=5, team_size=team_size)
    observation, _ = env.reset(seed=0)
    assert observation.shape == (size,) == (observation_size(team_size),)
    assert observation.dtype == np.float32


def test_a_match_starts_with_a_kickoff_that_the_countdown_holds_still():
    env = SoccarEnv()
    first, info = env.reset(seed=0)
    assert info == {"phase": "countdown", "blue_score": 0, "orange_score": 0}
    assert first[0:3] == pytest.approx((0, 0, rs.RLConst.BALL_REST_Z))
    assert first[29:31] == pytest.approx(-first[9:11]) and first[10] < 0
    assert first[83:87].tolist() == [300, 0, 0, 0]
    full_speed = press(Button.THROTTLE, Button.BOOST)
    for _ in range(COUNTDOWN_TICKS // 2):
        observation, _, _, _, info = env.step(full_speed)
    assert np.array_equal(observation, first) and info["phase"] == "kickoff"
    for _ in range(30):
        observation, _, _, _, info = env.step(full_speed)
    assert np.linalg.norm(observation[12:14]) > 500 and env.sample()["blue1_input_throttle"] == 1


@pytest.mark.parametrize("ticks_per_step", [1, 2, 8])
def test_a_match_against_the_bot_ends_and_its_rewards_add_up_to_the_score(ticks_per_step):
    env = SoccarEnv(match_seconds=20, ticks_per_step=ticks_per_step)
    env.reset(seed=1)
    total, terminated = 0.0, False
    while not terminated:
        _, reward, terminated, truncated, info = env.step(IDLE)
        total += reward
        assert not truncated
    assert info["phase"] == "ended" and info["blue_score"] != info["orange_score"]
    assert total == info["blue_score"] - info["orange_score"]
    assert env.sample()["seconds_left"] == 0
    with pytest.raises(ValueError, match="ended"):
        env.step(IDLE)


def test_ball_cam_switches_on_each_press_not_while_held():
    env = SoccarEnv()
    env.reset(seed=0)
    switches = []
    for action in (press(Button.BALL_CAM), press(Button.BALL_CAM), IDLE, press(Button.BALL_CAM)):
        env.step(action)
        switches.append(env.sample()["ball_cam"])
    assert switches == [False, False, False, True]


def test_a_demolished_car_bursts_where_it_was_last_whole_for_a_second_and_a_half():
    env = SoccarEnv()
    env.reset(seed=3)
    for _ in range(COUNTDOWN_TICKS // 2):
        env.step(IDLE)
    # The bot's car stands ahead of the player's, which comes at it at full speed.
    arena, view = env.unwrapped._simulation._arena, env.unwrapped._view
    ahead = rs.Angle(math.pi / 2, 0, 0).as_rot_mat()
    arena._rocketsim_cars[Car(Team.ORANGE, 1)].set_state(rs.CarState(pos=rs.Vec(0, -600, 17)))
    arena._rocketsim_cars[Car(Team.BLUE, 1)].set_state(rs.CarState(
        pos=rs.Vec(0, -1000, 17), vel=rs.Vec(0, 2290, 0), rot_mat=ahead, boost=100))
    shown = []
    for _ in range(120):
        env.step(press(Button.THROTTLE, Button.BOOST))
        shown.append(view.contents()[0].demolitions)
    first = next(index for index, demolitions in enumerate(shown) if demolitions)
    (burst,) = shown[first]
    assert burst.team is Team.ORANGE and burst.seconds == 0
    assert burst.position[:2] == pytest.approx((0, -600), abs=120)
    steps = round(DEMOLITION_SECONDS * 60)
    assert [len(demolitions) for demolitions in shown[first:first + steps + 5]] == (
        [1] * steps + [0] * 5)
    assert shown[first + 30][0].seconds == pytest.approx(0.5)
    assert shown[first + 30][0].position == burst.position
    # A new match starts with none.
    env.step(IDLE)
    arena._rocketsim_cars[Car(Team.ORANGE, 1)].set_state(rs.CarState(pos=rs.Vec(0, 0, 17)))
    env.reset(seed=3)
    assert view is not env.unwrapped._view or not env.unwrapped._view.contents()[0].demolitions


@pytest.mark.parametrize("team_size", TEAM_SIZES)
def test_sample_logs_the_same_fields_every_step_and_the_controls_each_car_obeyed(team_size):
    env = SoccarEnv(team_size=team_size)
    env.reset(seed=0)
    throttle = press(Button.THROTTLE)
    for step in range(COUNTDOWN_TICKS // 2 + 5):
        env.step(throttle)
        sample = env.sample()
        assert tuple(sample) == env.sample_fields == sample_fields(team_size)
        assert all(isinstance(value, (str, bool, int, float)) for value in sample.values())
        in_countdown = step < COUNTDOWN_TICKS // 2
        assert sample["blue1_input_throttle"] == (0 if in_countdown else 1)
        assert sample["orange1_input_throttle"] == (0 if in_countdown else 1)


def test_a_sample_holds_the_controls_each_cars_bot_or_player_gave_for_the_step():
    env = SoccarEnv(bots={"orange1": "beast"})
    env.reset(seed=0)
    assert env.sample()["orange1_returned_throttle"] == 0
    throttle = press(Button.THROTTLE)
    for _ in range(COUNTDOWN_TICKS // 2 + 200):
        env.step(throttle)
        sample = env.sample()
        returned = env._simulation.returned_controls
        for car in returned:
            assert dataclasses.astuple(returned[car]) == tuple(
                sample[f"{car.name}_returned_{name}"]
                for name in ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost",
                             "handbrake"))
    # The player's throttle is given through the countdown, and obeyed after it.
    assert sample["blue1_returned_throttle"] == sample["blue1_input_throttle"] == 1
    env.reset(seed=0)
    env.step(throttle)
    assert (env.sample()["blue1_returned_throttle"], env.sample()["blue1_input_throttle"]) == (
        1, 0)


def test_a_match_is_played_again_from_its_seed_its_actions_and_the_controls_its_bots_returned():
    actions = [press(Button.THROTTLE), press(Button.THROTTLE, Button.BOOST),
               press(Button.THROTTLE, Button.STICK_LEFT)]

    def played(env, steps=COUNTDOWN_TICKS // 2 + 400):
        env.reset(seed=5)
        observations, samples = [], []
        for step in range(steps):
            observations.append(env.step(actions[step // 100 % len(actions)])[0])
            samples.append(env.sample())
        return np.array(observations), samples

    against_beast = SoccarEnv(bots={"orange1": "beast"})
    observations, samples = played(against_beast)
    # The chaser would play another match: the record is at orange1's wheel, not a bot.
    replaying = SoccarEnv()
    assert not np.array_equal(played(replaying)[0], observations)
    replaying.replay_bots_from(samples)
    replayed, replayed_samples = played(replaying)
    assert np.array_equal(replayed, observations) and replayed_samples == samples
    with pytest.raises(ValueError, match="holds the controls of 580 steps: none for step 580"):
        replaying.step(actions[0])
    with pytest.raises(ValueError, match="a sample has no orange1_returned_throttle"):
        replaying.replay_bots_from([{"blue1_returned_throttle": 1.0}])


def test_provenance_says_which_bot_drives_each_car_and_what_a_match_replays_from():
    provenance = SoccarEnv(team_size=2, bots={"orange2": "beast"}).provenance()
    version = provenance["soccar_gym_version"]
    assert provenance["bots"] == {"blue2": "chaser", "orange1": "chaser", "orange2": "beast"}
    assert provenance["bot_details"]["orange2"] == {
        "kind": "builtin", "id": "beast", "version": version, "sha256": None,
        "licence": "MIT", "deterministic": True, "options": {}}
    assert list(provenance["bot_details"]) == ["blue2", "orange1", "orange2"]
    assert provenance["replay"] == "seed and actions"
    json.dumps(provenance)


def test_each_car_is_logged_under_its_name():
    fields = sample_fields(3)
    for car in ("blue1", "blue2", "blue3", "orange1", "orange2", "orange3"):
        assert f"{car}_x" in fields and f"{car}_input_throttle" in fields
    per_pair_of_cars = len(sample_fields(2)) - len(sample_fields(1))
    assert len(sample_fields(3)) - len(sample_fields(2)) == per_pair_of_cars


@pytest.mark.parametrize("team_size", [2, 3])
def test_a_team_kickoff_puts_each_car_at_a_different_spot_mirrored_for_orange(team_size):
    for seed in range(4):
        env = SoccarEnv(team_size=team_size)
        observation = env.reset(seed=seed)[0]
        cars = observation[9:9 + 2 * team_size * 20].reshape(2 * team_size, 20)
        blue, orange = cars[:team_size, :2], cars[team_size:, :2]
        assert len({tuple(spot) for spot in blue}) == team_size
        assert orange == pytest.approx(-blue)


@pytest.mark.parametrize("team_size", [2, 3])
def test_a_team_match_against_the_bots_ends_and_its_rewards_add_up_to_the_score(team_size):
    env = SoccarEnv(match_seconds=20, team_size=team_size)
    env.reset(seed=2)
    total, terminated = 0.0, False
    while not terminated:
        _, reward, terminated, _, info = env.step(IDLE)
        total += reward
    assert info["phase"] == "ended" and info["blue_score"] != info["orange_score"]
    assert total == info["blue_score"] - info["orange_score"]


def test_car_bodies_are_the_ones_named_the_others_the_default_and_logged():
    env = SoccarEnv(team_size=2, car_bodies={"blue1": "plank", "orange2": "merc"})
    assert env.provenance()["car_bodies"] == {"blue1": "plank", "blue2": "breakout",
                                              "orange1": "dominus", "orange2": "merc"}
    env.reset(seed=3)
    bodies = env.unwrapped._simulation.car_bodies
    assert [body.value for body in bodies.values()] == ["plank", "breakout", "dominus", "merc"]
    assert SoccarEnv().provenance()["car_bodies"] == {"blue1": "octane", "orange1": "dominus"}


@pytest.mark.parametrize("car_bodies, problem", [
    ({"blue2": "merc"}, "not a car of this match"),
    ({"blue1": "batmobile"}, "not one of"),
])
def test_a_car_body_that_is_not_one_is_refused(car_bodies, problem):
    with pytest.raises(ValueError, match=problem):
        SoccarEnv(car_bodies=car_bodies)


def test_a_match_plays_differently_with_another_body():
    def played(body):
        env = SoccarEnv(match_seconds=20, car_bodies={"blue1": body})
        observation, _ = env.reset(seed=5)
        for step in range(COUNTDOWN_TICKS // 2 + 120):
            observation, *_ = env.step(press(Button.THROTTLE, Button.BOOST, Button.STICK_LEFT))
        return observation

    assert np.array_equal(played("merc"), played("merc"))
    assert not np.array_equal(played("merc"), played("octane"))


def test_provenance_names_the_versions_and_the_meshes():
    provenance = SoccarEnv().provenance()
    assert provenance["collision_meshes"] == read_manifest(HOMEMADE_ARENA_FOLDER / MANIFEST_FILE_NAME)
    assert provenance["rocketsim_version"] == "2.2.1"
    assert (provenance["ticks_per_second"], provenance["ticks_per_step"]) == (120, 2)
    assert SoccarEnv(camera={"distance": 300}).provenance()["camera"]["distance"] == 300
    assert SoccarEnv(team_size=3).provenance()["team_size"] == 3


@pytest.mark.parametrize("arguments", [
    {"match_seconds": 0}, {"match_seconds": -5}, {"match_seconds": True}, {"match_seconds": "300"},
    {"team_size": 0}, {"team_size": 4}, {"team_size": 2.0}, {"team_size": True},
    {"team_size": "2"},
    {"ticks_per_step": 0}, {"ticks_per_step": 1.5}, {"ticks_per_step": True},
    {"render_mode": "human"}, {"render_width": 0}, {"render_height": 72.5},
    {"camera": {"field_of_view": 130}}, {"camera": {"swivel_speed": 5}},
])
def test_arguments_out_of_range_are_refused(arguments):
    with pytest.raises(ValueError):
        SoccarEnv(**arguments)


def test_stepping_before_reset_is_refused():
    with pytest.raises(ValueError, match="reset"):
        SoccarEnv().step(IDLE)


def _play(seed, steps):
    env, actions = SoccarEnv(), np.random.default_rng(seed)
    observations = [env.reset(seed=seed)[0]]
    for _ in range(steps):
        observations.append(env.step(actions.integers(0, 2, BUTTON_COUNT, dtype=np.int8))[0])
    return np.array(observations)


@pytest.mark.parametrize("bot, times", [("beast", 2), ("chaser", 0)])
def test_a_reset_builds_what_beast_would_build_in_its_first_step_of_play(
        monkeypatch, bot, times):
    from soccar_gym.simulation import MatchSimulation
    built = []
    real = MatchSimulation.warm_up
    monkeypatch.setattr(MatchSimulation, "warm_up",
                        lambda self: built.append(self.snapshot().step) or real(self))
    env = SoccarEnv(match_seconds=5, bots={"orange1": bot})
    env.reset(seed=1)
    env.step(env.action_space.sample())
    env.reset(seed=2)
    assert built == [0] * times


def test_the_same_seed_and_actions_play_the_same_match_and_seeds_vary_the_kickoffs():
    assert np.array_equal(_play(4, 2000), _play(4, 2000))
    assert len({tuple(_play(seed, 0)[0][9:11]) for seed in range(8)}) > 1


_MATCH_DIGEST = textwrap.dedent("""
    import hashlib
    import sys
    import numpy as np
    from soccar_gym.env import SoccarEnv

    env = SoccarEnv(match_seconds=30, team_size=int(sys.argv[1]))
    actions = np.random.default_rng(7)
    digest = hashlib.sha256(env.reset(seed=3)[0].tobytes())
    terminated = False
    while not terminated:
        observation, reward, terminated, _, info = env.step(actions.integers(0, 2, 12, dtype=np.int8))
        digest.update(observation.tobytes() + repr((reward, sorted(env.sample().items()))).encode())
    print(digest.hexdigest(), info["blue_score"], info["orange_score"])
""")


@pytest.mark.parametrize("team_size", [1, 3])
def test_a_match_replays_identically_in_another_process(team_size):
    """A 3v3 too: every arena steps its cars in the same order (test_engine.py)."""
    runs = [subprocess.run([sys.executable, "-c", _MATCH_DIGEST, str(team_size)],
                           capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": hash_seed}).stdout
            for hash_seed in ("1", "2")]
    assert runs[0] == runs[1]
    _, blue_score, orange_score = runs[0].split()
    assert int(blue_score) + int(orange_score) > 0


@pytest.mark.filterwarnings("ignore:.*Box observation space m")
def test_analog_mode_passes_gymnasiums_env_checker():
    check_env(SoccarEnv(match_seconds=5, input_mode="analog"), skip_render_check=True)


def test_analog_pushed_all_the_way_plays_the_same_match_as_digital():
    digital, analog = SoccarEnv(), SoccarEnv(input_mode="analog")
    observations = [digital.reset(seed=6)[0]], [analog.reset(seed=6)[0]]
    buttons = np.random.default_rng(6).integers(0, 2, (1500, BUTTON_COUNT), dtype=np.int8)
    for pressed in buttons:
        observations[0].append(digital.step(pressed)[0])
        observations[1].append(analog.step(analog_from_buttons(pressed.astype(bool)))[0])
    assert np.array_equal(np.array(observations[0]), np.array(observations[1]))


def test_an_analog_match_replays_identically():
    def play():
        env = SoccarEnv(input_mode="analog", controller={"deadzone": 0.1})
        actions = np.random.default_rng(8)
        observations = [env.reset(seed=8)[0]]
        for _ in range(1500):
            action = actions.uniform(ANALOG_LOW, ANALOG_HIGH).astype(np.float32)
            observations.append(env.step(action)[0])
        return np.array(observations)

    assert np.array_equal(play(), play())


@pytest.mark.parametrize("arguments", [
    {"input_mode": "keyboard"}, {"controller": {"deadzone": 1.5}}, {"controller": {"sensitivity": 1}},
])
def test_input_arguments_out_of_range_are_refused(arguments):
    with pytest.raises(ValueError):
        SoccarEnv(**arguments)


def test_provenance_names_the_input_mode_and_the_controller_settings():
    provenance = SoccarEnv(input_mode="analog", controller={"deadzone": 0.15}).provenance()
    assert provenance["input_mode"] == "analog" and provenance["controller"]["deadzone"] == 0.15
