"""The env playing attempts at scenarios: one an episode, chosen by its seed or its options."""

import os
import subprocess
import sys
import textwrap

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import soccar_gym  # noqa: F401  (registers Soccar-v0)
from soccar_gym.controls import BUTTON_COUNT, Button
from soccar_gym.env import (SCENARIO_SAMPLE_FIELDS, SCENARIO_VALUES, SoccarEnv, observation_size,
                            sample_fields)

IDLE = np.zeros(BUTTON_COUNT, np.int8)
FULL_SPEED = IDLE.copy()
FULL_SPEED[[Button.THROTTLE, Button.BOOST]] = 1
NAMES = ["open-goal", "rolling-ball", "slalom", "jump", "double-jump", "take-off",
         "fly-the-rings", "touch-in-the-air", "aerial-shot", "save"]


def play(env, action, steps=3000):
    total = 0.0
    for _ in range(steps):
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        assert not truncated
        if terminated:
            break
    return observation, total, terminated, info


@pytest.mark.filterwarnings("ignore:.*Box observation space m")
def test_an_env_of_scenarios_passes_gymnasiums_env_checker():
    check_env(SoccarEnv(scenario="basics"), skip_render_check=True)


def test_gymnasium_makes_an_env_of_scenarios_by_its_id():
    env = gymnasium.make("Soccar-v0", scenario="basics/open-goal")
    observation, info = env.reset(seed=0)
    assert observation.shape == (observation_size(1, scenario=True),) == (87 + SCENARIO_VALUES,)
    assert info["scenario"] == "basics/open-goal"


def test_passing_an_attempt_ends_the_episode_with_a_reward_of_one():
    env = SoccarEnv(scenario="basics/open-goal")
    _, info = env.reset(seed=0)
    assert info["scenario_outcome"] == "" and info["phase"] == "countdown"
    _, total, terminated, info = play(env, FULL_SPEED)
    assert terminated and total == 1.0
    assert (info["scenario_outcome"], info["scenario_reason"]) == ("passed", "goal")
    assert info["scenario_events"] == ["goal"] and info["phase"] == "ended"
    assert 0 < info["scenario_seconds"] < 8 and info["blue_score"] == 1
    with pytest.raises(ValueError, match="ended"):
        env.step(IDLE)


def test_failing_an_attempt_ends_the_episode_with_no_reward():
    env = SoccarEnv(scenario="basics/open-goal", attempt_start="now")
    env.reset(seed=0)
    observation, total, terminated, info = play(env, IDLE)
    assert terminated and total == 0.0
    assert (info["scenario_outcome"], info["scenario_reason"]) == ("failed", "time")
    assert info["scenario_seconds"] == 8.0 and observation[83] == 0.0


def test_an_attempt_waits_for_the_first_action_that_is_not_neutral():
    env = SoccarEnv(scenario="basics/open-goal")
    first, _ = env.reset(seed=0)
    for _ in range(100):
        observation, reward, terminated, _, info = env.step(IDLE)
    assert np.array_equal(observation, first) and info["phase"] == "countdown"
    assert first[83] == 8.0 and info["scenario_seconds"] == 0.0
    observation, *_, info = env.step(FULL_SPEED)
    assert info["phase"] == "play" and observation[83] < 8.0


def test_an_attempt_can_start_at_once_or_after_a_countdown():
    env = SoccarEnv(scenario="basics/open-goal", attempt_start="now")
    env.reset(seed=0)
    assert env.step(IDLE)[4]["phase"] == "play"
    env = SoccarEnv(scenario="basics/open-goal", attempt_start="countdown", attempt_countdown=0.5)
    env.reset(seed=0)
    phases = [env.step(FULL_SPEED)[4]["phase"] for _ in range(31)]
    assert phases[:29] == ["countdown"] * 29 and phases[29:] == ["play"] * 2


def test_a_packs_scenarios_follow_the_seeds_in_order():
    env = SoccarEnv(scenario="basics")
    assert [env.reset(seed=seed)[1]["scenario"] for seed in (0, 1, 2, 10, 11, 25)] == [
        f"basics/{NAMES[place]}" for place in (0, 1, 2, 0, 1, 5)]
    assert env.pack.name == "basics" and [each.name for each in env.pack.scenarios] == NAMES


def test_shuffled_each_scenario_comes_once_in_every_block_of_seeds():
    env = SoccarEnv(scenario="basics", scenario_order="shuffle")
    blocks = [[env.reset(seed=10 * block + place)[1]["scenario"].split("/")[1]
               for place in range(10)] for block in range(3)]
    assert all(sorted(block) == sorted(NAMES) for block in blocks)
    assert blocks[0] != NAMES and blocks[0] != blocks[1]
    again = SoccarEnv(scenario="basics", scenario_order="shuffle")
    assert again.reset(seed=13)[1]["scenario"] == f"basics/{blocks[1][3]}"


def test_a_reset_without_a_seed_plays_the_next_scenario():
    env = SoccarEnv(scenario="basics")
    played = [env.reset()[1]["scenario"].split("/")[1] for _ in range(3)]
    assert played == NAMES[:3]
    env.reset(seed=8)
    assert env.reset()[1]["scenario"] == "basics/save"
    assert env.reset()[1]["scenario"] == "basics/open-goal"


def test_a_resets_options_name_the_scenario_to_play():
    env = SoccarEnv(scenario="basics")
    assert env.reset(seed=3, options={"scenario": "save"})[1]["scenario"] == "basics/save"
    assert env.reset(options={"scenario": 2})[1]["scenario"] == "basics/slalom"
    assert env.reset()[1]["scenario"] == "basics/jump"
    with pytest.raises(ValueError, match="has no scenario 'shave'"):
        env.reset(options={"scenario": "shave"})
    shuffled = SoccarEnv(scenario="basics", scenario_order="shuffle")
    assert shuffled.reset(options={"scenario": "save"})[1]["scenario"] == "basics/save"
    rest = [shuffled.reset()[1]["scenario"] for _ in range(3)]
    assert "basics/save" not in rest or len(set(rest)) == 3


def test_one_scenario_named_is_the_one_every_episode_plays():
    env = SoccarEnv(scenario="basics/jump")
    assert {env.reset(seed=seed)[1]["scenario"] for seed in range(5)} == {"basics/jump"}
    assert env.reset()[1]["scenario"] == "basics/jump"


def test_the_observation_ends_with_the_next_gate_and_the_gates_left():
    env = SoccarEnv(scenario="basics/slalom", attempt_start="now")
    observation, _ = env.reset(seed=0)
    assert observation[-SCENARIO_VALUES:].tolist() == [700, 600, 150, 300, 3]
    assert observation[83] == 10.0
    env = SoccarEnv(scenario="basics/open-goal")
    assert env.reset(seed=0)[0][-SCENARIO_VALUES:].tolist() == [0, 0, 0, 0, 0]


def test_sample_logs_the_attempt_after_the_matchs_fields():
    env = SoccarEnv(scenario="basics/open-goal", attempt_start="now")
    assert env.sample_fields == sample_fields(1) + SCENARIO_SAMPLE_FIELDS
    env.reset(seed=0)
    env.step(FULL_SPEED)
    sample = env.sample()
    assert tuple(sample) == env.sample_fields
    assert (sample["scenario"], sample["scenario_outcome"], sample["scenario_reason"]) == (
        "basics/open-goal", "", "")
    assert sample["scenario_seconds"] == pytest.approx(2 / 120)
    play(env, FULL_SPEED)
    sample = env.sample()
    assert (sample["scenario_outcome"], sample["scenario_reason"], sample["scenario_events"]) == (
        "passed", "goal", "goal")


def test_provenance_names_the_pack_and_its_files_hash():
    env = SoccarEnv(scenario="basics/jump", scenario_order="shuffle", attempt_start="countdown")
    scenarios = env.provenance()["scenarios"]
    assert scenarios["pack"] == "basics" and len(scenarios["sha256"]) == 64
    assert scenarios["names"] == NAMES and scenarios["only"] == "jump"
    assert (scenarios["order"], scenarios["attempt_start"], scenarios["attempt_countdown"]) == (
        "shuffle", "countdown", 3.0)
    assert "scenarios" not in SoccarEnv().provenance()


def test_a_match_is_as_it_was_without_a_scenario():
    env = SoccarEnv()
    observation, info = env.reset(seed=0)
    assert observation.shape == (87,) and env.sample_fields == sample_fields(1)
    assert info == {"phase": "countdown", "blue_score": 0, "orange_score": 0}
    assert env.pack is None


@pytest.mark.parametrize("arguments, problem", [
    (dict(scenario="basics", scenario_order="random"), "scenario_order 'random'"),
    (dict(scenario="basics", attempt_start="later"), "attempt_start 'later'"),
    (dict(scenario="basics", attempt_countdown=0), "attempt_countdown 0"),
    (dict(scenario="no-such-pack"), "no pack 'no-such-pack'"),
    (dict(scenario="basics/no-such"), "has no scenario 'no-such'"),
])
def test_scenario_arguments_out_of_range_are_refused(arguments, problem):
    with pytest.raises(ValueError, match=problem):
        SoccarEnv(**arguments)


def test_a_pack_that_does_not_fit_the_match_is_refused_when_the_env_is_made(tmp_path):
    path = tmp_path / "pairs.toml"
    path.write_text('[[scenario]]\nname = "pair"\ntime_limit = false\n'
                    '[scenario.cars.blue1]\nposition = [0, 0, 17]\n'
                    '[scenario.cars.blue2]\nposition = [500, 0, 17]\nbot = "chaser"\n')
    with pytest.raises(ValueError, match="takes 2 cars a team: team_size 1"):
        SoccarEnv(scenario=str(path))
    env = SoccarEnv(scenario=str(path), team_size=2)
    assert env.reset(seed=0)[1]["scenario"] == "pairs/pair"
    path.write_text(path.read_text().replace("chaser", "nobody"))
    with pytest.raises(ValueError, match="blue2's bot 'nobody' is not one of"):
        SoccarEnv(scenario=str(path), team_size=2)


_KEEPER = ('[[scenario]]\nname = "keeper"\npasses = ["goal"]\nfails = ["conceded"]\n'
           'time_limit = 4\n[scenario.ball]\nposition = [0, 1000, 93.15]\n'
           '[scenario.cars.blue1]\nposition = [0, -500, 17]\nyaw = 90\n'
           '[scenario.cars.orange1]\nposition = [0, 4500, 17]\nyaw = -90\nbot = "beast"\n')


def test_a_scenarios_car_is_driven_by_the_bot_its_file_names_unless_the_env_names_one(tmp_path):
    path = tmp_path / "duel.toml"
    path.write_text(_KEEPER)
    env = SoccarEnv(scenario=str(path), attempt_start="now")
    provenance = env.provenance()
    assert provenance["scenarios"]["bots"] == {"keeper": {"orange1": "beast"}}
    assert provenance["replay"] == "seed and actions"
    env.reset(seed=0)
    play(env, IDLE, 60)
    beasts = env.sample()
    assert beasts["orange1_returned_throttle"] != 0 and beasts["orange1_bot_event"] == ""

    chosen = SoccarEnv(scenario=str(path), attempt_start="now", bots={"orange1": "chaser"})
    assert chosen.provenance()["scenarios"]["bots"] == {}
    chosen.reset(seed=0)
    play(chosen, IDLE, 60)
    assert chosen.sample()["orange1_y"] != beasts["orange1_y"]


def test_an_attempt_replays_from_the_controls_its_bots_returned(tmp_path):
    path = tmp_path / "duel.toml"
    path.write_text(_KEEPER)
    actions = np.random.default_rng(3).integers(0, 2, (240, BUTTON_COUNT), dtype=np.int8)

    def played(env):
        samples = []
        observations = [env.reset(seed=5)[0]]
        for action in actions:
            observation, _, terminated, _, _ = env.step(action)
            observations.append(observation)
            samples.append(env.sample())
            if terminated:
                break
        return np.array(observations), samples

    observations, samples = played(SoccarEnv(scenario=str(path), attempt_start="now"))
    # Another bot at orange1's wheel would play another attempt: the record replaces it.
    replaying = SoccarEnv(scenario=str(path), attempt_start="now", bots={"orange1": "chaser"})
    assert not np.array_equal(played(replaying)[0], observations)
    replaying.replay_bots_from(samples)
    replayed, replayed_samples = played(replaying)
    assert np.array_equal(replayed, observations) and replayed_samples == samples


_ATTEMPT_DIGEST = textwrap.dedent("""
    import hashlib
    import numpy as np
    from soccar_gym.env import SoccarEnv

    env = SoccarEnv(scenario="basics", scenario_order="shuffle", attempt_start="now")
    actions, digest = np.random.default_rng(7), hashlib.sha256()
    for seed in (3, 4, 15):
        digest.update(env.reset(seed=seed)[0].tobytes())
        terminated = False
        while not terminated:
            observation, reward, terminated, _, info = env.step(
                actions.integers(0, 2, 12, dtype=np.int8))
            digest.update(observation.tobytes()
                          + repr((reward, sorted(env.sample().items()))).encode())
        print(info["scenario"], info["scenario_outcome"], info["scenario_seconds"])
    print(digest.hexdigest())
""")


def test_attempts_replay_identically_in_another_process():
    runs = [subprocess.run([sys.executable, "-c", _ATTEMPT_DIGEST], capture_output=True,
                           text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": hash_seed}).stdout
            for hash_seed in ("1", "2")]
    assert runs[0] == runs[1] and len(runs[0].splitlines()) == 4
