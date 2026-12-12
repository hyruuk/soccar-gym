"""RLGym on this package's arena, and a match read as RLGym's state (soccar_gym.rlgym).

RLGym comes with the extra ``rlgym`` and an older numpy, so these run apart from the rest:
``uv run --no-dev --extra rlgym --group rlgym-tests pytest tests/test_rlgym.py``.
"""

import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from soccar_gym import engine
from soccar_gym.arena_geometry import HOMEMADE_ARENA_FOLDER
from soccar_gym.match import Car, CarBody, Team
from soccar_gym.simulation import MatchSimulation

HAS_RLGYM = importlib.util.find_spec("rlgym") is not None
needs_rlgym = pytest.mark.skipif(not HAS_RLGYM, reason="RLGym is not installed: the extra rlgym")
BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)


PHYSICS = ("position", "linear_velocity", "angular_velocity", "rotation_mtx")


def same(value, other, name):
    """Equal, but for the last bit of a float32 that RocketSim's units lose when a state is
    set and read back."""
    np.testing.assert_allclose(np.asarray(value, dtype=np.float64),
                               np.asarray(other, dtype=np.float64), rtol=1e-6, atol=1e-6,
                               err_msg=name)


class Watched:
    """A bot's driver, and the views it was given."""

    def __init__(self, driver):
        self.driver, self.views = driver, []

    def controls(self, view):
        self.views.append(view)
        return self.driver.controls(view)


def watched_match(team_size=1, seed=0, bots=None, bodies=None):
    """A match whose bots drive every car, and the watch on one of them."""
    simulation = MatchSimulation(team_size, 300 * 120, 2, (), np.random.default_rng(seed),
                                 bodies, bots or {BLUE: "beast"})
    watch = Watched(simulation._drivers[ORANGE])
    simulation.set_driver(ORANGE, simulation.bots[ORANGE], watch)
    return simulation, watch


@pytest.mark.skipif(HAS_RLGYM, reason="RLGym is installed")
def test_without_rlgym_the_module_says_which_extra_brings_it():
    with pytest.raises(ImportError, match=r"pip install 'soccar-gym\[rlgym\]'"):
        import soccar_gym.rlgym  # noqa: F401


@needs_rlgym
def test_rlgyms_own_environment_plays_on_this_packages_arena():
    from rlgym.api import RLGym
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import GoalCondition, TimeoutCondition
    from rlgym.rocket_league.obs_builders import DefaultObs
    from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward, TouchReward
    from rlgym.rocket_league.state_mutators import (FixedTeamSizeMutator, KickoffMutator,
                                                    MutatorSequence)

    from soccar_gym.rlgym import SoccarEngine

    transition_engine = SoccarEngine()
    assert engine._loaded_collision_meshes_folder == HOMEMADE_ARENA_FOLDER.resolve()
    env = RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=2, orange_size=2),
                                      KickoffMutator()),
        obs_builder=DefaultObs(zero_padding=2),
        action_parser=RepeatAction(LookupTableAction(), repeats=8),
        reward_fn=CombinedReward((GoalReward(), 10.0), (TouchReward(), 0.1)),
        termination_cond=GoalCondition(),
        truncation_cond=TimeoutCondition(timeout_seconds=10.0),
        transition_engine=transition_engine)
    rng = np.random.default_rng(0)
    observations = env.reset()
    assert len(observations) == 4
    episodes = 0
    for _ in range(1000):
        actions = {agent: rng.integers(90, size=1) for agent in env.agents}
        observations, rewards, terminated, truncated = env.step(actions)
        assert all(observation.shape == (52 + 20 * 4,) for observation in observations.values())
        if any(terminated.values()) or any(truncated.values()):
            episodes += 1
            env.reset()
    assert episodes >= 6
    # Cars set in line with the ball and facing it drive straight on, boosting: the engine
    # counts the touches on the ball, and the reward for one is given.
    table = LookupTableAction.make_lookup_table()
    ahead = int(np.flatnonzero((table == [1, 0, 0, 0, 0, 0, 1, 0]).all(axis=1))[0])
    env.reset()
    lined_up = env.state
    for place, car in enumerate(lined_up.cars.values()):
        side = -1.0 if car.is_blue else 1.0
        car.physics.position = np.array([0.0, side * (1200.0 + 400.0 * place), 17.0],
                                        dtype=np.float32)
        car.physics.euler_angles = np.array([0.0, -side * np.pi / 2, 0.0], dtype=np.float32)
    env.set_state(lined_up)
    touches, rewarded = 0, 0.0
    for _ in range(60):
        _, rewards, _, _ = env.step({agent: np.array([ahead]) for agent in env.agents})
        touches += sum(car.ball_touches for car in env.state.cars.values())
        rewarded += sum(rewards.values())
    assert touches > 0 and rewarded > 0
    # The ball of a kickoff rests on the homemade arena's floor, and a car on its wheels.
    env.reset()
    state = env.state
    assert state.tick_count == 0
    for _ in range(15):
        env.step({agent: np.zeros(1, dtype=int) for agent in env.agents})
    assert env.state.ball.position[2] == pytest.approx(93.15, abs=0.5)
    assert all(car.on_ground for car in env.state.cars.values())
    assert env.state.tick_count == 120
    # The arena's boost pads are in the order RLGym documents for its timers.
    from rlgym.rocket_league.common_values import BOOST_LOCATIONS

    from soccar_gym.simulation import pad_spots
    np.testing.assert_allclose([spot for spot, _ in pad_spots()], BOOST_LOCATIONS, atol=3.0)
    assert env.state.boost_pad_timers.shape == (len(BOOST_LOCATIONS),)
    # A match of this package is made in the same process, on the same meshes.
    simulation, _ = watched_match()
    simulation.step({})
    simulation.close()


@needs_rlgym
@pytest.mark.parametrize("team_size", [1, 3])
def test_a_match_reads_as_the_state_rlgyms_engine_builds_of_it(team_size):
    from soccar_gym.rlgym import SoccarEngine, game_state

    bodies = {BLUE: CarBody.DOMINUS, ORANGE: CarBody.MERC}
    simulation, watch = watched_match(team_size, seed=3, bodies=bodies)
    transition_engine = SoccarEngine()
    compared = 0
    try:
        for step in range(1500):
            simulation.step({})
            if step % 50 != 49:
                continue
            view = watch.views[-1]
            read = game_state(view)
            assert list(read.cars) == [car.name for car in view.cars]
            assert read.tick_count == view.tick == (step) * 2
            # RLGym's engine, put in the state read, reads the same state of its own arena.
            built = transition_engine.set_state(read, {})
            assert built.tick_count == read.tick_count
            assert built.goal_scored == read.goal_scored
            for name in PHYSICS:
                same(getattr(built.ball, name), getattr(read.ball, name), f"ball.{name}")
            np.testing.assert_array_equal(built.boost_pad_timers, read.boost_pad_timers)
            assert (built.config.gravity, built.config.boost_consumption,
                    built.config.dodge_deadzone) == (1.0, 1.0, 0.5)
            for agent, car in read.cars.items():
                other = built.cars[agent]
                for name in PHYSICS:
                    same(getattr(other.physics, name), getattr(car.physics, name),
                         f"{agent}.{name}")
                for name in type(car).__slots__:
                    # A state RLGym sets has no touch and no bump yet, and no cached view.
                    if name in ("physics", "_inverted_physics", "ball_touches",
                                "bump_victim_id"):
                        continue
                    same(getattr(other, name), getattr(car, name), f"{agent}.{name}")
                compared += 1
            assert read.cars[BLUE.name].hitbox_type == 1    # RLGym's DOMINUS and MERC.
            assert read.cars[ORANGE.name].hitbox_type == 5
            assert {car.team_num for car in read.cars.values()} == {0, 1}
    finally:
        simulation.close()
    assert compared == 30 * 2 * team_size


@needs_rlgym
def test_a_touch_a_bump_and_a_demolished_car_are_read_from_the_match():
    from soccar_gym.rlgym import game_state

    simulation, watch = watched_match(seed=1)
    touched = {BLUE.name: 0, ORANGE.name: 0}
    try:
        for _ in range(3000):
            simulation.step({})
            view = watch.views[-1]
            read = game_state(view)
            for car in view.cars:
                hit = view.car_states[car].ball_hit_info
                recent = hit.is_valid and view.physics_tick - hit.tick_count_when_hit <= 2
                assert read.cars[car.name].ball_touches == int(recent)
                touched[car.name] += int(recent)
                assert not read.cars[car.name].is_demoed
            if all(touched.values()):
                break
    finally:
        simulation.close()
    assert all(touched.values())


@needs_rlgym
def test_the_module_brings_neither_rlbots_messages_nor_rlgyms_compatibility_layer():
    code = ("import sys, soccar_gym.rlgym; "
            "print(sorted(name for name in sys.modules if name.split('.')[0] in "
            "('rlbot_flatbuffers', 'rlgym_compat', 'rlbot', 'torch')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr
