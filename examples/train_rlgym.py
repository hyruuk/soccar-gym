"""Train a small policy with RLGym on soccar-gym's arena, and save it as a bot.

    pip install 'soccar-gym[rlgym]'
    python examples/train_rlgym.py --minutes 5 --folder my_policy
    soccar-play --bot orange1=policy:my_policy

It shows the whole path from an RLGym environment to a car in a match, in one file and with
numpy alone; it is not how to train a bot that plays well. The environment is RLGym's, on
:class:`soccar_gym.rlgym.SoccarEngine`: 1v1 kickoffs, RLGym's default observation and table of
90 actions, an action every 8 ticks. The policy is a perceptron with one hidden layer, playing
both cars. It is trained by an evolution strategy: each generation tries the policy with its
weights nudged at random, in pairs of opposite nudges that play the same kickoff, and moves
the weights toward the nudges that earned more. What it earns: its speed toward the ball, its
touches, and the ball's speed toward the other goal.

After three minutes the policy drives at the ball from a kickoff and hits it about every
other time, and not much more. A trainer that goes further (PPO with rlgym-ppo or
rlgym-learn, on PyTorch) plugs into the same environment, and its network is saved the same
way: see docs/rlgym.md.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
from rlgym.api import RLGym, RewardFunction
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.common_values import BLUE_TEAM, CAR_MAX_SPEED, ORANGE_GOAL_BACK
from rlgym.rocket_league.done_conditions import GoalCondition, TimeoutCondition
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.state_mutators import (FixedTeamSizeMutator, KickoffMutator,
                                                MutatorSequence)

from soccar_gym.bots.policies.rlgym_policy import Network, save_policy
from soccar_gym.rlgym import SoccarEngine

TICK_SKIP = 8
HIDDEN = 64
OBSERVATION_ARGUMENTS = {"zero_padding": 1}


class ChaseAndHit(RewardFunction):
    """Each step: a car's speed toward the ball, 2 for a touch, and the ball's speed toward
    the goal the car attacks, each speed as a share of a car's top speed."""

    def reset(self, agents, initial_state, shared_info) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            to_ball = state.ball.position - car.physics.position
            to_ball /= max(float(np.linalg.norm(to_ball)), 1.0)
            goal = np.array(ORANGE_GOAL_BACK, dtype=np.float32)
            if car.team_num != BLUE_TEAM:
                goal = goal * np.array([-1.0, -1.0, 1.0], dtype=np.float32)
            to_goal = goal - state.ball.position
            to_goal /= max(float(np.linalg.norm(to_goal)), 1.0)
            rewards[agent] = (float(car.physics.linear_velocity @ to_ball) / CAR_MAX_SPEED
                              + 2.0 * (car.ball_touches > 0)
                              + float(state.ball.linear_velocity @ to_goal) / CAR_MAX_SPEED)
        return rewards


def make_environment(episode_seconds: float) -> RLGym:
    return RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1),
                                      KickoffMutator()),
        obs_builder=DefaultObs(**OBSERVATION_ARGUMENTS),
        action_parser=RepeatAction(LookupTableAction(), repeats=TICK_SKIP),
        reward_fn=ChaseAndHit(),
        termination_cond=GoalCondition(),
        truncation_cond=TimeoutCondition(timeout_seconds=episode_seconds),
        transition_engine=SoccarEngine())


def layers_of(weights: np.ndarray, sizes: tuple[int, ...]) -> list:
    """The layers a flat vector of weights holds: each a weight (outputs x inputs) and a bias."""
    layers, start = [], 0
    for before, after in zip(sizes, sizes[1:], strict=False):
        weight = weights[start:start + before * after].reshape(after, before)
        start += before * after
        layers.append((weight, weights[start:start + after]))
        start += after
    return layers


def episode(env: RLGym, weights: np.ndarray, sizes: tuple[int, ...], kickoff: int):
    """One episode with every car on the policy ``weights`` make, taking its best action:
    what the cars earned between them, and how often they touched the ball."""
    network = Network(layers_of(weights, sizes), "tanh")
    random.seed(kickoff)                    # RLGym's kickoff mutator draws its spots with it.
    observations = env.reset()
    earned, touches = 0.0, 0
    while True:
        agents = list(observations)
        chosen = np.argmax(network(np.stack([observations[agent] for agent in agents])), axis=1)
        observations, rewards, terminated, truncated = env.step(
            {agent: np.array([action]) for agent, action in zip(agents, chosen, strict=True)})
        earned += sum(rewards.values())
        touches += sum(car.ball_touches > 0 for car in env.state.cars.values())
        if any(terminated.values()) or any(truncated.values()):
            return earned, touches


def train(minutes: float, folder: Path, pairs: int, sigma: float, rate: float,
          episode_seconds: float, seed: int) -> None:
    env = make_environment(episode_seconds)
    rng = np.random.default_rng(seed)
    observation_size = next(iter(env.reset().values())).size
    sizes = (observation_size, HIDDEN, len(LookupTableAction.make_lookup_table()))
    count = sum(before * after + after for before, after in zip(sizes, sizes[1:], strict=False))
    weights = (rng.normal(size=count) * 0.1).astype(np.float32)
    momentum = np.zeros(count, dtype=np.float32)
    started, generation = time.perf_counter(), 0
    while time.perf_counter() - started < minutes * 60:
        nudges = rng.normal(size=(pairs, count)).astype(np.float32)
        earned = np.empty(2 * pairs)
        touches = 0
        for pair in range(pairs):
            kickoff = int(rng.integers(1 << 30))
            for side, sign in enumerate((1.0, -1.0)):
                earned[2 * pair + side], touched = episode(
                    env, weights + sign * sigma * nudges[pair], sizes, kickoff)
                touches += touched
        # A nudge weighs by how much more it earned than its opposite, on the same kickoff.
        gained = earned[0::2] - earned[1::2]
        step = (gained / (gained.std() + 1e-8)) @ nudges / pairs
        momentum = 0.9 * momentum + rate * step.astype(np.float32)
        weights = weights + momentum
        generation += 1
        print(f"generation {generation}: earned {earned.mean():.1f} an episode, "
              f"{touches / (2 * pairs):.2f} touches an episode, "
              f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)
    policy = save_policy(
        folder, layers_of(weights, sizes), tick_skip=TICK_SKIP, activation="tanh", greedy=True,
        observation="rlgym.rocket_league.obs_builders:DefaultObs",
        observation_arguments=OBSERVATION_ARGUMENTS,
        actions="rlgym.rocket_league.action_parsers:LookupTableAction",
        name="soccar-gym's RLGym example")
    print(f"saved in {policy.folder}: soccar-play --bot orange1=policy:{policy.folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--minutes", type=float, default=5.0, help="how long to train")
    parser.add_argument("--folder", type=Path, default=Path("rlgym_policy"),
                        help="where the policy is saved")
    parser.add_argument("--pairs", type=int, default=32,
                        help="pairs of tries a generation")
    parser.add_argument("--sigma", type=float, default=0.05, help="how far a try is nudged")
    parser.add_argument("--rate", type=float, default=0.01, help="how far a generation moves")
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    train(arguments.minutes, arguments.folder, arguments.pairs, arguments.sigma, arguments.rate,
          arguments.episode_seconds, arguments.seed)


if __name__ == "__main__":
    main()
