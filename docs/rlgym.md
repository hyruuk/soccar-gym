# RLGym: training on this arena, and a trained policy as a bot

[RLGym](https://rlgym.org) is what the community trains Rocket League policies with. An RLGym environment is made of parts: a state mutator sets up each episode, an observation builder turns the state into what the policy reads, an action parser turns the policy's choice into a car's controls, a reward function and two end conditions do the rest, and a transition engine steps RocketSim. soccar-gym joins it at two points:

- `soccar_gym.rlgym.SoccarEngine` is RLGym's own `RocketSimEngine` on soccar-gym's arena, so a policy is trained between the walls it will play between.
- `policy:<folder>` is a bot: the trained network with the observation builder and the action parser it was trained with, at the wheel of a car in a match, in `SoccarEnv`, in the play window or against a participant.

```sh
pip install 'soccar-gym[rlgym]'
```

The extra installs `rlgym-rocket-league`, which asks for numpy below 2: an environment with the extra has numpy 1.26, on Python 3.11 or 3.12. soccar-gym runs on it. PyTorch is not needed to play a policy, only to train one with a trainer that uses it.

## Training

```python
from rlgym.api import RLGym
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.done_conditions import GoalCondition, TimeoutCondition
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward, TouchReward
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

from soccar_gym.rlgym import SoccarEngine

env = RLGym(
    state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()),
    obs_builder=DefaultObs(zero_padding=1),
    action_parser=RepeatAction(LookupTableAction(), repeats=8),
    reward_fn=CombinedReward((GoalReward(), 10.0), (TouchReward(), 0.1)),
    termination_cond=GoalCondition(),
    truncation_cond=TimeoutCondition(timeout_seconds=30.0),
    transition_engine=SoccarEngine())
```

Everything but the engine is RLGym's, and any trainer written for RLGym takes this environment (`rlgym-ppo`, `rlgym-learn`).

RocketSim takes one folder of collision meshes for a whole process. Make the `SoccarEngine` before any other engine of RLGym: an RLGym `RocketSimEngine` made first loads RLGym's own folder, and soccar-gym's arena then cannot be loaded in that process.

`examples/train_rlgym.py` is the whole path in one file, with numpy alone: this environment, a perceptron with one hidden layer trained by an evolution strategy, and the policy saved as a bot. Three minutes of it gave a policy that, at both wheels of a match, reached and touched the ball within 5 s of the kickoff in 11 matches of 20 (in none of 20 before training), and no more than that.

```sh
python examples/train_rlgym.py --minutes 3 --folder my_policy
soccar-play --bot orange1=policy:my_policy
```

## A policy's folder

```toml
# my_policy/policy.toml
observation = "rlgym.rocket_league.obs_builders:DefaultObs"
actions = "rlgym.rocket_league.action_parsers:LookupTableAction"
tick_skip = 8
activation = "relu"
greedy = false

[observation_arguments]
zero_padding = 1
```

- `observation`, `actions`: the observation builder's class and the action parser's, as `module:Class`, each made with its `_arguments` table as keyword arguments. They can be RLGym's or your own; your own module must be importable where the match runs. `actions` is the parser of one choice, without `RepeatAction` around it, and its action space is discrete.
- `tick_skip`: the ticks between two decisions, the `repeats` of the `RepeatAction` in training.
- `activation`: `relu` or `tanh`, after every layer but the last. The last layer's outputs are the actions' logits.
- `greedy`: `true` takes the action with the highest logit; `false` draws one with the softmax probabilities, from a generator spawned from the match's seed.
- `name`, `licence`: optional; the licence is written in a match's provenance.
- `my_policy/weights.npz`: the layers, `weight_0` (outputs x inputs, as PyTorch keeps a `Linear`'s weight), `bias_0`, `weight_1`, ... in float32.

`soccar_gym.bots.policies.rlgym_policy.save_policy` writes the folder. From a PyTorch policy made of `Linear` layers:

```python
from soccar_gym.bots.policies.rlgym_policy import save_policy

linears = [module for module in policy.modules() if isinstance(module, torch.nn.Linear)]
save_policy("my_policy",
            [(layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy()) for layer in linears],
            observation="rlgym.rocket_league.obs_builders:DefaultObs", observation_arguments={"zero_padding": 1},
            actions="rlgym.rocket_league.action_parsers:LookupTableAction", tick_skip=8, activation="relu")
```

A network that is not a plain perceptron with one of the two activations (layer normalisation, recurrent layers, several heads) is not read by this format. An arguments table holds numbers, strings, truth values and lists: an argument that must be `None` is left out, and a builder whose default is not `None` then needs a subclass of yours that sets it.

A folder is resolved when the match is made: its file, its weights, its two classes and the sizes between them are checked there, and a match's provenance carries one SHA-256 of the two files. The classes a folder names are code that runs with your rights: play a folder only from someone you trust.

## What has to match between training and play

A policy plays as it was trained only where the match gives it what the environment gave it. With `SoccarEngine`, RLGym's kickoff mutator and an Octane, a test (`tests/test_rlgym_policy.py`) drives the same policy in a match and in RLGym's loop from the same kickoff, and the cars are at the same place to 0.001 uu four seconds later. What that rests on:

| | In training | In a match |
|---|---|---|
| Decisions | every `repeats` ticks, obeyed from the next tick with `SoccarEngine` (its default, `rlbot_delay=False`); one tick later with RLGym's default `rlbot_delay=True` | every `tick_skip` ticks, obeyed from the next tick. A match steps 2 ticks at a time (`ticks_per_step`): a `tick_skip` that is not a multiple of it waits for the next step |
| State | RLGym's `GameState` of the engine's arena | `soccar_gym.rlgym.game_state`: the same fields read of the match's arena. Agent ids are the cars' names, `blue1`, `orange1`... in that order |
| Boost use | `SoccarEngine`: RocketSim's 33.33 a second. RLGym's own engine: 33.3, a tick more of boost from a kickoff | RocketSim's 33.33 |
| Car body | Octane (`FixedTeamSizeMutator`), unless a mutator sets `hitbox_type` | each car has its own by default: give the policy's car `car_bodies={"orange1": "octane"}`. The play window does |
| Boost pads | the arena's order, RLGym's `BOOST_LOCATIONS`; a timer is the seconds until the pad is back | the same order and the same timers |
| Orange | the builder turns the field (`DefaultObs` does) | the same builder does |
| Kickoff | `KickoffMutator`: the game's five spots, 33.3 boost, the episode starts moving | the game's five spots, 33.33 boost, after a countdown in which the cars are held. The policy is first asked at the first step its car obeys, and its builders are reset there, at every kickoff |
| After a goal | the episode ends | the cars drive on for the pause, the ball is out of reach behind a corner wall (`goal_scored` is false, the score is in the match), then a kickoff |
| Demolitions | RocketSim brings the car back | the match brings it back after its own wait: `demo_respawn_timer` counts it down |
| Touches | `ball_touches` counts the contacts since the last state | 1 if the car touched the ball since the step before, else 0 |
| Clock | none unless a condition makes one | the match has a clock and overtime, which `game_state` does not carry |

Two smaller ones. A match's kickoff puts the cars back by setting their state, and a car keeps what RocketSim remembers of its throttle: its speed on the first tick after a kickoff differs by up to 13 uu/s from a fresh car's. And a match played in the window does not wait for a slow policy: a decision takes what the builder and the network take, 0.05 ms for `DefaultObs` and a small perceptron.

## Not covered

- Policies with continuous actions, and networks other than a perceptron.
- RLBot's `rlgym-compat`: a policy packaged as an RLBot bot runs as any bot of RLBot does, hosted (`file:<bot.toml>`), on Linux x86_64 and Windows.
- A participant's inputs: a trained policy chooses among its action parser's actions, not among the 12 digital buttons of `SoccarEnv`'s action space.
