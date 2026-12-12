"""A policy trained with RLGym as a bot (soccar_gym.bots.policies.rlgym_policy).

The tests that play one need RLGym: ``uv run --no-dev --extra rlgym --group rlgym-tests
pytest tests/test_rlgym.py tests/test_rlgym_policy.py``.
"""

import importlib.util

import numpy as np
import pytest

from soccar_gym.bots.policies import rlgym_policy
from soccar_gym.bots.policies.rlgym_policy import Network, read_policy, save_policy
from soccar_gym.bots.registry import resolve
from soccar_gym.env import SoccarEnv
from soccar_gym.lan.match_log import snapshot_digest
from soccar_gym.match import Car, Phase, Team
from soccar_gym.simulation import MatchSimulation

HAS_RLGYM = importlib.util.find_spec("rlgym") is not None
needs_rlgym = pytest.mark.skipif(not HAS_RLGYM, reason="RLGym is not installed: the extra rlgym")
BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
OBSERVATION = "rlgym.rocket_league.obs_builders:DefaultObs"
ACTIONS = "rlgym.rocket_league.action_parsers:LookupTableAction"
#: What RLGym's default builder gives of a 1v1, and its table's actions.
INPUTS, OUTPUTS = 52 + 20 * 2, 90
#: In RLGym's table of actions: throttle and boost straight ahead.
AHEAD = 18


def layers(rng, *sizes):
    return [(rng.normal(size=(after, before)).astype(np.float32) / np.sqrt(before),
             rng.normal(size=after).astype(np.float32) * 0.1)
            for before, after in zip(sizes, sizes[1:], strict=False)]


def one_action(action):
    """A network that chooses ``action`` whatever it reads."""
    bias = np.zeros(OUTPUTS, dtype=np.float32)
    bias[action] = 5.0
    return [(np.zeros((OUTPUTS, INPUTS), dtype=np.float32), bias)]


def saved(folder, network=None, **changes):
    settings = dict(observation=OBSERVATION, actions=ACTIONS, tick_skip=8,
                    observation_arguments={"zero_padding": 1})
    settings.update(changes)
    return save_policy(folder, network or one_action(AHEAD), **settings)


def test_a_policys_folder_is_written_and_read_back(tmp_path):
    rng = np.random.default_rng(0)
    network = layers(rng, 7, 16, 16, 5)
    policy = save_policy(tmp_path / "agent", network, observation="my.module:Obs",
                         actions="my.module:Actions", tick_skip=6, activation="tanh",
                         greedy=True, observation_arguments={"zero_padding": 2, "scale": 0.5},
                         actions_arguments={"bins": [1, 2, 3], "label": 'a "b"'},
                         name="toy", licence="MIT")
    assert policy == read_policy(tmp_path / "agent")
    assert (policy.observation, policy.actions) == ("my.module:Obs", "my.module:Actions")
    assert (policy.tick_skip, policy.activation, policy.greedy) == (6, "tanh", True)
    assert policy.observation_arguments == {"zero_padding": 2, "scale": 0.5}
    assert policy.actions_arguments == {"bins": [1, 2, 3], "label": 'a "b"'}
    assert (policy.name, policy.licence) == ("toy", "MIT")
    read = rlgym_policy.read_network(policy)
    assert (read.inputs, read.outputs) == (7, 5)
    inputs = rng.normal(size=(4, 7)).astype(np.float32)
    values = inputs
    for index, (weight, bias) in enumerate(network):
        values = values @ weight.T + bias
        if index < 2:
            values = np.tanh(values)
    np.testing.assert_allclose(read(inputs), values, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(read(inputs[0]), values[0], rtol=1e-5, atol=1e-6)
    relu = Network(network, "relu")(inputs)
    by_hand = np.maximum(np.maximum(inputs @ network[0][0].T + network[0][1], 0)
                         @ network[1][0].T + network[1][1], 0) @ network[2][0].T + network[2][1]
    np.testing.assert_allclose(relu, by_hand, rtol=1e-5, atol=1e-6)
    # Its digest is of its two files: other weights, another policy.
    digest = rlgym_policy.policy_digest(policy)
    plain = save_policy(tmp_path / "plain", network, observation="a:B", actions="c:D",
                        tick_skip=8)
    assert (plain.name, plain.licence, plain.greedy) == ("plain", "not stated", False)
    assert plain.activation == "relu" and plain.observation_arguments == {}
    assert rlgym_policy.policy_digest(plain) != digest
    assert rlgym_policy.policy_digest(read_policy(tmp_path / "agent")) == digest


def test_a_folder_that_is_not_a_policys_is_refused_with_what_is_wrong(tmp_path):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="policy.toml: not a policy's file"):
        read_policy(tmp_path)
    with pytest.raises(ValueError, match="do not follow a layer of 16 outputs"):
        save_policy(tmp_path, layers(rng, 7, 16) + layers(rng, 8, 5), observation="a:B",
                    actions="c:D", tick_skip=8)
    with pytest.raises(ValueError, match="activation 'gelu': one of"):
        save_policy(tmp_path, layers(rng, 7, 5), observation="a:B", actions="c:D", tick_skip=8,
                    activation="gelu")
    with pytest.raises(ValueError, match="tick_skip 0: a whole number of ticks, 1 or more"):
        save_policy(tmp_path, layers(rng, 7, 5), observation="a:B", actions="c:D", tick_skip=0)
    with pytest.raises(ValueError, match="holds numbers, strings, truth values and lists"):
        save_policy(tmp_path, layers(rng, 7, 5), observation="a:B", actions="c:D", tick_skip=8,
                    observation_arguments={"zero_padding": None})
    assert not (tmp_path / "policy.toml").exists()
    policy = save_policy(tmp_path, layers(rng, 7, 5), observation="a:B", actions="c:D",
                         tick_skip=8)
    file = tmp_path / "policy.toml"
    written = file.read_text()
    for changed, message in (
            (written + "speed = 3\n", r"it has \['speed'\], and a policy's file has"),
            (written.replace('"a:B"', '"a.B"'), "observation is a class as module:Class"),
            (written.replace("tick_skip = 8", "tick_skip = 2.5"), "tick_skip 2.5: a whole"),
            (written.replace("greedy = false", 'greedy = "no"'), "greedy is true or false"),
            (written.replace('"relu"', '"gelu"'), "activation is one of"),
            (written + "[observation_arguments\n", "not a policy's file")):
        file.write_text(changed)
        with pytest.raises(ValueError, match=message):
            read_policy(tmp_path)
    file.write_text(written)
    np.savez(tmp_path / "weights.npz", weight_0=np.zeros((5, 7), np.float32))
    with pytest.raises(ValueError, match=r"it holds \['weight_0'\], not weight_0, bias_0"):
        rlgym_policy.read_network(policy)
    (tmp_path / "weights.npz").unlink()
    with pytest.raises(ValueError, match="no weights.npz beside its policy.toml"):
        read_policy(tmp_path)


@pytest.mark.skipif(HAS_RLGYM, reason="RLGym is installed")
def test_without_rlgym_a_policy_is_refused_when_the_match_is_made(tmp_path):
    saved(tmp_path)
    with pytest.raises(ValueError, match=r"pip install 'soccar-gym\[rlgym\]'"):
        resolve(f"policy:{tmp_path}")
    with pytest.raises(ValueError, match=r"pip install 'soccar-gym\[rlgym\]'"):
        SoccarEnv(bots={"orange1": f"policy:{tmp_path}"})


class Seen:
    """The match ticks at which builders made in a test were asked, and reset."""

    built: list = []
    reset: list = []


if HAS_RLGYM:
    from rlgym.rocket_league.obs_builders import DefaultObs

    class WatchedObs(DefaultObs):
        """RLGym's default builder, which notes when it is asked."""

        def reset(self, agents, initial_state, shared_info):
            Seen.reset.append(initial_state.tick_count)
            super().reset(agents, initial_state, shared_info)

        def build_obs(self, agents, state, shared_info):
            Seen.built.append(state.tick_count)
            assert agents == ["orange1"] and list(state.cars) == ["blue1", "orange1"]
            return super().build_obs(agents, state, shared_info)


class Noted:
    """A driver, and what it answered at each tick."""

    def __init__(self, driver):
        self.driver, self.answers = driver, {}

    def controls(self, view):
        answer = self.driver.controls(view)
        self.answers[view.tick] = (answer, view.match.phase, view.takes_controls[ORANGE])
        return answer


@needs_rlgym
@pytest.mark.parametrize("tick_skip, apart", [(8, 8), (5, 6), (2, 2)])
def test_a_policy_decides_at_its_pace_from_each_kickoff_and_its_car_holds_the_decision(
        tmp_path, tick_skip, apart):
    Seen.built, Seen.reset = [], []
    saved(tmp_path, tick_skip=tick_skip, observation=f"{__name__}:WatchedObs", greedy=True)
    bot = resolve(f"policy:{tmp_path}")
    assert (bot.kind, bot.id, bot.version, bot.deterministic, bot.licence) == (
        "policy", str(tmp_path.resolve()), None, True, "not stated")
    assert bot.sha256 == rlgym_policy.policy_digest(read_policy(tmp_path))
    assert bot.spec == f"policy:{tmp_path.resolve()}" and resolve(bot.spec) == bot
    simulation = MatchSimulation(1, 300 * 120, 2, (), np.random.default_rng(2), None,
                                 {ORANGE: f"policy:{tmp_path}", BLUE: "beast"})
    noted = Noted(simulation._drivers[ORANGE])
    simulation.set_driver(ORANGE, simulation.bots[ORANGE], noted)
    try:
        while simulation.snapshot().match.score[Team.BLUE] < 2 and len(noted.answers) < 9000:
            simulation.step({})
    finally:
        simulation.close()
    assert simulation.snapshot().match.score[Team.BLUE] == 2
    held = [tick for tick, (_, _, takes) in noted.answers.items() if not takes]
    assert held and all(noted.answers[tick][1] is Phase.COUNTDOWN for tick in held)
    assert not set(Seen.built) & set(held)
    # Straight ahead with boost, from the first step it is obeyed, held between decisions.
    for tick, (answer, _, takes) in noted.answers.items():
        assert (answer.throttle, answer.steer, answer.boost, answer.jump) == (
            (1.0, 0.0, True, False) if takes else (0.0, 0.0, False, False))
    # A kickoff resets the builders, and a decision is made at the first step obeyed.
    kickoffs = [tick for tick in noted.answers
                if noted.answers[tick][2] and not noted.answers.get(tick - 2, (0, 0, False))[2]]
    assert Seen.reset == kickoffs and len(kickoffs) == 2
    gaps = {after - before for before, after in zip(Seen.built, Seen.built[1:], strict=False)
            if after not in kickoffs}
    assert gaps == {apart}
    assert set(kickoffs) <= set(Seen.built)


@needs_rlgym
def test_a_match_against_a_policy_that_draws_is_the_same_again_from_its_seed(tmp_path):
    saved(tmp_path, layers(np.random.default_rng(4), INPUTS, 32, OUTPUTS), activation="tanh")

    def played(seed):
        env = SoccarEnv(bots={"orange1": f"policy:{tmp_path}"},
                        car_bodies={"orange1": "octane"})
        env.reset(seed=seed)
        digests = []
        for _ in range(400):
            env.step(np.zeros(env.action_space.shape, dtype=np.int8))
            digests.append(snapshot_digest(env._snapshot))
        details = env.provenance()
        env.close()
        return digests, details

    first, details = played(5)
    assert first == played(5)[0] and first != played(6)[0]
    assert details["bots"]["orange1"] == f"policy:{tmp_path.resolve()}"
    assert details["replay"] == "seed and actions"
    read = details["bot_details"]["orange1"]
    assert (read["kind"], read["deterministic"]) == ("policy", True)
    assert read["sha256"] == rlgym_policy.policy_digest(read_policy(tmp_path))


@needs_rlgym
def test_a_policy_that_does_not_fit_its_builders_is_refused_when_the_match_is_made(tmp_path):
    rng = np.random.default_rng(0)
    saved(tmp_path / "inputs", layers(rng, 10, OUTPUTS))
    with pytest.raises(ValueError, match="builder gives 92 numbers, and its network reads 10"):
        resolve(f"policy:{tmp_path / 'inputs'}")
    saved(tmp_path / "outputs", layers(rng, INPUTS, 12))
    with pytest.raises(ValueError, match=r"actions are \('discrete', 90\), and its network "
                                         r"chooses among 12"):
        SoccarEnv(bots={"orange1": f"policy:{tmp_path / 'outputs'}"})
    saved(tmp_path / "missing", observation="rlgym.rocket_league.obs_builders:NoSuchObs")
    with pytest.raises(ValueError, match="its observation builder, .*NoSuchObs with the "
                                         "arguments .* cannot be made"):
        resolve(f"policy:{tmp_path / 'missing'}")
    saved(tmp_path / "arguments", actions_arguments={"bins": 3})
    with pytest.raises(ValueError, match="its action parser, .* cannot be made"):
        resolve(f"policy:{tmp_path / 'arguments'}")
    with pytest.raises(ValueError, match="it takes no option"):
        resolve(f"policy:{tmp_path / 'inputs'}?skill=3")


@needs_rlgym
@pytest.mark.parametrize("seed", [3, 5, 7])
def test_a_policy_drives_in_a_match_as_in_rlgyms_own_loop_from_the_same_kickoff(tmp_path, seed):
    """What training and play must agree on, all at once: what the builders read, when a
    decision is made and for how long it is obeyed, and the physics."""
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.obs_builders import DefaultObs

    from soccar_gym.match import CarBody
    from soccar_gym.rlgym import SoccarEngine, game_state

    policy = saved(tmp_path, layers(np.random.default_rng(seed), INPUTS, 32, OUTPUTS),
                   activation="tanh", greedy=True)
    network = rlgym_policy.read_network(policy)
    simulation = MatchSimulation(1, 300 * 120, 2, (), np.random.default_rng(seed),
                                 dict.fromkeys((BLUE, ORANGE), CarBody.OCTANE),
                                 dict.fromkeys((BLUE, ORANGE), f"policy:{tmp_path}"))
    noted = Noted(simulation._drivers[ORANGE])
    views = []
    noted.controls = lambda view: (views.append(view), noted.driver.controls(view))[1]
    simulation.set_driver(ORANGE, simulation.bots[ORANGE], noted)
    try:
        for _ in range(450):
            simulation.step({})
    finally:
        simulation.close()
    views = views[next(index for index, view in enumerate(views)
                       if view.takes_controls[ORANGE]):]
    # RLGym's loop, on its engine put in the state the match's kickoff started from.
    transition_engine = SoccarEngine()
    builder = DefaultObs(**policy.observation_arguments)
    parser = RepeatAction(LookupTableAction(), repeats=policy.tick_skip)
    state = transition_engine.set_state(game_state(views[0]), {})
    agents = list(state.cars)
    builder.reset(agents, state, {})
    moved = 0.0
    for decision in range(1, 31):
        observations = builder.build_obs(agents, state, {})
        actions = {agent: np.array([int(np.argmax(network(observations[agent])))])
                   for agent in agents}
        state = transition_engine.step(parser.parse_actions(actions, state, {}), {})
        view = views[decision * policy.tick_skip // 2]
        for car in (BLUE, ORANGE):
            there = view.car_states[car].pos.as_numpy()
            np.testing.assert_allclose(state.cars[car.name].physics.position, there, atol=1e-3)
            moved = max(moved, float(np.linalg.norm(
                there - views[0].car_states[car].pos.as_numpy())))
    assert moved > 300.0
