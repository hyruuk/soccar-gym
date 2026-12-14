"""Kilobyte run inside the match: its network read without torch, its actions, its skills and
its timing; and, where its weights are on the computer, that it decides as the program of
RLBot's pack did in recorded matches."""

import dataclasses
import io
import pickle
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from soccar_gym.bots import store
from soccar_gym.bots.policies import kilobyte as kb
from soccar_gym.bots.policies.network import Perceptron, WeightsError, read_layers
from soccar_gym.bots.policies.sampling import Sampling, action_probabilities, draw
from soccar_gym.bots.recorded import RecordedDriver
from soccar_gym.bots.registry import default_spec, resolve
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.env import STAIRCASE_LEVELS, SoccarEnv, staircase_level_after
from soccar_gym.lan.match_log import snapshot_digest
from soccar_gym.match import Car, CarBody, Phase, Team
from soccar_gym.simulation import TICKS_PER_SECOND, MatchSimulation, pad_spots

BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
#: Where this computer keeps fetched bots, read before a test's own store takes its place.
REAL_STORE = store.store_path()
WEIGHTS = store.find_kilobyte_weights(REAL_STORE)
needs_weights = pytest.mark.skipif(
    WEIGHTS is None, reason="Kilobyte's weights are not on this computer: soccar-bots fetch "
                            "kilobyte")
RECORDED = Path(__file__).with_name("kilobyte_original.npz")
FORWARD = (1, 0, 0, 0, 0, 0, 0, 0)


# The network


def saved_model(path, layers, extra=None):
    """A file as LibTorch saves a Sequential of ``layers``, each a (weight, bias) pair or None
    for an activation: written with stand-ins for the names its pickle uses."""
    modules = {name: types.ModuleType(name) for name in ("__torch__", "torch", "torch._utils")}

    class Module:
        pass

    class FloatStorage:
        pass

    def _rebuild_tensor_v2(*arguments):
        raise AssertionError("only its name is written")

    Module.__module__, Module.__qualname__ = "__torch__", "Module"
    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    modules["__torch__"].Module = Module
    modules["torch"].FloatStorage = FloatStorage
    modules["torch._utils"]._rebuild_tensor_v2 = _rebuild_tensor_v2
    flat = np.concatenate([array.ravel() for layer in layers if layer for array in layer])
    marker = object()

    class Tensor:
        def __init__(self, offset, shape):
            self.offset, self.shape = offset, shape

        def __reduce__(self):
            return _rebuild_tensor_v2, (marker, self.offset, self.shape, (1,), False, {})

    class Pickler(pickle.Pickler):
        def persistent_id(self, thing):
            if thing is marker:
                return ("storage", FloatStorage, "0", "cpu", flat.size)
            return None

    root, offset = Module(), 0
    for place, layer in enumerate(layers):
        module = Module()
        if layer:
            for name, array in zip(("weight", "bias"), layer, strict=True):
                setattr(module, name, Tensor(offset, array.shape))
                offset += array.size
        setattr(root, str(place), module)
    if extra is not None:
        root.extra = extra
    saved, buffer = dict(sys.modules), io.BytesIO()
    sys.modules.update(modules)
    try:
        Pickler(buffer, protocol=2).dump(root)
    finally:
        for name in modules:
            sys.modules.pop(name)
        sys.modules.update({name: saved[name] for name in modules if name in saved})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", buffer.getvalue())
        archive.writestr("archive/data/0", flat.astype("<f4").tobytes())
    return path


def test_a_model_libtorch_saved_is_read_with_numpy_and_gives_what_its_layers_say(tmp_path):
    rng = np.random.default_rng(0)
    first = (rng.normal(size=(5, 3)).astype(np.float32), rng.normal(size=5).astype(np.float32))
    norm = (rng.normal(size=5).astype(np.float32), rng.normal(size=5).astype(np.float32))
    last = (rng.normal(size=(2, 5)).astype(np.float32), rng.normal(size=2).astype(np.float32))
    layers = read_layers(saved_model(tmp_path / "MODEL.lt", [first, norm, None, last]))
    assert [weight.shape for weight, _ in layers] == [(5, 3), (5,), (2, 5)]
    assert all(np.array_equal(read, written) for layer, wrote in zip(layers, (first, norm, last))
               for read, written in zip(layer, wrote))
    network = Perceptron(layers)
    assert (network.inputs, network.outputs) == (3, 2)
    inputs = rng.normal(size=(4, 3)).astype(np.float32)
    hidden = inputs @ first[0].T + first[1]
    hidden = (hidden - hidden.mean(axis=1, keepdims=True)) / np.sqrt(
        hidden.var(axis=1, keepdims=True) + 1e-5)
    hidden = np.maximum(hidden * norm[0] + norm[1], 0)
    assert np.allclose(network(inputs), hidden @ last[0].T + last[1], atol=1e-5)


def test_a_file_that_names_anything_but_a_models_parts_is_refused_unread(tmp_path):
    layer = (np.ones((2, 2), np.float32), np.ones(2, np.float32))
    with pytest.raises(WeightsError, match=r"names \w+\.print, which a saved model does not"):
        read_layers(saved_model(tmp_path / "BAD.lt", [layer], extra=print))
    (tmp_path / "NOT.lt").write_bytes(b"not a zip")
    with pytest.raises(WeightsError, match="not a model saved by LibTorch"):
        read_layers(tmp_path / "NOT.lt")
    with pytest.raises(WeightsError, match="do not chain"):
        Perceptron([layer, (np.ones((2, 3), np.float32), np.ones(2, np.float32))])


# Drawing an action


def test_an_action_is_drawn_among_the_candidates_a_sampling_leaves():
    logits = np.log(np.array([0.5, 0.25, 0.125, 0.0625, 0.0625], dtype=np.float32))
    legal = np.array([True, True, True, True, False])
    plain = action_probabilities(logits, legal, Sampling())
    assert plain[4] == 0 and np.allclose(plain[:4] / plain[0], [1, 0.5, 0.25, 0.125])
    assert np.count_nonzero(action_probabilities(logits, legal, Sampling(top_k=2))) == 2
    assert np.count_nonzero(action_probabilities(
        logits, legal, Sampling(min_relative_probability=0.3))) == 2
    shared = action_probabilities(logits, legal, Sampling(2.0, 3, 0.0, 0.6))
    assert np.allclose(shared[0], 0.6) and np.allclose(shared.sum(), 1) and shared[3] == 0
    # Flatter than the policy's own 2 to 1, by the temperature.
    assert np.allclose(shared[1] / shared[2], np.sqrt(2), atol=1e-4)
    alone = action_probabilities(logits, legal, Sampling(1.0, 1, 0.0, 0.6))
    assert alone.tolist() == [1, 0, 0, 0, 0]
    # The best action is the best legal one.
    assert np.argmax(action_probabilities(logits, np.arange(5) >= 2,
                                          Sampling(1.0, 1, 0.0, 1.0))) == 2
    with pytest.raises(ValueError, match="no action is legal"):
        action_probabilities(logits, np.zeros(5, bool), Sampling())
    rng = np.random.default_rng(0)
    drawn = np.bincount([draw(shared, rng) for _ in range(4000)], minlength=5)
    assert drawn[3] == drawn[4] == 0 and abs(drawn[0] / 4000 - 0.6) < 0.03


# Its actions and its skills


def test_kilobyte_chooses_among_ninety_actions_and_a_car_can_take_some():
    assert kb.ACTIONS.shape == (90, 8) and len({tuple(row) for row in kb.ACTIONS}) == 90
    ground = kb.ACTIONS[:24]
    assert not ground[:, 5].any() and (ground[:, 1] == ground[:, 3]).all()
    assert (ground[ground[:, 6] == 1, 0] == 1).all()   # It boosts only at full throttle.

    def car(**changes):
        fields = dict(team=Team.BLUE, position=np.zeros(3, np.float32),
                      forward=np.zeros(3, np.float32), right=np.zeros(3, np.float32),
                      up=np.zeros(3, np.float32), velocity=np.zeros(3, np.float32),
                      spin=np.zeros(3, np.float32), boost=33.0, on_ground=True,
                      has_flip_or_jump=True, demolished=False, has_jumped=False,
                      supersonic=False, turtled=False)
        return kb._CarView(**{**fields, **changes})

    jumps, boosts = kb.ACTIONS[:, 5] == 1, kb.ACTIONS[:, 6] == 1
    on_wheels = kb.action_mask(car())
    assert on_wheels[:24].all() and (on_wheels[24:] == jumps[24:]).all()
    assert not (kb.action_mask(car(boost=0.0)) & boosts & ~jumps).any()
    flying = kb.action_mask(car(on_ground=False, has_flip_or_jump=False))
    assert not (flying & jumps).any() and not flying[24] and flying[25:][~jumps[25:]].all()
    assert (kb.action_mask(car(on_ground=False, has_flip_or_jump=False, turtled=True))
            & jumps).sum() == jumps.sum()


def test_each_skill_has_its_sampling_and_its_pace_and_kickoffs_are_played_tighter():
    best = kb.skill_settings(22, 1)
    assert best.best_only and best.decision_ticks == 8 and best.sampling.top_k == 1
    assert kb.skill_settings(1, 1) == kb.SkillSettings(
        Sampling(2.5, 13, 0.0124999993, 0.114999995), 40)
    assert kb.skill_settings(21, 3).decision_ticks == 11
    paces = [kb.skill_settings(skill, 2).decision_ticks for skill in range(1, 23)]
    assert paces == sorted(paces, reverse=True)
    gold = kb.kickoff_settings(kb.skill_settings(8, 1), 8)
    assert (gold.decision_ticks, gold.sampling) == (10, Sampling(1.3, 4, 0.12, 0.6))
    champion = kb.kickoff_settings(kb.skill_settings(17, 1), 17)
    assert (champion.decision_ticks, champion.sampling.best_action_probability) == (8, 0.7)
    for wrong in (0, 23, 7.0, True):
        with pytest.raises(ValueError, match="whole number from 1 to 22"):
            kb.skill_settings(wrong, 1)


# Its timing, with a policy that always wants the same action


class OneAction:
    """A policy whose best action is always ``action``; it keeps what it was asked."""

    inputs, outputs = kb.OBSERVATION_SIZE, len(kb.ACTIONS)

    def __init__(self, action=FORWARD):
        self.best = int(np.flatnonzero((kb.ACTIONS == action).all(axis=1))[0])
        self.asked = []

    def __call__(self, inputs):
        self.asked.append(np.array(inputs[0]))
        logits = np.zeros((1, self.outputs), dtype=np.float32)
        logits[0, self.best] = 5.0
        return logits


def stub_match(skill, policy, seed=0, team_size=1):
    simulation = MatchSimulation(team_size, 300 * TICKS_PER_SECOND, 2, (),
                                 np.random.default_rng(seed))
    simulation.set_driver(ORANGE, "kilobyte", kb.KilobyteDriver(
        ORANGE, simulation.cars, skill, policy, np.random.default_rng(seed), pad_spots()))
    return simulation


def test_kilobyte_decides_every_eight_ticks_and_its_car_obeys_seven_ticks_later():
    policy = OneAction()
    simulation = stub_match(22, policy)
    returned = []
    for _ in range(100):
        simulation.step({})
        returned.append(simulation.returned_controls[ORANGE])
    # Decided at tick 0, obeyed from the first step at or after tick 7: the fifth.
    assert returned[:4] == [NO_CONTROLS] * 4
    assert set(returned[4:]) == {Controls(throttle=1.0)}
    assert len(policy.asked) == 25                      # 200 ticks, one decision in 8.
    # What it read at tick 8: the action it obeys by then, among the rest.
    assert policy.asked[0][9:17].tolist() == [0] * 8
    assert policy.asked[1][9:17].tolist() == list(FORWARD)


def test_what_kilobyte_reads_is_233_numbers_with_the_field_turned_for_orange():
    policy = OneAction()
    simulation = stub_match(22, policy, seed=3)
    for _ in range(40):
        simulation.step({})
    snapshot = simulation.snapshot()
    read = policy.asked[0]
    assert read.shape == (233,) and read.dtype == np.float32
    assert read[:2].tolist() == [0, 0] and 0.01 < read[2] < 0.03   # The ball, at the centre.
    assert read[17:51].tolist() == [1] * 34                        # Every pad is there.
    assert read[51:53].tolist() == [0, pytest.approx(1 / 3)]       # No teammate, an opponent.
    orange, blue = snapshot.car(ORANGE), snapshot.car(BLUE)
    # Its own car, seen from its own half: a kickoff spot's y is negative for both teams.
    assert read[53:56] == pytest.approx(
        [-orange.position[0] / 5000, -orange.position[1] / 5000, orange.position[2] / 5000],
        abs=1e-4)
    assert read[54] < 0 and read[53 + 24] == pytest.approx(orange.boost / 100, abs=1e-4)
    assert read[53 + 25:53 + 30].tolist() == [1, 1, 0, 0, 1]
    assert read[83:143].tolist() == [0] * 60                       # The two teammates' slots.
    slots = read[143:].reshape(3, 30)
    filled = [slot for slot in slots if slot.any()]
    assert len(filled) == 1
    assert filled[0][:3] == pytest.approx(
        [-blue.position[0] / 5000, -blue.position[1] / 5000, blue.position[2] / 5000], abs=1e-4)
    # Over the decisions, the opponent is put in each of the three slots.
    places = {int(np.flatnonzero(asked[143:].reshape(3, 30).any(axis=1))[0])
              for asked in policy.asked}
    assert places == {0, 1, 2}


def test_below_skill_seven_the_nearest_car_drives_its_kickoff_without_the_policy():
    policy = OneAction()
    simulation = stub_match(3, policy)
    for _ in range(190):                                # The countdown, and ten steps more.
        simulation.step({})
        assert simulation.returned_controls[ORANGE].throttle == 1.0
    assert policy.asked == []
    assert simulation.snapshot().match.phase is Phase.KICKOFF
    while simulation.snapshot().match.phase is Phase.KICKOFF:
        simulation.step({})
    for _ in range(10):
        simulation.step({})
    assert policy.asked                                 # The ball was touched: the policy plays.
    # From skill 7 on the policy plays the kickoff too, at a kickoff's pace: 10 ticks in Gold.
    policy = OneAction()
    simulation = stub_match(8, policy)
    for _ in range(100):
        simulation.step({})
    assert len(policy.asked) == 20


def test_kilobyte_draws_from_its_own_generator_and_the_same_seed_gives_the_same_match():
    def played(seed):
        simulation = stub_match(12, OneAction(), seed)
        controls = []
        for _ in range(400):
            simulation.step({})
            controls.append(simulation.returned_controls[ORANGE])
        return controls

    assert played(1) == played(1)
    assert played(1) != played(2)
    assert len(set(played(1))) > 3                      # At skill 12 it strays from the best.


# With its weights


def test_without_its_weights_kilobyte_says_how_to_get_them():
    assert default_spec() == "chaser"
    with pytest.raises(ValueError, match="soccar-bots fetch kilobyte downloads them"):
        resolve("kilobyte?skill=7")
    for spec, said in (("kilobyte?skill=0", "whole number from 1 to 22, not '0'"),
                       ("kilobyte?skill=high", "not 'high'"),
                       ("kilobyte?rank=7", r"takes the options \['skill'\], not \['rank'\]")):
        with pytest.raises(ValueError, match=said):
            resolve(spec)


def test_weight_files_are_taken_only_when_they_are_the_pinned_ones(tmp_path):
    folder = store.kilobyte_weights_path(tmp_path)
    folder.mkdir(parents=True)
    for name in kb.WEIGHT_FILES:
        (folder / name).write_bytes(b"other weights")
    assert store.find_kilobyte_weights(tmp_path) is None
    with pytest.raises(ValueError, match="is not the file of"):
        kb.weights_digest(folder)
    with pytest.raises(store.StoreError, match="not one of Kilobyte's weight files"):
        store.fetch_kilobyte(tmp_path, [folder / "POLICY.lt"], report=lambda line: None)


@needs_weights
def test_fetched_from_copies_the_weights_make_kilobyte_a_bot_and_the_windows_default(tmp_path):
    lines = []
    folder = store.fetch_kilobyte(tmp_path / "bots", [WEIGHTS / name for name in kb.WEIGHT_FILES],
                                  report=lines.append)
    assert folder == store.find_kilobyte_weights(tmp_path / "bots")
    assert len(lines) == 2 and all(line.startswith("copying") for line in lines)
    store.fetch_kilobyte(tmp_path / "bots", report=lines.append)   # Nothing to download.
    assert lines[2:] == ["SHARED_HEAD.lt is there already", "POLICY.lt is there already"]
    assert default_spec() == "kilobyte?skill=7"
    bot = resolve("kilobyte")
    assert (bot.spec, bot.kind, bot.licence, bot.deterministic) == (
        "kilobyte?skill=22", "builtin", "MIT", True)
    assert bot.sha256 == kb.weights_digest(folder) and bot.hosted is None
    network = kb.network(folder)
    assert (network.inputs, network.outputs) == (233, 90)


@needs_weights
def test_a_match_against_kilobyte_is_the_same_again_from_its_seed(monkeypatch):
    monkeypatch.setenv(store.STORE_VARIABLE, str(REAL_STORE))

    def played(seed):
        env = SoccarEnv(bots={"orange1": "kilobyte?skill=9"}, car_bodies={"orange1": "octane"})
        env.reset(seed=seed)
        digests = []
        for _ in range(500):
            env.step(np.zeros(env.action_space.shape, dtype=np.int8))
            digests.append(snapshot_digest(env._snapshot))
        details = env.provenance()
        env.close()
        return digests, details

    first, details = played(5)
    assert first == played(5)[0] and first != played(6)[0]
    assert details["bots"]["orange1"] == "kilobyte?skill=9"
    assert details["replay"] == "seed and actions"
    assert details["bot_details"]["orange1"]["options"] == {"skill": "9"}


class Follower(kb.KilobyteDriver):
    """Kilobyte beside a recording of the program's controls: at each decision it keeps the
    actions it could take, one for each slot the opponent can be read in, and when the
    program's car obeys that decision it says whether the program took one of them. It then
    goes on from what the program did."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.candidates: set = set()
        self.theirs = np.zeros(8, dtype=np.float32)
        self.applied = self.among = self.off_beat = self.scripted = self.script_off = 0

    def _decide(self, view, cars, ball_position, ball_velocity, settings):
        self._obeyed = self.theirs
        chosen = set()
        for slot in range(3):
            order = [1, 2]
            order.insert(slot, 0)
            numbers = kb.observation(
                self._index, cars, ball_position, ball_velocity, kb._vector(view.ball.ang_vel),
                kb._pads(view, self._pad_order), self._obeyed, (0, 1), order)
            probabilities = action_probabilities(
                self._policy(numbers[None])[0], kb.action_mask(cars[self._index]),
                settings.sampling)
            chosen |= ({int(np.argmax(probabilities))} if settings.best_only
                       else set(np.flatnonzero(probabilities > 0).tolist()))
        self.candidates = {tuple(kb.ACTIONS[action].tolist()) for action in chosen}
        return kb.ACTIONS[min(chosen)]

    def follow(self, view, theirs):
        before, pending, candidates = self.theirs, self._apply_at, self.candidates
        self.theirs = theirs
        super().controls(view)
        if view.match.phase is Phase.GOAL:
            self.theirs = before
            return
        if self._scripted:
            self.scripted += 1
            self.script_off += not np.allclose(self._obeyed, theirs, atol=2e-3)
            self._action = theirs
        elif 0 <= pending <= self._ticks:
            self.applied += 1
            self.among += tuple(theirs.tolist()) in candidates
        elif not np.array_equal(theirs, before):
            self.off_beat += 1
        self._obeyed = theirs


class Recorded:
    """A recording's driver, which shows each step's view and controls to a follower."""

    def __init__(self, controls, follower):
        self._driver, self._follower = RecordedDriver(controls), follower

    def controls(self, view):
        controls = self._driver.controls(view)
        self._follower.follow(view, np.array(dataclasses.astuple(controls), dtype=np.float32))
        return controls


def _controls(rows):
    return [Controls(*(float(value) for value in row[:5]), *(bool(value) for value in row[5:]))
            for row in rows]


@needs_weights
@pytest.mark.parametrize("skill", [22, 3])
def test_kilobyte_decides_as_the_program_of_rlbots_pack_did_in_a_recorded_match(skill):
    recorded = np.load(RECORDED)
    theirs, opponents = recorded[f"skill{skill}_orange"], recorded[f"skill{skill}_blue"]
    simulation = MatchSimulation(1, 300 * TICKS_PER_SECOND, 2, (),
                                 np.random.default_rng(int(recorded[f"skill{skill}_seed"])),
                                 {ORANGE: CarBody.OCTANE, BLUE: CarBody.OCTANE})
    follower = Follower(ORANGE, simulation.cars, skill, kb.network(WEIGHTS),
                        np.random.default_rng(0), pad_spots())
    simulation.set_driver(BLUE, "recorded", RecordedDriver(_controls(opponents)))
    simulation.set_driver(ORANGE, "recorded", Recorded(_controls(theirs), follower))
    for _ in range(len(theirs)):
        simulation.step({})
    if snapshot_digest(simulation.snapshot()) != str(recorded[f"skill{skill}_digest"]):
        pytest.skip("this computer's physics do not replay the recorded match")
    assert follower.applied > (250 if skill == 22 else 30)
    assert follower.among == follower.applied and follower.off_beat == 0
    assert follower.script_off == 0 and (follower.scripted > 300) == (skill == 3)


def test_a_staircase_goes_a_step_up_on_a_goal_for_and_a_step_down_on_a_goal_against():
    assert STAIRCASE_LEVELS == kb.SKILLS == (1, 22)
    assert [staircase_level_after(level, True) for level in (1, 7, 21, 22)] == [2, 8, 22, 22]
    assert [staircase_level_after(level, False) for level in (1, 2, 7, 22)] == [1, 1, 6, 21]
    with pytest.raises(ValueError, match="staircase: for matches on this computer"):
        SoccarEnv(staircase=True, scenario="basics")
    with pytest.raises(ValueError, match="staircase 'kilobyte': True or False"):
        SoccarEnv(staircase="kilobyte")
    plain = SoccarEnv()
    assert plain.staircase_level is None and "staircase_level" not in plain.sample_fields
    with pytest.raises(ValueError, match="in an env made with staircase=True"):
        plain.staircase_level = 3


def _staircase_match(env, seed, steps):
    """``steps`` steps of a match the player gives nothing in: each step's goal, level and
    the skill orange1's bot plays at, and the digest of each snapshot."""
    env.reset(seed=seed)
    played, digests = [], []
    for _ in range(steps):
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape, np.int8))
        sample = env.sample()
        assert sample["staircase_level"] == info["staircase_level"] == env.staircase_level
        played.append((sample["goal"], sample["staircase_level"],
                       env.provenance()["bots"]["orange1"]))
        digests.append(snapshot_digest(env.snapshot))
        if terminated:
            break
    return played, digests


def _check_the_level_follows_each_goal(steps, level):
    """Check each step's level and orange1's bot against the goals so far; return the goals
    and the level they lead to. Which team scores is Kilobyte's play, and differs between
    computers: the rule is what holds on all of them."""
    goals = []
    for goal, logged, orange1 in steps:
        if goal:
            goals.append(goal)
            level = staircase_level_after(level, goal == "blue")
        assert logged == level and orange1 == f"kilobyte?skill={level}"
    return goals, level


@needs_weights
def test_a_staircase_changes_kilobytes_skill_in_the_match_at_each_goal(monkeypatch):
    monkeypatch.setenv(store.STORE_VARIABLE, str(REAL_STORE))

    def played(start_level):
        # Blue's other car is Kilobyte at its full strength: a match with goals.
        env = SoccarEnv(match_seconds=30, team_size=2, bots={"blue2": "kilobyte"},
                        staircase=True)
        assert env.sample_fields[-1] == "staircase_level" and env.staircase_level == 1
        env.staircase_level = start_level
        return env, *_staircase_match(env, 3, 30000)

    env, steps, digests = played(14)
    goals, level = _check_the_level_follows_each_goal(steps, 14)
    assert goals, "a match that is level at its time goes on until a goal"
    assert env.provenance()["bots"]["blue2"] == "kilobyte?skill=22", "a named bot keeps its own"
    assert env.provenance()["staircase"] == {"levels": [1, 22], "start_level": 14,
                                             "level": level}
    assert (env.staircase_start_level, env.staircase_level) == (14, level)
    # The same match again, from its seed, its actions and the level it began at.
    assert played(14)[2] == digests
    # A level that is set is Kilobyte's at once, and the next reset begins a match at it.
    env.staircase_level = 9
    assert env.provenance()["bots"]["orange1"] == "kilobyte?skill=9", "set in the match too"
    env.reset(seed=4)
    assert (env.staircase_start_level, env.staircase_level) == (9, 9)
    with pytest.raises(ValueError, match="a whole number from 1 to 22"):
        env.staircase_level = 23


@needs_weights
def test_a_staircase_takes_one_step_at_the_goal_that_ends_a_level_match(monkeypatch):
    monkeypatch.setenv(store.STORE_VARIABLE, str(REAL_STORE))
    env = SoccarEnv(match_seconds=2, staircase=True)
    env.staircase_level = 5
    steps, _ = _staircase_match(env, 0, 40000)
    goals, level = _check_the_level_follows_each_goal(steps, 5)
    assert len(goals) == 1 and level in (4, 6), "overtime ends at its first goal"
    assert (env.staircase_start_level, env.staircase_level) == (5, level)
