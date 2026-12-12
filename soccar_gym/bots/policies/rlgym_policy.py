"""A policy trained with RLGym, at the wheel of a car: the bot ``policy:<folder>``.

RLGym (:mod:`soccar_gym.rlgym`) trains a policy between an observation builder, which turns
a match into the numbers the network reads, and an action parser, which turns the network's
choice into a car's controls. To play as a bot the policy brings the same two, by name, and
its network. A folder holds it:

- ``policy.toml``::

      observation = "rlgym.rocket_league.obs_builders:DefaultObs"
      actions = "rlgym.rocket_league.action_parsers:LookupTableAction"
      tick_skip = 8
      activation = "relu"
      greedy = false

      [observation_arguments]
      zero_padding = 1

  ``observation`` and ``actions`` name a class as ``module:Class``, RLGym's or the trainer's
  own, which must then be importable where the match runs; each is made with its
  ``_arguments`` table as keyword arguments. ``actions`` is the parser of one choice (not
  wrapped in RLGym's ``RepeatAction``), with a discrete action space. ``tick_skip`` is the
  ticks between two decisions. ``activation`` (``relu`` or ``tanh``) follows every layer but
  the last, whose outputs are the actions' logits. ``greedy`` takes the best action, and
  otherwise one is drawn by the logits' probabilities. ``name`` and ``licence`` are optional.
- ``weights.npz``: the layers of a perceptron, ``weight_0`` (outputs x inputs, as PyTorch
  keeps a ``Linear``'s), ``bias_0``, ``weight_1``... in float32.

:func:`save_policy` writes such a folder and :func:`read_policy` reads one. The classes a
folder names are code this computer runs: play a folder only from someone trusted.

In a match the policy decides on the first step its car takes controls, then every
``tick_skip`` ticks (at the first step from there on, when ``tick_skip`` is not a multiple
of the match's ticks per step), and the car holds a decision's controls until the next. Its
builders are reset at each kickoff, as RLGym resets them at each episode.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ...controls import NO_CONTROLS, Controls
from ...match import Car, Phase
from .. import BotView
from .network import one_thread
from .sampling import draw

POLICY_FILE, WEIGHTS_FILE = "policy.toml", "weights.npz"
ACTIVATIONS = ("relu", "tanh")
_NOT_STATED = "not stated"


@dataclass(frozen=True)
class Policy:
    """What a policy's folder says of it.

    :ivar folder: the folder.
    :ivar observation, actions: the observation builder's class and the action parser's, each
        as ``module:Class``.
    :ivar observation_arguments, actions_arguments: the keyword arguments each is made with.
    :ivar tick_skip: the ticks between two decisions.
    :ivar activation: what follows every layer but the last, one of :data:`ACTIVATIONS`.
    :ivar greedy: whether the best action is taken, or one drawn.
    :ivar name: what its trainer calls it; the folder's name unless the file gives one.
    :ivar licence: its licence, ``"not stated"`` unless the file gives one.
    """

    folder: Path
    observation: str
    actions: str
    tick_skip: int
    activation: str = ACTIVATIONS[0]
    greedy: bool = False
    observation_arguments: Mapping[str, Any] = field(default_factory=dict)
    actions_arguments: Mapping[str, Any] = field(default_factory=dict)
    name: str = ""
    licence: str = _NOT_STATED


class Network:
    """A perceptron: each layer but the last followed by an activation.

    :param layers: each layer's weight (outputs x inputs) and bias.
    :param activation: one of :data:`ACTIVATIONS`.
    :raises ValueError: the layers do not follow one another, or the activation is unknown.
    :ivar inputs, outputs: how many numbers it reads and gives.
    """

    def __init__(self, layers: Sequence[tuple[np.ndarray, np.ndarray]],
                 activation: str = ACTIVATIONS[0]) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation {activation!r}: one of {list(ACTIVATIONS)}")
        self._layers = [(np.ascontiguousarray(weight, dtype=np.float32),
                         np.ascontiguousarray(bias, dtype=np.float32))
                        for weight, bias in layers]
        if not self._layers:
            raise ValueError("a network has at least one layer")
        size = None
        for index, (weight, bias) in enumerate(self._layers):
            if (weight.ndim != 2 or bias.shape != (weight.shape[0],)
                    or size not in (None, weight.shape[1])):
                raise ValueError(f"layer {index}: a weight of {weight.shape} and a bias of "
                                 f"{bias.shape} do not follow a layer of {size} outputs")
            size = weight.shape[0]
        self._tanh = activation == "tanh"
        self.inputs, self.outputs = self._layers[0][0].shape[1], size

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        """The outputs for ``inputs``, one row each or a single one."""
        values = np.asarray(inputs, dtype=np.float32)
        with one_thread():
            for index, (weight, bias) in enumerate(self._layers):
                values = values @ weight.T + bias
                if index < len(self._layers) - 1:
                    values = np.tanh(values) if self._tanh else np.maximum(values, 0.0)
        return values


def save_policy(folder: Path, layers: Sequence[tuple[np.ndarray, np.ndarray]], *,
                observation: str, actions: str, tick_skip: int,
                activation: str = ACTIVATIONS[0], greedy: bool = False,
                observation_arguments: Mapping[str, Any] | None = None,
                actions_arguments: Mapping[str, Any] | None = None,
                name: str | None = None, licence: str | None = None) -> Policy:
    """Write a policy's folder, which ``policy:<folder>`` then plays.

    From a PyTorch model made of ``Linear`` layers, ``layers`` is
    ``[(layer.weight.detach().numpy(), layer.bias.detach().numpy()) for layer in linears]``.

    :param folder: where; made if it is not there, and its two files are replaced.
    :param layers: each layer's weight (outputs x inputs) and bias, the first layer first.
    :param observation, actions, tick_skip, activation, greedy, observation_arguments,
        actions_arguments, name, licence: as :class:`Policy` has them. An argument is a
        number, a string, a truth value or a list of those.
    :raises ValueError: the layers are no network, or a value is not one the file can hold.
    """
    Network(layers, activation)
    folder = Path(folder)
    lines = [f"observation = {json.dumps(observation)}", f"actions = {json.dumps(actions)}",
             f"tick_skip = {_whole(tick_skip, 'tick_skip')}",
             f"activation = {json.dumps(activation)}", f"greedy = {_toml(bool(greedy))}"]
    if name is not None:
        lines.append(f"name = {json.dumps(name)}")
    if licence is not None:
        lines.append(f"licence = {json.dumps(licence)}")
    for table, arguments in (("observation_arguments", observation_arguments),
                             ("actions_arguments", actions_arguments)):
        if arguments:
            lines += ["", f"[{table}]"]
            lines += [f"{json.dumps(key)} = {_toml(value)}" for key, value in arguments.items()]
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for index, (weight, bias) in enumerate(layers):
        arrays[f"weight_{index}"] = np.asarray(weight, dtype=np.float32)
        arrays[f"bias_{index}"] = np.asarray(bias, dtype=np.float32)
    np.savez(folder / WEIGHTS_FILE, **arrays)
    (folder / POLICY_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return read_policy(folder)


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} {value!r}: a whole number of ticks, 1 or more")
    return value


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, int) or (isinstance(value, float) and np.isfinite(value)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    raise ValueError(f"{value!r}: a policy's file holds numbers, strings, truth values and "
                     f"lists of those")


def read_policy(folder: Path) -> Policy:
    """What the policy's folder says of it.

    :raises ValueError: the folder has no ``policy.toml`` this reads, or no ``weights.npz``.
    """
    folder = Path(folder).expanduser().resolve()
    path = folder / POLICY_FILE
    try:
        table = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{path}: not a policy's file ({error})") from error
    known = {"observation", "actions", "tick_skip", "activation", "greedy",
             "observation_arguments", "actions_arguments", "name", "licence"}
    if set(table) - known:
        raise ValueError(f"{path}: it has {sorted(set(table) - known)}, and a policy's file has "
                         f"{sorted(known)}")
    for key in ("observation", "actions"):
        value = table.get(key)
        if not isinstance(value, str) or value.count(":") != 1 or not all(value.split(":")):
            raise ValueError(f"{path}: {key} is a class as module:Class, not {value!r}")
    for key in ("observation_arguments", "actions_arguments"):
        if not isinstance(table.get(key, {}), dict):
            raise ValueError(f"{path}: {key} is a table of keyword arguments")
    activation = table.get("activation", ACTIVATIONS[0])
    if activation not in ACTIVATIONS:
        raise ValueError(f"{path}: activation is one of {list(ACTIVATIONS)}, not {activation!r}")
    greedy = table.get("greedy", False)
    if not isinstance(greedy, bool):
        raise ValueError(f"{path}: greedy is true or false, not {greedy!r}")
    for key in ("name", "licence"):
        if not isinstance(table.get(key, ""), str):
            raise ValueError(f"{path}: {key} is text")
    try:
        tick_skip = _whole(table.get("tick_skip"), "tick_skip")
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if not (folder / WEIGHTS_FILE).is_file():
        raise ValueError(f"{folder}: no {WEIGHTS_FILE} beside its {POLICY_FILE}")
    return Policy(folder, table["observation"], table["actions"], tick_skip, activation, greedy,
                  dict(table.get("observation_arguments", {})),
                  dict(table.get("actions_arguments", {})),
                  table.get("name") or folder.name, table.get("licence") or _NOT_STATED)


def policy_digest(policy: Policy) -> str:
    """One SHA-256 for the policy's two files."""
    digest = hashlib.sha256()
    for name in (POLICY_FILE, WEIGHTS_FILE):
        digest.update(f"{name}\0".encode() + hashlib.sha256(
            (policy.folder / name).read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def read_network(policy: Policy) -> Network:
    """The policy's network.

    :raises ValueError: its weights are not the layers of one.
    """
    path = policy.folder / WEIGHTS_FILE
    try:
        with np.load(path, allow_pickle=False) as arrays:
            names = set(arrays.files)
            count = len(names) // 2
            if not count or names != {f"{kind}_{index}" for index in range(count)
                                      for kind in ("weight", "bias")}:
                raise ValueError(f"it holds {sorted(names)}, not weight_0, bias_0, weight_1...")
            layers = [(arrays[f"weight_{index}"], arrays[f"bias_{index}"])
                      for index in range(count)]
        return Network(layers, policy.activation)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: not a policy's weights ({error})") from error


def _make(policy: Policy, what: str, path: str, arguments: Mapping[str, Any]) -> Any:
    module_name, _, class_name = path.partition(":")
    try:
        return getattr(importlib.import_module(module_name), class_name)(**arguments)
    except Exception as error:
        hint = (" RLGym comes with the extra: pip install 'soccar-gym[rlgym]'."
                if isinstance(error, ImportError) and module_name.split(".")[0] == "rlgym"
                else "")
        raise ValueError(f"{policy.folder / POLICY_FILE}: its {what}, {path} with the "
                         f"arguments {dict(arguments)}, cannot be made ({error!r}).{hint}"
                         ) from error


class RLGymPolicyDriver:
    """A policy's driver for one car of a match.

    :param car, cars: the car it drives, and every car of the match.
    :param policy: the policy (:func:`read_policy`).
    :param rng: what its actions are drawn with, unless it is greedy.
    :raises ValueError: RLGym is not installed; the observation builder or the action parser
        cannot be made; the parser's actions are not a discrete set the size of the
        network's outputs; or the builder says another size than the network's inputs.
    """

    def __init__(self, car: Car, cars: Sequence[Car], policy: Policy,
                 rng: np.random.Generator) -> None:
        try:
            from ...rlgym import game_state
        except ImportError as error:
            raise ValueError(f"{policy.folder}: {error}") from error
        self._game_state = game_state
        self._car, self._agent, self._agents = car, car.name, [other.name for other in cars]
        self._policy, self._rng = policy, rng
        self._network = read_network(policy)
        self._builder = _make(policy, "observation builder", policy.observation,
                              policy.observation_arguments)
        self._parser = _make(policy, "action parser", policy.actions, policy.actions_arguments)
        space = self._parser.get_action_space(self._agent)
        if tuple(space) != ("discrete", self._network.outputs):
            raise ValueError(f"{policy.folder}: its action parser's actions are {space!r}, and "
                             f"its network chooses among {self._network.outputs}")
        kind, size = self._builder.get_obs_space(self._agent)
        if size > 0 and size != self._network.inputs:
            raise ValueError(f"{policy.folder}: its observation builder gives {size} numbers, "
                             f"and its network reads {self._network.inputs}")
        self._shared: dict[str, Any] = {}
        self._controls = NO_CONTROLS
        self._next_decision = 0
        self._reset_due = True

    def controls(self, view: BotView) -> Controls:
        """The car's controls for the step that ``view`` starts."""
        if view.match.phase is Phase.COUNTDOWN:
            self._reset_due = True
        if not view.takes_controls[self._car]:
            self._controls, self._next_decision = NO_CONTROLS, view.tick
            return NO_CONTROLS
        if view.tick >= self._next_decision or self._reset_due:
            self._controls = self._decide(view)
            self._next_decision = view.tick + self._policy.tick_skip
        return self._controls

    def _decide(self, view: BotView) -> Controls:
        state = self._game_state(view)
        if self._reset_due:
            self._builder.reset(self._agents, state, self._shared)
            self._parser.reset(self._agents, state, self._shared)
            self._reset_due = False
        observed = np.asarray(
            self._builder.build_obs([self._agent], state, self._shared)[self._agent],
            dtype=np.float32).reshape(-1)
        if observed.size != self._network.inputs:
            raise ValueError(f"{self._policy.folder}: its observation builder gives "
                             f"{observed.size} numbers of this match, and its network reads "
                             f"{self._network.inputs}")
        logits = self._network(observed).astype(np.float64)
        if self._policy.greedy:
            action = int(np.argmax(logits))
        else:
            probabilities = np.exp(logits - logits.max())
            action = draw(probabilities, self._rng)
        parsed = np.asarray(self._parser.parse_actions(
            {self._agent: np.array([action])}, state, self._shared)[self._agent],
            dtype=np.float64).reshape(-1, 8)[0]
        return Controls(*(float(np.clip(value, -1.0, 1.0)) for value in parsed[:5]),
                        *(bool(value > 0.5) for value in parsed[5:]))
