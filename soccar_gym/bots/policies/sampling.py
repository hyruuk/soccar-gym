"""An action drawn from a policy's logits, as GigaLearn's bots draw it.

A bot that is weakened on purpose does not always take its policy's best action. Its
:class:`Sampling` says how far it may stray: which actions stay candidates, how flat the
choice among them is, and what share of the choices the best action keeps
(``FilterActionProbabilities`` in GigaLearn's ``ActionSampling.cpp``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sampling:
    """How an action is drawn.

    :ivar temperature: what the logits are divided by: above 1 flattens the choice.
    :ivar top_k: how many of the best actions stay candidates; 0 keeps them all.
    :ivar min_relative_probability: an action stays a candidate only if the policy gives it
        this share of the best action's probability, at temperature 1.
    :ivar best_action_probability: the share of the choices the best action gets when there
        is another candidate; negative leaves it to the temperature.
    """

    temperature: float = 1.0
    top_k: int = 0
    min_relative_probability: float = 0.0
    best_action_probability: float = -1.0


def action_probabilities(logits: np.ndarray, legal: np.ndarray, sampling: Sampling) -> np.ndarray:
    """The probability of each action.

    :param logits: the policy's logit for each action.
    :param legal: whether each action can be taken now.
    :raises ValueError: no action is legal.
    """
    legal = np.asarray(legal, dtype=bool)
    if not legal.any():
        raise ValueError("no action is legal")
    masked = np.where(legal, np.asarray(logits, dtype=np.float32), -np.inf)
    best = int(np.argmax(masked))
    centred = masked - masked[best]
    eligible = legal.copy()
    # Before the temperature, so that more of it brings no implausible action back.
    if sampling.min_relative_probability > 0.0:
        eligible &= centred >= np.log(np.float32(sampling.min_relative_probability))
    if sampling.top_k > 0:
        top = np.zeros_like(legal)
        top[best] = True
        count = min(sampling.top_k, legal.size)
        if count > 1:
            others = masked.copy()
            others[best] = -np.inf
            top[np.argsort(-others, kind="stable")[:count - 1]] = True
        eligible &= top
    scaled = np.where(eligible, centred / np.float32(sampling.temperature), -np.inf)
    if sampling.best_action_probability < 0.0:
        return _softmax(scaled)
    alternatives = eligible.copy()
    alternatives[best] = False
    probabilities = np.zeros(legal.size, dtype=np.float32)
    if not alternatives.any():
        probabilities[best] = 1.0
        return probabilities
    share = np.float32(sampling.best_action_probability)
    probabilities = _softmax(np.where(alternatives, scaled, -np.inf)) * (1 - share)
    probabilities[best] = share
    return probabilities


def _softmax(values: np.ndarray) -> np.ndarray:
    weights = np.exp(values - values.max())
    return (weights / weights.sum()).astype(np.float32)


def draw(probabilities: np.ndarray, rng: np.random.Generator) -> int:
    """An action drawn with ``probabilities``, which need not sum to exactly 1."""
    cumulated = np.cumsum(probabilities, dtype=np.float64)
    index = int(np.searchsorted(cumulated, rng.random() * cumulated[-1], side="right"))
    return min(index, probabilities.size - 1)
