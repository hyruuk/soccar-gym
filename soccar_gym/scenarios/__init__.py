"""Scenarios: controlled, repeatable situations with a goal, each played as one attempt.

A :class:`~soccar_gym.scenarios.model.Scenario` says where the ball and the cars start and what
passes or fails an attempt; :mod:`soccar_gym.scenarios.rules` are an attempt's rules, and
:mod:`soccar_gym.scenarios.watch` reads what happened in each tick.
"""

from .model import MARKS, PLAYER, BallStart, CarStart, Gate, Scenario, ScenarioStatus

__all__ = ["MARKS", "PLAYER", "BallStart", "CarStart", "Gate", "Scenario", "ScenarioStatus"]
