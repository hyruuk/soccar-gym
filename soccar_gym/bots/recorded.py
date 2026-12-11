"""A driver that gives a car the controls its driver gave in a match that was played.

A match is the same again when it starts from the same seed and every car is given, step
for step, the controls its bot or client gave (``MatchSimulation.returned_controls``). So a
match with a bot replays without the bot: its record takes the wheel. That is what replays a
match with a bot that cannot be built again, or that does not decide the same twice.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..controls import Controls
from . import BotView


class RecordedDriver:
    """The recorded controls of one car, given back step for step.

    :param controls: the controls the car's driver gave for each step of the match, from its
        first.
    """

    def __init__(self, controls: Sequence[Controls]) -> None:
        self._controls = tuple(controls)

    def controls(self, view: BotView) -> Controls:
        """The controls recorded for the step that starts at ``view``.

        :raises ValueError: the record has none for that step.
        """
        step = view.tick // view.ticks_per_step
        if step >= len(self._controls):
            raise ValueError(f"the record holds the controls of {len(self._controls)} steps: "
                             f"none for step {step}")
        return self._controls[step]
