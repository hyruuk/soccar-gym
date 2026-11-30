"""Beast from the East (:mod:`soccar_gym.bots.beast`) at the wheel of one car."""

from __future__ import annotations

from collections.abc import Sequence

from ..controls import NO_CONTROLS, Controls
from ..match import Car, Phase, Team
from . import BotView
from .beast.beastbot import Beast
from .rlbot import ball_prediction, controls_from, field_info, game_packet

#: The ball's path Beast reads: 6 s of it, a slice every 2 ticks.
PREDICTION_SLICES, PREDICTION_TICKS_PER_SLICE = 360, 2
BEAST_VERSION = "eastvillage/beast/v2.3.0 (bc22b3c)"


class _Beast(Beast):
    def print(self, s) -> None:
        """Beast writes its state changes to the console; a match's console is the run's."""


class BeastDriver:
    """Beast decides once a step, from RLBot's packet of the match and the ball's path ahead.

    It is asked only while its car obeys controls and the ball is in play, as its own code
    expects of RLBot: not in a countdown, after a goal, or while demolished.
    """

    def __init__(self, car: Car, cars: Sequence[Car]) -> None:
        self.car = car
        self._beast = _Beast()
        self._beast.index = list(cars).index(car)
        self._beast.team = 0 if car.team is Team.BLUE else 1
        self._beast.name = car.name
        self._beast.do_rendering = False
        self._is_initialized = False

    def controls(self, view: BotView) -> Controls:
        if (not view.takes_controls[self.car]
                or view.match.phase not in (Phase.KICKOFF, Phase.PLAY)):
            return NO_CONTROLS
        if not self._is_initialized:
            self._beast.field_info = field_info(view)
            self._beast.initialize()
            self._is_initialized = True
        self._beast.ball_prediction = ball_prediction(view, PREDICTION_SLICES,
                                                      PREDICTION_TICKS_PER_SLICE)
        return controls_from(self._beast.get_output(game_packet(view)))
