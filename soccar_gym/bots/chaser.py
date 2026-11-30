"""The scripted chaser (:mod:`soccar_gym.bot`) at the wheel of one car."""

from __future__ import annotations

import numpy as np

from ..bot import GOAL_LINE_Y, CarReading, StuckWatch, team_controls
from ..controls import Controls
from ..match import Car, Team
from . import BotView


def _reading(state) -> CarReading:
    axes = state.rot_mat
    return CarReading(np.array(state.pos.as_tuple()), np.array(state.vel.as_tuple()),
                      np.array(axes.forward.as_tuple()), np.array(axes.right.as_tuple()),
                      np.array(axes.up.as_tuple()), state.is_demoed)


class ChaserDriver:
    """It reads its whole team, the cars clients drive among them, to know whose turn at the
    ball it is, and remembers how long its car has pushed without moving."""

    def __init__(self, car: Car) -> None:
        self.car = car
        self._stuck_watch = StuckWatch()

    def controls(self, view: BotView) -> Controls:
        team = [car for car in view.cars if car.team is self.car.team]
        readings = [_reading(view.car_states[car]) for car in team]
        attacked_goal_y = GOAL_LINE_Y if self.car.team is Team.BLUE else -GOAL_LINE_Y
        ball = np.array(view.ball.pos.as_tuple())
        index = team.index(self.car)
        wanted = team_controls(readings, ball, attacked_goal_y)[index]
        if not view.takes_controls[self.car]:
            self._stuck_watch = StuckWatch()
            return wanted
        return self._stuck_watch.controls(wanted, readings[index], view.step_seconds)
