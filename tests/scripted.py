"""What the tests drive attempts with: the package's demonstration drivers, one that does
nothing, and a loop that plays an attempt to its end."""

from soccar_gym.controls import Controls
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.demos import (Aerial, Carry, DodgeShot, DriftTurn,  # noqa: F401
                                        DriveAtBall, FrontFlip, HalfFlip, Hop, Pilot, Script,
                                        SpeedFlip, Straight, Upright, Wavedash, analog_action)


class Idle(Script):
    def at(self, step, snapshot):
        return Controls()


class JumpOffTheRoof(Script):
    """Lets the car fall as it is, and presses jump again and again once it is down: on its
    roof, that turns it over."""

    def at(self, step, snapshot):
        return Controls(jump=step > 100 and step % 20 < 10)


def fly(simulation, driver, steps: int = 3000):
    """Play ``simulation`` with ``driver`` at the player's car until it ends; its last
    snapshot."""
    snapshot = simulation.snapshot()
    for _ in range(steps):
        if simulation.has_ended:
            break
        simulation.step({PLAYER: driver.controls(snapshot)})
        snapshot = simulation.snapshot()
    return snapshot
