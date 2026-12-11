"""What the tests drive attempts with: the package's demonstration drivers, one that does
nothing, and a loop that plays an attempt to its end."""

from soccar_gym.controls import Controls
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.demos import (Aerial, Carry, DodgeShot, DriveAtBall,  # noqa: F401
                                        HalfFlip, Pilot, Script, SpeedFlip, Wavedash,
                                        analog_action)


class Idle(Script):
    def at(self, step, snapshot):
        return Controls()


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
