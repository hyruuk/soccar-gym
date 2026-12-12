"""RLGym on this package's arena, and a match as RLGym reads one.

`RLGym <https://rlgym.org>`_ is what the community trains Rocket League policies with: an
environment made of parts (what a policy observes, what its actions mean, its rewards, when
an episode ends) around an engine that steps RocketSim. Two things here join it to this
package, and both need the extra ``soccar-gym[rlgym]``:

- :class:`SoccarEngine` is RLGym's own engine on this package's arena, so that a policy is
  trained between the walls it will play between.
- :func:`game_state` is a match of this package as RLGym's ``GameState``, so that the
  observation builder a policy was trained with reads a match unchanged
  (:mod:`soccar_gym.bots.policies.rlgym_policy` plays such a policy as a bot).

RocketSim takes one folder of collision meshes for a whole process. RLGym's engine loads its
own when it is the first to be made, and this package's arena then cannot be loaded: make a
:class:`SoccarEngine`, or a match of this package, before any other engine of RLGym.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from rlgym.rocket_league.api import Car as RLGymCar
    from rlgym.rocket_league.api import GameConfig, GameState, PhysicsObject
    from rlgym.rocket_league.common_values import GOAL_THRESHOLD
    from rlgym.rocket_league.sim import RocketSimEngine
except ImportError as error:
    raise ImportError(
        "soccar_gym.rlgym needs RLGym, which the extra installs: pip install "
        f"'soccar-gym[rlgym]' ({error})") from error

from .bots import BotView
from .engine import new_soccar_arena
from .match import CarBody, Team
from .simulation import load_homemade_arena

#: RLGym's number for each team and for each body's hitbox, which are RocketSim's.
TEAM_NUMBERS = {Team.BLUE: 0, Team.ORANGE: 1}
HITBOX_TYPES = {body: index for index, body in enumerate(CarBody)}
#: The settings RLGym's engine gives a match unless a state mutator changes them, which are
#: the ones this package plays with.
GRAVITY, BOOST_CONSUMPTION, DODGE_DEADZONE = 1.0, 1.0, 0.5


class SoccarEngine(RocketSimEngine):
    """RLGym's ``RocketSimEngine`` on this package's homemade arena.

    Everything else is RLGym's: its states, its state mutators, its tick counting, but for
    one number. RLGym's engine uses boost up at 33.3 a second and RocketSim, as a match of
    this package and as the game, at 33.33: a car's boost from a kickoff lasts a tick
    longer there, and the cars are 30 uu apart four seconds later. This engine keeps
    RocketSim's rate, times the state's ``boost_consumption``. An environment is made with
    it as with RLGym's own engine::

        RLGym(state_mutator=..., obs_builder=..., action_parser=..., reward_fn=...,
              termination_cond=..., truncation_cond=..., transition_engine=SoccarEngine())

    :param rlbot_delay: whether a car obeys an action one tick late, as RLGym's engine has
        it by default. A bot of a match here is obeyed from the tick after it answers, which
        is what False gives, and this engine's default.
    :raises ValueError: this process has loaded RocketSim with other meshes already.
    """

    def __init__(self, rlbot_delay: bool = False) -> None:
        load_homemade_arena()
        # RLGym's engine now finds RocketSim loaded and leaves it so; the arena it makes is
        # of the homemade meshes already, and is replaced for this package's broadphase.
        super().__init__(rlbot_delay=rlbot_delay)
        self._arena = new_soccar_arena()
        self._arena.set_ball_touch_callback(self._ball_touch_callback)
        self._boost_used_per_second = self._arena.get_mutator_config().boost_used_per_second

    def set_state(self, desired_state: GameState, shared_info: dict[str, Any]) -> GameState:
        """Put the arena in ``desired_state``, as RLGym's engine does, at RocketSim's rate
        of boost use."""
        state = super().set_state(desired_state, shared_info)
        mutator = self._arena.get_mutator_config()
        mutator.boost_used_per_second = (desired_state.config.boost_consumption
                                         * self._boost_used_per_second)
        self._arena.set_mutator_config(mutator)
        return state


def _physics(state: Any) -> PhysicsObject:
    physics = PhysicsObject()
    physics.position = state.pos.as_numpy()
    physics.linear_velocity = state.vel.as_numpy()
    physics.angular_velocity = state.ang_vel.as_numpy()
    physics.rotation_mtx = np.ascontiguousarray(state.rot_mat.as_numpy().reshape(3, 3).transpose())
    return physics


def game_state(view: BotView) -> GameState:
    """The match ``view`` shows, as RLGym's ``GameState``: what RLGym's engine would read of
    an arena in the same state.

    A car's id is its name here (``"orange1"``). What a match of this package has and an
    engine of RLGym does not is read as follows:

    - ``tick_count`` is the match's tick, which a countdown advances too.
    - ``goal_scored`` is RLGym's own test of where the ball is. A match takes the ball away
      in the same tick a goal is scored, so it is False but in that tick: the score is in
      ``view.match``.
    - ``demo_respawn_timer`` is the seconds until the match brings a demolished car back.
    - ``ball_touches`` is 1 for a car that touched the ball since the step before, and 0
      otherwise: RocketSim keeps the tick of a car's latest touch, not their count.

    :param view: a match at the start of a step, as a bot is given it.
    """
    state = GameState()
    state.tick_count = view.tick
    state.config = GameConfig()
    state.config.gravity = GRAVITY
    state.config.boost_consumption = BOOST_CONSUMPTION
    state.config.dodge_deadzone = DODGE_DEADZONE
    state.ball = _physics(view.ball)
    state.goal_scored = bool(abs(state.ball.position[1]) > GOAL_THRESHOLD)
    rocketsim_ids = _rocketsim_ids(view)
    state.cars = {}
    for car in view.cars:
        car_state = view.car_states[car]
        read = RLGymCar()
        read.team_num = TEAM_NUMBERS[car.team]
        read.hitbox_type = HITBOX_TYPES[view.car_bodies[car]]
        read.physics = _physics(car_state)
        respawn_ticks = view.match.respawn_ticks_left.get(car)
        read.demo_respawn_timer = (0.0 if respawn_ticks is None
                                   else max(respawn_ticks, 1) / view.ticks_per_second)
        read.wheels_with_contact = car_state.wheels_with_contact
        read.supersonic_time = car_state.supersonic_time
        read.boost_amount = car_state.boost
        read.boost_active_time = car_state.time_spent_boosting
        read.handbrake = car_state.handbrake_val
        read.has_jumped = car_state.has_jumped
        read.is_holding_jump = car_state.last_controls.jump
        read.is_jumping = car_state.is_jumping
        read.jump_time = car_state.jump_time
        read.has_flipped = car_state.has_flipped
        read.has_double_jumped = car_state.has_double_jumped
        read.air_time_since_jump = car_state.air_time_since_jump
        read.flip_time = car_state.flip_time
        read.flip_torque = car_state.flip_rel_torque.as_numpy()
        read.is_autoflipping = car_state.is_auto_flipping
        read.autoflip_timer = car_state.auto_flip_timer
        read.autoflip_direction = car_state.auto_flip_torque_scale
        read.bump_victim_id = (rocketsim_ids.get(car_state.car_contact_id)
                               if car_state.car_contact_cooldown_timer > 0 else None)
        hit = car_state.ball_hit_info
        read.ball_touches = int(hit.is_valid and view.physics_tick - hit.tick_count_when_hit
                                <= view.ticks_per_step)
        state.cars[car.name] = read
    state.boost_pad_timers = np.array(view.pad_cooldowns, dtype=np.float32)
    return state


def _rocketsim_ids(view: BotView) -> dict[int, str]:
    """Each car's name by RocketSim's id for it: an arena numbers its cars from 1 in the
    order they were added, which is the order of ``view.cars``."""
    return {index: car.name for index, car in enumerate(view.cars, start=1)}
