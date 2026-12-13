"""RocketSim: loaded with one folder of soccar collision meshes per process, and a soccar arena.

RocketSim reads its collision meshes once per process and keeps them for every arena after.
A file it cannot parse leaves it unusable for the rest of the process, and an arena made
before it is loaded reads whatever ``collision_meshes`` folder the working directory has; so
the meshes are checked here, in full, before RocketSim ever sees them.
"""

from __future__ import annotations

import functools
import math
import random
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import RocketSim

from .arena_geometry import collision_mesh_manifest, read_collision_mesh_file
from .controls import Controls
from .match import (TICKS_PER_SECOND, Car, CarBody, Team, TickEvents, match_car_bodies,
                    match_cars)

#: The folder RocketSim was loaded from in this process, once it has been.
_loaded_collision_meshes_folder: Path | None = None

#: Blue's kickoff spots, each with its mirror image for orange.
KICKOFF_SPOT_COUNT = len(RocketSim.RLConst.CAR_SPAWN_LOCATIONS_SOCCAR)
#: Blue's spots a demolished car comes back at, each with its mirror image for orange.
RESPAWN_SPOT_COUNT = len(RocketSim.RLConst.CAR_RESPAWN_LOCATIONS_SOCCAR)
#: Where the ball waits out the pause after a goal: in the void behind a corner wall, short of
#: the goal lines and out of every car's reach. A ball without velocity stays where it is set.
BALL_PARKING_POSITION = (3800.0, 4800.0, 1000.0)
#: The ball is on the ground while its centre is at most this high (it rests at 93.15).
BALL_ON_GROUND_MAXIMUM_Z = 98.0
#: A demolished car's wait before RocketSim would respawn it, so long that it never does.
_NEVER_SECONDS = 1e9
#: RocketSim steps an arena's cars in the order of a hash set of their addresses in memory,
#: and a tick depends on that order: a wheel that touches another car reads that car's
#: velocity, changed or not yet by its own update, and a boost pad two cars reach in one tick
#: goes to the later one. Two arenas given the same match part ways there unless their orders
#: are the same, so every arena here is made with one order: the newest car first, which is
#: the order a hash set of GCC's or Clang's library has when no two cars share a bucket (one
#: arena in four of six cars, with GCC's). With Microsoft's library the search for the oldest
#: car first, which a set of its own with no shared bucket would have, found no arena of four
#: cars or more in 400 on GitHub's Windows machines; whether the newest first is found there
#: is not known yet: the warning of a search that fails says what order the arenas had.
_STEPS_NEWEST_CAR_FIRST = True
#: The arenas made in search of one with that order, before one is taken as it comes: 30 ms
#: of them where none is found.
_CAR_ORDER_TRIES = 400
#: Of a search that finds none, the arenas whose order its warning tells.
_CAR_ORDERS_TOLD = 12
#: The arenas kept from one try to the next, so that the next one is elsewhere in memory.
_CAR_ORDER_KEPT_ARENAS = 40
_ROCKETSIM_TEAMS = {Team.BLUE: RocketSim.Team.BLUE, Team.ORANGE: RocketSim.Team.ORANGE}
#: RocketSim's hitbox and wheels for each body.
ROCKETSIM_CAR_CONFIGS = {body: getattr(RocketSim.CarConfig, body.name) for body in CarBody}


def check_collision_meshes_folder(folder: Path, expected_manifest: Mapping[str, str]) -> None:
    """Check that ``folder`` holds exactly the soccar mesh files ``expected_manifest`` lists.

    :param folder: a collision-mesh folder, its soccar meshes under ``soccar/``.
    :param expected_manifest: each mesh file's path, relative to ``folder``, and its SHA-256.
    :raises ValueError: a file is missing, extra, changed, or not a mesh RocketSim reads.
    """
    manifest = collision_mesh_manifest(folder)
    if not manifest:
        raise ValueError(f"{folder}: no soccar collision mesh (soccar/*.cmf)")
    missing = sorted(set(expected_manifest) - set(manifest))
    extra = sorted(set(manifest) - set(expected_manifest))
    changed = sorted(p for p in set(manifest) & set(expected_manifest)
                     if manifest[p] != expected_manifest[p])
    if missing or extra or changed:
        raise ValueError(f"{folder}: its mesh files are not the ones its manifest lists "
                         f"(missing {missing}, not listed {extra}, changed {changed})")
    for relative_path in manifest:
        read_collision_mesh_file(Path(folder) / relative_path)


def load_rocketsim(collision_meshes_folder: Path, expected_manifest: Mapping[str, str]) -> None:
    """Load RocketSim with the soccar meshes of ``collision_meshes_folder``, once per process.

    Asking again for the folder already loaded does nothing.

    :param collision_meshes_folder: the folder to load, checked first in full.
    :param expected_manifest: each mesh file's path, relative to the folder, and its SHA-256.
    :raises ValueError: the folder fails its check, or this process loaded another folder.
    """
    global _loaded_collision_meshes_folder
    folder = Path(collision_meshes_folder).resolve()
    if _loaded_collision_meshes_folder is not None:
        if folder != _loaded_collision_meshes_folder:
            raise ValueError(f"RocketSim is loaded with the collision meshes of "
                             f"{_loaded_collision_meshes_folder}, and one process takes one "
                             f"folder: {folder} cannot be loaded as well")
        return
    check_collision_meshes_folder(folder, expected_manifest)
    RocketSim.init(str(folder))
    _loaded_collision_meshes_folder = folder


def new_soccar_arena(tick_rate: float = 120.0) -> RocketSim.Arena:
    """A new, empty soccar arena of the loaded meshes, stepping ``tick_rate`` ticks a second.

    It uses Bullet's own broadphase. RocketSim's grid broadphase spends about a second
    building, first stepping and deleting each arena over a mesh that spans the whole field,
    which every reset would pay; Bullet's costs nothing there, and a tick still takes
    microseconds.
    """
    if _loaded_collision_meshes_folder is None:
        raise ValueError("RocketSim has no collision meshes loaded yet")
    config = RocketSim.ArenaConfig()
    config.use_custom_broadphase = False
    return RocketSim.Arena(RocketSim.GameMode.SOCCAR, tick_rate=tick_rate, config=config)


def _new_arena_with_cars(car_bodies: Mapping[Car, CarBody],
                         before_each: Callable[[CarBody], None] | None = None) -> tuple[
        RocketSim.Arena, dict[Car, RocketSim.Car]]:
    """A new arena that never respawns a car by itself, with a car of its body for each of
    ``car_bodies``, added in their order; ``before_each`` is called before each is."""
    arena = new_soccar_arena(TICKS_PER_SECOND)
    mutator = arena.get_mutator_config()
    mutator.respawn_delay = _NEVER_SECONDS
    arena.set_mutator_config(mutator)
    cars = {}
    for car, body in car_bodies.items():
        if before_each is not None:
            before_each(body)
        cars[car] = arena.add_car(_ROCKETSIM_TEAMS[car.team], ROCKETSIM_CAR_CONFIGS[body])
    return arena, cars


def _later_cars_take_the_pads(arena: RocketSim.Arena, cars: Sequence[RocketSim.Car],
                              pairs: Sequence[Sequence[RocketSim.Car]]) -> bool:
    """Whether ``arena`` steps the second car of each of ``pairs`` after the first.

    Each pair is set in the air over a boost pad of its own, out of each other's reach and of
    any other pad's, every other car of ``cars`` (all the arena's) high above the pads, and the
    arena is stepped a tick: a pad goes to the one of its two cars that is stepped later.
    The cars are left in the air, without boost, and the pads taken: whoever asks sets them.
    """
    pads = arena.get_boost_pads()
    for pad in pads:
        pad.set_state(RocketSim.BoostPadState(is_active=True, cooldown=0.0))
    for index, car in enumerate(cars):                     # Above every pad, 400 uu apart.
        car.set_state(RocketSim.CarState(
            pos=RocketSim.Vec(400.0 * (index - len(cars) / 2), 0.0, 1000.0), boost=0.0))
        car.set_controls(RocketSim.CarControls())
    for (earlier, later), pad in zip(pairs, pads, strict=False):
        spot = pad.get_pos()
        for car, x in ((earlier, spot.x - 100.0), (later, spot.x + 100.0)):
            car.set_state(RocketSim.CarState(
                pos=RocketSim.Vec(x, spot.y, spot.z + 40.0), boost=0.0))
    arena.step(1)
    return not any(earlier.get_state().boost > 0.0 or later.get_state().boost == 0.0
                   for earlier, later in pairs)


def _steps_cars_in(arena: RocketSim.Arena, order: Sequence[RocketSim.Car]) -> bool:
    """Whether ``arena`` steps its cars in ``order``, which names them all: each car is asked
    about with the next of ``order``, the pairs from the first car in one tick and those from
    the second in another (:func:`_later_cars_take_the_pads`)."""
    for first in (0, 1):
        pairs = [order[index:index + 2] for index in range(first, len(order) - 1, 2)]
        if pairs and not _later_cars_take_the_pads(arena, order, pairs):
            return False
    return True


def _stepping_order(arena: RocketSim.Arena, cars: Sequence[RocketSim.Car]) -> list[int]:
    """The order ``arena`` steps ``cars`` in (all its cars, oldest first), as their places in
    ``cars``: ``[2, 1, 0]`` steps the newest of three first. Found by asking about two cars
    at a time, which takes a tick each."""
    def before(one: int, other: int) -> int:
        return -1 if _later_cars_take_the_pads(arena, cars, [(cars[one], cars[other])]) else 1

    return sorted(range(len(cars)), key=functools.cmp_to_key(before))


def _arena_of_fixed_car_order(car_bodies: Mapping[Car, CarBody]) -> tuple[
        RocketSim.Arena, dict[Car, RocketSim.Car], bool]:
    """A new arena with a car for each of ``car_bodies`` that steps them in the one order every
    arena here has (:data:`_STEPS_NEWEST_CAR_FIRST`), and whether it does: after
    :data:`_CAR_ORDER_TRIES` arenas without one, the last is given as it is, with a warning.

    Every arena tried is made the same way and asked the same way, so those that are given
    have the same past. Between tries the cars are only elsewhere in memory, which is what
    their order hangs on: the arenas tried before are kept until one is found, and cars are
    added to the last of them between this one's.
    """
    kept: list[tuple[RocketSim.Arena, list[RocketSim.Car]]] = []
    shifts = random.Random(0)                              # Its own: no other draw moves.
    seen: list[str] = []

    def shift(body: CarBody) -> None:
        """Up to three cars more in the arena tried last: the next car is further on."""
        arena_then, cars_then = kept[-1]
        for _ in range(shifts.randrange(4)):
            cars_then.append(arena_then.add_car(RocketSim.Team.BLUE,
                                                ROCKETSIM_CAR_CONFIGS[body]))

    for _ in range(_CAR_ORDER_TRIES):
        arena, cars = _new_arena_with_cars(car_bodies, shift if kept else None)
        order = list(cars.values())
        if _STEPS_NEWEST_CAR_FIRST:
            order.reverse()
        if _steps_cars_in(arena, order):
            return arena, cars, True
        if len(seen) < _CAR_ORDERS_TOLD:
            seen.append("".join(map(str, _stepping_order(arena, list(cars.values())))))
        if len(kept) >= _CAR_ORDER_KEPT_ARENAS:
            del kept[:-1]
        kept.append((arena, list(cars.values())))
    warnings.warn(
        f"no arena of {_CAR_ORDER_TRIES} steps its {len(car_bodies)} cars in the order every "
        "arena of soccar-gym is made with: this match may not replay step for step from its "
        f"seed and its controls (the first arenas stepped them, 0 the oldest: {' '.join(seen)})",
        RuntimeWarning, stacklevel=4)
    return arena, cars, False


class SoccarArena:
    """A soccar arena: the ball and ``team_size`` cars a team, stepped a tick at a time.

    The cars and the ball are only ever placed by setting their state. RocketSim's own kickoff
    and respawn draw from a clock-seeded random generator, so this arena never lets it run
    either; whoever drives it picks the spots.

    :param team_size: cars a team, at most one per kickoff spot.
    :param car_bodies: the body of each car that does not keep its default one
        (:func:`~soccar_gym.match.match_car_bodies`).
    :raises ValueError: ``team_size`` is not a whole number from 1 to the kickoff spots, or a
        body is chosen for a car the match does not have.
    :ivar cars: its cars, blue's then orange's (:func:`~soccar_gym.match.match_cars`).
    :ivar car_bodies: each car's body.
    :ivar steps_cars_in_fixed_order: whether RocketSim steps its cars in the one order every
        arena of this class has, which a match needs to replay from its seed and its controls
        (:data:`_STEPS_NEWEST_CAR_FIRST`). False, after a warning, where no arena with it
        could be made.
    """

    def __init__(self, team_size: int = 1,
                 car_bodies: Mapping[Car, CarBody] | None = None) -> None:
        if (isinstance(team_size, bool) or not isinstance(team_size, int)
                or not 1 <= team_size <= KICKOFF_SPOT_COUNT):
            raise ValueError(f"team_size {team_size!r}: a whole number of cars a team, from 1 to "
                             f"{KICKOFF_SPOT_COUNT}, one per kickoff spot")
        self.cars = match_cars(team_size)
        self.car_bodies = match_car_bodies(team_size, car_bodies)
        self._arena, self._rocketsim_cars, self.steps_cars_in_fixed_order = (
            _arena_of_fixed_car_order({car: self.car_bodies[car] for car in self.cars}))
        mutator = self._arena.get_mutator_config()
        self._spawn_boost = mutator.car_spawn_boost_amount
        self._boost_used_per_second = mutator.boost_used_per_second
        self._goal_line_y = mutator.goal_base_threshold_y + mutator.ball_radius
        self._pads = self._arena.get_boost_pads()
        self._ball_predictor: RocketSim.BallPredictor | None = None
        self._demolished = dict.fromkeys(self.cars, False)
        # Asking for the order left the cars in the air and the pads taken.
        self.place_for_kickoff(range(team_size))

    @property
    def ball(self) -> RocketSim.BallState:
        """The ball's state."""
        return self._arena.ball.get_state()

    @property
    def tick_count(self) -> int:
        """The ticks the arena has stepped, which RocketSim dates a car's latest ball hit by."""
        return self._arena.tick_count

    def car(self, car: Car) -> RocketSim.CarState:
        """``car``'s state."""
        return self._rocketsim_cars[car].get_state()

    def pads_active(self) -> tuple[bool, ...]:
        """For each boost pad, in RocketSim's order, whether it can be picked up."""
        return tuple(pad.get_state().is_active for pad in self._pads)

    def pad_cooldowns(self) -> tuple[float, ...]:
        """For each boost pad, in RocketSim's order, the seconds until it can be picked up."""
        return tuple(pad.get_state().cooldown for pad in self._pads)

    def predict_ball(self, count: int, ticks_apart: int) -> list[RocketSim.BallState]:
        """The ball's ``count`` coming states, ``ticks_apart`` ticks apart, with nothing but
        the arena in its way: no car touches it."""
        if self._ball_predictor is None:
            self._ball_predictor = RocketSim.BallPredictor(RocketSim.GameMode.SOCCAR,
                                                           tick_rate=TICKS_PER_SECOND)
        return self._ball_predictor.get_ball_prediction(self._arena.ball.get_state(), 0,
                                                        count, ticks_apart)

    def warm_ball_prediction(self) -> None:
        """Pay now what the first :meth:`predict_ball` of a moving ball costs: RocketSim's
        predictor takes 0.2 s to make and 0.5 s more the first time its ball meets the
        arena. A match played at its own speed would stop for that long in its first
        kickoff."""
        self.predict_ball(1, 1)
        thrown = RocketSim.BallState(pos=RocketSim.Vec(0, 0, 500),
                                     vel=RocketSim.Vec(1500, 2000, 600))
        self._ball_predictor.get_ball_prediction(thrown, 0, 240, 2)

    def pad_spots(self) -> tuple[tuple[tuple[float, float, float], bool], ...]:
        """Each boost pad's position (uu) and whether it is big, in RocketSim's order."""
        return tuple((pad.get_pos().as_tuple(), pad.is_big) for pad in self._pads)

    def place_for_kickoff(self, spots: Sequence[int]) -> None:
        """Set up a kickoff: each team's car number n at kickoff spot ``spots[n - 1]`` (mirrored
        for orange) with the spawn boost, the ball at rest at the centre, and every boost pad up.

        :raises ValueError: ``spots`` are not as many different kickoff spots as a team's cars.
        """
        team_size = len(self.cars) // 2
        if (len(spots) != team_size or len(set(spots)) != team_size
                or not all(0 <= spot < KICKOFF_SPOT_COUNT for spot in spots)):
            raise ValueError(f"kickoff spots {list(spots)}: {team_size} different ones, each "
                             f"from 0 to {KICKOFF_SPOT_COUNT - 1}")
        for car in self.cars:
            x, y, yaw = RocketSim.RLConst.CAR_SPAWN_LOCATIONS_SOCCAR[spots[car.number - 1]]
            self._place_car(car, x, y, RocketSim.RLConst.CAR_SPAWN_REST_Z, yaw, on_ground=True)
        self._arena.ball.set_state(RocketSim.BallState())
        for pad in self._pads:
            pad.set_state(RocketSim.BoostPadState(is_active=True, cooldown=0.0))

    def remove_ball(self) -> None:
        """Take the ball out of play: at rest behind a corner wall, until the next kickoff."""
        self._arena.ball.set_state(RocketSim.BallState(pos=RocketSim.Vec(*BALL_PARKING_POSITION)))

    def respawn(self, car: Car, spot: int) -> None:
        """Bring ``car`` back at respawn spot ``spot`` (mirrored for orange), with the spawn
        boost."""
        x, y, yaw = RocketSim.RLConst.CAR_RESPAWN_LOCATIONS_SOCCAR[spot]
        self._place_car(car, x, y, RocketSim.RLConst.CAR_RESPAWN_Z, yaw, on_ground=False)

    def place_ball(self, position: Sequence[float], velocity: Sequence[float] = (0.0, 0.0, 0.0),
                   angular_velocity: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        """Set the ball at ``position`` (uu) with ``velocity`` (uu/s) and ``angular_velocity``
        (rad/s). Without velocity it stays there, in the air too, until a car touches it."""
        self._arena.ball.set_state(RocketSim.BallState(
            pos=RocketSim.Vec(*position), vel=RocketSim.Vec(*velocity),
            ang_vel=RocketSim.Vec(*angular_velocity)))

    def place_car(self, car: Car, position: Sequence[float], yaw: float = 0.0,
                  pitch: float = 0.0, roll: float = 0.0,
                  velocity: Sequence[float] = (0.0, 0.0, 0.0),
                  angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
                  boost: float | None = None, jumped_ago: float | None = None) -> None:
        """Set ``car`` at ``position`` (uu), turned by ``yaw``, ``pitch`` and ``roll`` (rad),
        as given: nothing is mirrored for orange.

        :param boost: 0 to 100; None for the spawn boost.
        :param jumped_ago: for a car set in the air, the seconds since it jumped. RocketSim
            takes a car set in the air for one that never jumped, which keeps its dodge until
            it lands; with this, the car has what is left to one that jumped so long ago.
        """
        on_wheels = jumped_ago is None and position[2] <= RocketSim.RLConst.CAR_SPAWN_REST_Z + 10
        state = RocketSim.CarState(
            pos=RocketSim.Vec(*position), vel=RocketSim.Vec(*velocity),
            ang_vel=RocketSim.Vec(*angular_velocity),
            rot_mat=RocketSim.Angle(yaw, pitch, roll).as_rot_mat(),
            boost=self._spawn_boost if boost is None else boost, is_on_ground=on_wheels)
        if jumped_ago is not None:
            state.has_jumped = True
            state.air_time_since_jump = jumped_ago
            state.air_time = jumped_ago
        self._rocketsim_cars[car].set_state(state)
        self._demolished[car] = False

    def hold_out(self, car: Car) -> None:
        """Keep ``car`` out of play for good, as a demolished car that never comes back:
        nothing touches it, and it changes nothing of what the others do."""
        self._rocketsim_cars[car].set_state(RocketSim.CarState(
            is_demoed=True, demo_respawn_timer=_NEVER_SECONDS))
        self._demolished[car] = True

    def set_pads(self, active: bool) -> None:
        """Put every boost pad up, or take them all away for good."""
        state = (RocketSim.BoostPadState(is_active=True, cooldown=0.0) if active
                 else RocketSim.BoostPadState(is_active=False, cooldown=_NEVER_SECONDS))
        for pad in self._pads:
            pad.set_state(state)

    def set_boost_use(self, unlimited: bool) -> None:
        """Whether boosting uses boost up, as it does in a match, or none at all."""
        mutator = self._arena.get_mutator_config()
        mutator.boost_used_per_second = 0.0 if unlimited else self._boost_used_per_second
        self._arena.set_mutator_config(mutator)

    def set_controls(self, car: Car, controls: Controls) -> None:
        """The controls ``car`` takes from the next tick on."""
        self._rocketsim_cars[car].set_controls(RocketSim.CarControls(
            throttle=controls.throttle, steer=controls.steer, pitch=controls.pitch,
            yaw=controls.yaw, roll=controls.roll, jump=controls.jump, boost=controls.boost,
            handbrake=controls.handbrake))

    def tick(self) -> TickEvents:
        """Step one tick, and say what happened in it."""
        self._arena.step(1)
        touched, demolished = [], []
        for car in self.cars:
            state = self._rocketsim_cars[car].get_state()
            hit = state.ball_hit_info
            if hit.is_valid and hit.tick_count_when_hit == self._arena.tick_count - 1:
                touched.append(car)
            if state.is_demoed and not self._demolished[car]:
                demolished.append(car)
            self._demolished[car] = state.is_demoed
        position = self._arena.ball.get_state().pos
        goal = None
        if abs(position.y) > self._goal_line_y:
            goal = Team.BLUE if position.y > 0 else Team.ORANGE
        return TickEvents(goal=goal, touched=tuple(touched), demolished=tuple(demolished),
                          ball_on_ground=position.z <= BALL_ON_GROUND_MAXIMUM_Z)

    def _place_car(self, car: Car, x: float, y: float, z: float, yaw: float,
                   on_ground: bool) -> None:
        if car.team is Team.ORANGE:
            x, y, yaw = -x, -y, yaw + math.pi
        self._rocketsim_cars[car].set_state(RocketSim.CarState(
            pos=RocketSim.Vec(x, y, z), rot_mat=RocketSim.Angle(yaw, 0, 0).as_rot_mat(),
            boost=self._spawn_boost, is_on_ground=on_ground))
        self._demolished[car] = False
