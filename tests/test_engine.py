"""The arena: kickoffs of one, two and three cars a team, the ball out of play, demolitions and
respawns, and each tick's events."""

import math
import sys

import pytest
import RocketSim as rs

from soccar_gym import engine
from soccar_gym.controls import Controls
from soccar_gym.engine import (BALL_PARKING_POSITION, KICKOFF_SPOT_COUNT, RESPAWN_SPOT_COUNT,
                                  SoccarArena)
from soccar_gym.match import Car, CarBody, Team, match_cars

BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
FULL_SPEED = Controls(throttle=1, boost=True)


def _ticks(arena, count):
    return [arena.tick() for _ in range(count)]


@pytest.mark.parametrize("spot", range(KICKOFF_SPOT_COUNT))
def test_a_kickoff_faces_mirrored_cars_at_a_ball_that_waits_for_a_touch(spot):
    arena = SoccarArena()
    arena.place_for_kickoff((spot,))
    blue, orange = arena.car(BLUE), arena.car(ORANGE)
    assert (orange.pos.x, orange.pos.y) == pytest.approx((-blue.pos.x, -blue.pos.y))
    assert blue.pos.y < 0 and blue.boost == pytest.approx(100 / 3, abs=0.01)
    for car in (blue, orange):
        assert car.rot_mat.forward.x * -car.pos.x + car.rot_mat.forward.y * -car.pos.y > 0
    events = _ticks(arena, 240)
    assert not any(event.touched or event.goal or event.demolished for event in events)
    assert arena.ball.pos.as_tuple() == pytest.approx((0, 0, rs.RLConst.BALL_REST_Z))
    assert all(arena.car(car).wheels_with_contact == (True,) * 4 for car in arena.cars)
    assert all(arena.pads_active()) and len(arena.pads_active()) == 34


@pytest.mark.parametrize("spots", [(0, 1), (4, 2), (3, 0, 4), (1, 2, 3)])
def test_a_team_kickoff_puts_each_car_at_its_spot_mirrored_for_orange(spots):
    arena = SoccarArena(team_size=len(spots))
    arena.place_for_kickoff(spots)
    for car in arena.cars:
        x, y, _ = rs.RLConst.CAR_SPAWN_LOCATIONS_SOCCAR[spots[car.number - 1]]
        side = 1 if car.team is Team.BLUE else -1
        assert (arena.car(car).pos.x, arena.car(car).pos.y) == pytest.approx((side * x, side * y))
    events = _ticks(arena, 240)
    assert not any(event.touched or event.goal or event.demolished for event in events)
    assert all(arena.car(car).wheels_with_contact == (True,) * 4 for car in arena.cars)


@pytest.mark.parametrize("team_size, spots", [(2, (0,)), (2, (1, 1)), (1, (5,)), (3, (0, 1, -1))])
def test_kickoff_spots_that_are_not_one_each_are_refused(team_size, spots):
    with pytest.raises(ValueError, match="kickoff spots"):
        SoccarArena(team_size).place_for_kickoff(spots)


@pytest.mark.parametrize("team_size", [0, 6, 1.5, True])
def test_team_sizes_beyond_the_kickoff_spots_are_refused(team_size):
    with pytest.raises(ValueError, match="team_size"):
        SoccarArena(team_size)


def test_a_touch_is_an_event_of_the_tick_it_happens_in():
    arena = SoccarArena()
    arena.place_for_kickoff((4,))
    arena.set_controls(BLUE, FULL_SPEED)
    for _ in range(360):
        events = arena.tick()
        if events.touched:
            break
    assert events.touched == (BLUE,)
    assert arena.ball.vel.y > 500


@pytest.mark.parametrize("direction, team", [(1, Team.BLUE), (-1, Team.ORANGE)])
def test_a_goal_is_an_event_for_the_team_that_scored(direction, team):
    arena = SoccarArena()
    arena.place_for_kickoff((0,))
    arena._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, direction * 4500, 93.15),
                                             vel=rs.Vec(0, direction * 2000, 0)))
    goals = [event.goal for event in _ticks(arena, 120) if event.goal]
    assert goals and set(goals) == {team}


def test_a_removed_ball_stays_out_of_every_cars_reach():
    arena = SoccarArena()
    arena.place_for_kickoff((0,))
    arena.remove_ball()
    arena.set_controls(BLUE, Controls(throttle=1, boost=True, steer=0.2))
    arena.set_controls(ORANGE, Controls(throttle=1, steer=-0.4, jump=True))
    events = _ticks(arena, 3 * 120)
    assert not any(event.touched or event.goal or event.ball_on_ground for event in events)
    assert arena.ball.pos.as_tuple() == pytest.approx(BALL_PARKING_POSITION)


def _demolish_orange(arena):
    arena._rocketsim_cars[BLUE].set_state(rs.CarState(
        pos=rs.Vec(0, -1500, 17), vel=rs.Vec(0, 2290, 0),
        rot_mat=rs.Angle(math.pi / 2, 0, 0).as_rot_mat(), boost=100))
    arena._rocketsim_cars[ORANGE].set_state(rs.CarState(pos=rs.Vec(0, 0, 17)))
    arena.set_controls(BLUE, FULL_SPEED)
    return [event.demolished for event in _ticks(arena, 120) if event.demolished]


@pytest.mark.parametrize("spot", range(RESPAWN_SPOT_COUNT))
def test_a_demolished_car_stays_out_until_respawned_at_a_spot(spot):
    arena = SoccarArena()
    arena.place_for_kickoff((0,))
    assert _demolish_orange(arena) == [(ORANGE,)]
    _ticks(arena, 5 * 120)
    assert arena.car(ORANGE).is_demoed
    arena.respawn(ORANGE, spot)
    x, y, _ = rs.RLConst.CAR_RESPAWN_LOCATIONS_SOCCAR[spot]
    _ticks(arena, 120)
    car = arena.car(ORANGE)
    assert not car.is_demoed and car.wheels_with_contact == (True,) * 4
    assert (car.pos.x, car.pos.y) == pytest.approx((-x, -y), abs=5)
    assert _demolish_orange(arena) == [(ORANGE,)]


def test_up_to_three_a_team_every_car_has_a_body_of_its_own_and_blues_first_an_octane():
    arena = SoccarArena(team_size=3)
    assert set(arena.car_bodies.values()) == set(CarBody)
    assert arena.car_bodies[BLUE] is CarBody.OCTANE
    assert list(SoccarArena().car_bodies.values()) == [CarBody.OCTANE, CarBody.DOMINUS]


@pytest.mark.parametrize("body", CarBody)
def test_a_car_given_a_body_has_rocket_leagues_hitbox_for_it(body):
    arena = SoccarArena(car_bodies={ORANGE: body})
    assert arena.car_bodies[ORANGE] is body
    config = arena._rocketsim_cars[ORANGE].get_config()
    expected = rs.CarConfig(getattr(rs.CarConfig, body.name))
    assert config.hitbox_size.as_tuple() == expected.hitbox_size.as_tuple()
    assert (config.back_wheels.wheel_radius, config.front_wheels.wheel_radius) == (
        expected.back_wheels.wheel_radius, expected.front_wheels.wheel_radius)


def test_bodies_change_how_cars_drive():
    """From the same kickoff and the same controls, a Merc is not where an Octane is."""
    def after_a_second(body):
        arena = SoccarArena(car_bodies={BLUE: body})
        arena.place_for_kickoff([0])
        arena.set_controls(BLUE, Controls(throttle=1, steer=1, boost=True))
        _ticks(arena, 120)
        return arena.car(BLUE).pos.as_tuple()

    assert after_a_second(CarBody.OCTANE) == after_a_second(CarBody.OCTANE)
    assert after_a_second(CarBody.MERC) != after_a_second(CarBody.OCTANE)


@pytest.mark.parametrize("car_bodies", [{Car(Team.BLUE, 2): CarBody.MERC}, {BLUE: "merc"}])
def test_a_body_for_a_car_the_match_does_not_have_or_that_is_no_body_is_refused(car_bodies):
    with pytest.raises(ValueError, match="car bodies"):
        SoccarArena(car_bodies=car_bodies)


def test_every_car_of_the_largest_match_has_a_body():
    assert len(SoccarArena(KICKOFF_SPOT_COUNT).car_bodies) == len(match_cars(KICKOFF_SPOT_COUNT))


def _stepping_order(arena):
    """The order every arena is to step its cars in, as RocketSim's cars."""
    order = [arena._rocketsim_cars[car] for car in arena.cars]
    return order[::-1] if engine._STEPS_NEWEST_CAR_FIRST else order


#: Windows: whether arenas with the order are found there is read from GitHub's runs, since
#: nobody has tried it on a Windows computer. A run that passes shows as XPASS.
_ORDER_NOT_SEEN_ON_WINDOWS = pytest.mark.xfail(
    sys.platform == "win32", strict=False,
    reason="with Microsoft's library no arena of four cars or more was found in the order "
           "searched for before; the order searched for now has not run there yet")


@_ORDER_NOT_SEEN_ON_WINDOWS
def test_the_order_an_arena_steps_its_cars_in_can_be_read():
    arena = SoccarArena(3)
    cars = [arena._rocketsim_cars[car] for car in arena.cars]
    assert engine._stepping_order(arena._arena, cars) == [5, 4, 3, 2, 1, 0]


@_ORDER_NOT_SEEN_ON_WINDOWS
@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_every_arena_steps_its_cars_in_the_same_order(team_size):
    # RocketSim steps an arena's cars in the order of a hash set of their addresses, and a
    # tick depends on it: where two cars are over one boost pad, the later one takes it.
    arenas = [SoccarArena(team_size) for _ in range(12)]    # Kept: each elsewhere in memory.
    assert all(arena.steps_cars_in_fixed_order for arena in arenas)
    for arena in arenas:
        order = _stepping_order(arena)
        assert engine._steps_cars_in(arena._arena, order)
        for index in range(len(order) - 1):                 # No other order passes for it.
            swapped = [*order[:index], order[index + 1], order[index], *order[index + 2:]]
            assert not engine._steps_cars_in(arena._arena, swapped)


def test_a_new_arena_is_set_for_a_kickoff_whatever_asking_for_its_order_left():
    arena = SoccarArena(3)
    assert all(arena.pads_active()) and not any(arena.pad_cooldowns())
    assert arena.ball.pos.as_tuple()[:2] == (0, 0) and arena.ball.vel.as_tuple() == (0, 0, 0)
    for car in arena.cars:
        state = arena.car(car)
        assert state.pos.z == rs.RLConst.CAR_SPAWN_REST_Z and state.vel.as_tuple() == (0, 0, 0)
        assert state.boost == pytest.approx(100 / 3, abs=0.01) and not state.is_demoed


def test_an_arena_without_the_order_is_given_with_a_warning(monkeypatch):
    monkeypatch.setattr(engine, "_CAR_ORDER_TRIES", 3)
    asked = []
    monkeypatch.setattr(engine, "_steps_cars_in",
                        lambda arena, order: asked.append(len(order)) and False)
    # The warning tells the order the arenas it tried had, for whoever reads it.
    with pytest.warns(RuntimeWarning, match=r"no arena of 3 steps its 4 cars in the order .* "
                                            r"may not replay step for step .*\(the first "
                                            r"arenas stepped them, 0 the oldest: \d{4} \d{4} "
                                            r"\d{4}\)"):
        arena = SoccarArena(2)
    assert asked == [4, 4, 4] and not arena.steps_cars_in_fixed_order
    arena.place_for_kickoff((0, 1))
    assert not arena.tick().touched


@_ORDER_NOT_SEEN_ON_WINDOWS
def test_arenas_given_the_same_controls_play_the_same_3v3():
    # Six cars sent at the ball meet around it, wheels on each other's roofs: what RocketSim
    # makes of it hangs on the order it steps them in.
    def played(arena, ticks):
        arena.place_for_kickoff((0, 1, 2))
        states = []
        for tick in range(ticks):
            for index, car in enumerate(arena.cars):
                state = arena.car(car)
                to_ball = math.atan2(arena.ball.pos.y - state.pos.y,
                                     arena.ball.pos.x - state.pos.x)
                turn = (to_ball - state.rot_mat.as_angle().yaw + math.pi) % math.tau - math.pi
                arena.set_controls(car, Controls(
                    throttle=1, steer=max(-1.0, min(1.0, 2 * turn)), boost=tick % 3 == 0,
                    jump=(tick + 40 * index) % 240 < 12))
            arena.tick()
            states.append(tuple((arena.car(car).pos.as_tuple(), arena.car(car).vel.as_tuple(),
                                 arena.car(car).boost) for car in arena.cars))
        return states

    arenas = [SoccarArena(3) for _ in range(8)]
    first, *others = [played(arena, 1800) for arena in arenas]
    assert all(other == first for other in others)

