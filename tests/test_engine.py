"""The arena: kickoffs of one, two and three cars a team, the ball out of play, demolitions and
respawns, and each tick's events."""

import math

import pytest
import RocketSim as rs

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
    assert arena.car_bodies == {BLUE: CarBody.OCTANE, ORANGE: body}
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
