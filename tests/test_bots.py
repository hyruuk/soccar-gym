"""The bots a match can name: what an RLBot bot reads of a match, and Beast from the East at
the wheel."""

import math
import subprocess
import sys

import numpy as np
import pytest
import RocketSim as rs

from soccar_gym.bots import BOT_NAMES, make_driver
from soccar_gym.bots.beast.utility.vec import Vec3, euler_to_rotation
from soccar_gym.bots.rlbot import (AirState, MatchPhase, ball_prediction, controls_from,
                                   ControllerState, field_info, game_packet)
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.env import SoccarEnv
from soccar_gym.match import COUNTDOWN_TICKS, TICKS_PER_SECOND, Car, Team
from soccar_gym.simulation import MatchSimulation

BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
TICKS_PER_STEP = 2
COUNTDOWN_STEPS = COUNTDOWN_TICKS // TICKS_PER_STEP


def _simulation(bots, client_cars=(), seed=3, team_size=1, seconds=300):
    return MatchSimulation(team_size, seconds * TICKS_PER_SECOND, TICKS_PER_STEP, client_cars,
                           np.random.default_rng(seed), bots=bots)


def _view(simulation):
    """The view the simulation's bots get at its next step."""
    seen = []
    driver = next(iter(simulation._drivers.values()))
    controls = driver.controls
    driver.controls = lambda view: seen.append(view) or controls(view)
    simulation.step({car: NO_CONTROLS for car in simulation._client_cars})
    driver.controls = controls
    return seen[0]


def test_a_car_without_a_named_bot_gets_the_chaser_and_a_clients_car_none():
    simulation = _simulation({ORANGE: "beast"}, client_cars=(BLUE,))
    assert simulation.bots == {ORANGE: "beast"}
    assert _simulation({}, team_size=2).bots == dict.fromkeys(
        [BLUE, Car(Team.BLUE, 2), ORANGE, Car(Team.ORANGE, 2)], "chaser")


def test_a_bot_that_is_not_one_or_for_a_car_without_a_bot_is_refused():
    with pytest.raises(ValueError, match="one of"):
        _simulation({ORANGE: "nexto"})
    with pytest.raises(ValueError, match="no client drives"):
        _simulation({BLUE: "beast"}, client_cars=(BLUE,))
    with pytest.raises(ValueError, match="one of"):
        make_driver("psyonix", BLUE, (BLUE, ORANGE))
    assert set(BOT_NAMES) == {"chaser", "beast"}


def test_the_packet_names_the_players_in_the_matchs_order_with_rlbots_teams_and_phases():
    simulation = _simulation({ORANGE: "beast"}, client_cars=(BLUE,))
    view = _view(simulation)
    packet = game_packet(view)
    assert [(player.name, player.team) for player in packet.players] == [("blue1", 0),
                                                                         ("orange1", 1)]
    assert packet.match_info.match_phase is MatchPhase.Countdown
    assert packet.players[0].physics.location.y < 0 < packet.players[1].physics.location.y
    assert packet.players[0].boost == pytest.approx(100 / 3)
    assert all(player.air_state is AirState.OnGround and player.dodge_timeout == -1
               and player.demolished_timeout == -1 for player in packet.players)
    assert len(packet.boost_pads) == len(field_info(view).boost_pads) == 34
    assert sum(pad.is_full_boost for pad in field_info(view).boost_pads) == 6
    for _ in range(COUNTDOWN_STEPS):
        simulation.step({BLUE: NO_CONTROLS})
    assert game_packet(_view(simulation)).match_info.match_phase is MatchPhase.Kickoff


@pytest.mark.parametrize("yaw, pitch, roll", [(0.3, 0.0, 0.0), (-2.0, 0.4, 0.0),
                                              (1.1, -0.5, 0.7), (3.0, 0.2, -2.5)])
def test_a_bot_reads_a_cars_rotation_as_rocketsim_holds_it(yaw, pitch, roll):
    """Beast turns RLBot's pitch, yaw and roll into the car's axes. The one it calls left is
    RocketSim's right: the same numbers, in Rocket League's left-handed world."""
    simulation = _simulation({ORANGE: "beast"}, client_cars=(BLUE,))
    rocketsim_car = simulation._arena._rocketsim_cars[ORANGE]
    state = rocketsim_car.get_state()
    state.rot_mat = rs.Angle(yaw, pitch, roll).as_rot_mat()
    rocketsim_car.set_state(state)
    rotation = game_packet(_view(simulation)).players[1].physics.rotation
    axes = euler_to_rotation(Vec3(rotation.pitch, rotation.yaw, rotation.roll))
    held = rocketsim_car.get_state().rot_mat
    for column, expected in ((0, held.forward), (1, held.right), (2, held.up)):
        got = axes.col(column)
        assert (got.x, got.y, got.z) == pytest.approx(expected.as_tuple(), abs=1e-4)


def test_a_jump_starts_the_clock_a_car_can_dodge_in():
    simulation = _simulation({ORANGE: "chaser"}, client_cars=(BLUE,))
    for _ in range(COUNTDOWN_STEPS):
        simulation.step({BLUE: NO_CONTROLS})
    for _ in range(6):
        simulation.step({BLUE: Controls(jump=True)})
    for _ in range(12):
        simulation.step({BLUE: NO_CONTROLS})
    player = game_packet(_view(simulation)).players[0]
    assert player.air_state is not AirState.OnGround
    assert 0 < player.dodge_timeout < 1.25


def test_the_balls_path_ahead_starts_at_the_ball_and_follows_rocketsim():
    simulation = _simulation({ORANGE: "beast"}, client_cars=(BLUE,))
    simulation._arena._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, 800),
                                                         vel=rs.Vec(300, 900, 0)))
    view = _view(simulation)
    path = ball_prediction(view, 360, 2)
    assert len(path.slices) == 360
    assert path.slices[-1].game_seconds - path.slices[0].game_seconds == pytest.approx(359 / 60)
    first, later = path.slices[0].physics.location, path.slices[59].physics
    assert (first.x, first.y, first.z) == pytest.approx(view.ball.pos.as_tuple(), abs=30)
    assert later.location.y > 600 and later.location.z < 700      # on its way, and falling


def test_controls_a_bot_gives_are_kept_within_a_controllers_range():
    controls = controls_from(ControllerState(throttle=3.0, steer=-7.0, pitch=math.nan, jump=1))
    assert controls == Controls(throttle=1.0, steer=-1.0, pitch=0.0, jump=True)


def test_beast_waits_out_a_countdown_then_drives_at_the_kickoff():
    simulation = _simulation({ORANGE: "beast"}, client_cars=(BLUE,))
    for _ in range(COUNTDOWN_STEPS):
        simulation.step({BLUE: NO_CONTROLS})
        assert simulation.snapshot().car(ORANGE).controls == NO_CONTROLS
    for _ in range(90):
        simulation.step({BLUE: NO_CONTROLS})
    car = simulation.snapshot().car(ORANGE)
    assert car.controls.throttle == 1.0 and car.velocity[1] < -1000


def test_beast_beats_the_chaser():
    simulation = _simulation({BLUE: "chaser", ORANGE: "beast"}, seed=2, seconds=120)
    while not simulation.has_ended:
        simulation.step({})
    score = simulation.snapshot().match.score
    assert score[Team.ORANGE] >= score[Team.BLUE] + 3


def test_a_1v1_against_beast_replays():
    def played():
        env = SoccarEnv(match_seconds=30, bots={"orange1": "beast"})
        env.reset(seed=11)
        observations = []
        action = np.zeros(env.action_space.shape, np.int8)
        action[[0, 7]] = 1                                     # throttle and boost
        for _ in range(60 * 12):
            observations.append(env.step(action)[0])
        return np.array(observations)

    assert np.array_equal(played(), played())


def test_the_env_names_its_bots_and_refuses_ones_it_does_not_have():
    assert SoccarEnv().provenance()["bots"] == {"orange1": "chaser"}
    env = SoccarEnv(team_size=2, bots={"orange2": "beast"})
    assert env.provenance()["bots"] == {"blue2": "chaser", "orange1": "chaser",
                                        "orange2": "beast"}
    with pytest.raises(ValueError, match="not a car a bot drives"):
        SoccarEnv(bots={"blue1": "beast"})
    with pytest.raises(ValueError, match="not one of"):
        SoccarEnv(bots={"orange1": "nexto"})


_WITHOUT_RLBOTS_MESSAGES = """
import sys
sys.modules["rlbot_flatbuffers"] = None
import numpy as np
from soccar_gym.env import SoccarEnv
env = SoccarEnv(bots={"orange1": "beast"})
env.reset(seed=1)
env.step(np.zeros(env.action_space.shape, np.int8))
try:
    import soccar_gym.bots.rlbot_host
except ImportError as error:
    print(error)
"""


def test_a_match_needs_none_of_rlbots_packages_and_the_host_says_which_it_needs():
    result = subprocess.run([sys.executable, "-c", _WITHOUT_RLBOTS_MESSAGES],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "install soccar-gym[rlbot]" in result.stdout
