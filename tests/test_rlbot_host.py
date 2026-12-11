"""The host of RLBot's bots: a match as RLBot's messages tell it, and bots written on RLBot's
own Python interface playing through the host, each a program of its own."""

import itertools
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import RocketSim as rs

from soccar_gym.bots.rlbot import controls_from
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.env import SoccarEnv
from soccar_gym.lan.match_log import snapshot_digest
from soccar_gym.match import (COUNTDOWN_TICKS, GOAL_PAUSE_TICKS, RESPAWN_TICKS,
                              TICKS_PER_SECOND, Car, CarBody, Team, match_car_bodies,
                              match_cars)
from soccar_gym.simulation import MatchSimulation, pad_spots

# RLBot's messages are built for Linux x86_64 and for Windows only, and the fixture bot is
# written on RLBot's Python interface, which needs them: elsewhere there is nothing to test.
flat = pytest.importorskip("rlbot_flatbuffers")
pytest.importorskip("rlbot")

import rlbot_fixture_bot as fixture_bot  # noqa: E402
from soccar_gym.bots import cli, store  # noqa: E402
from soccar_gym.bots.check import STEP_SECONDS, check  # noqa: E402
from soccar_gym.bots.registry import resolve  # noqa: E402
from soccar_gym.bots.rlbot_host import RLBotHost  # noqa: E402
from soccar_gym.bots.rlbot_launch import BotFailure, HostedBot  # noqa: E402
from soccar_gym.bots.rlbot_packets import MatchMessages  # noqa: E402

BLUE, ORANGE = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
BLUE2, ORANGE2 = Car(Team.BLUE, 2), Car(Team.ORANGE, 2)
TICKS_PER_STEP = 2
COUNTDOWN_STEPS = COUNTDOWN_TICKS // TICKS_PER_STEP
GOAL_PAUSE_STEPS = GOAL_PAUSE_TICKS // TICKS_PER_STEP
FIXTURE = HostedBot("test/fixture", "Fixture")
FIXTURE_FILE = Path(fixture_bot.__file__)


class _Watcher:
    """A driver that does nothing but keep the views it is asked with."""

    def __init__(self) -> None:
        self.views = []

    def controls(self, view):
        self.views.append(view)
        return NO_CONTROLS


def _simulation(team_size=1, client_cars=(BLUE,), seed=3):
    return MatchSimulation(team_size, 300 * TICKS_PER_SECOND, TICKS_PER_STEP, client_cars,
                           np.random.default_rng(seed))


def _watched_match(bots=None):
    """A 1v1 whose orange car stays put, the messages of that match, and a function that
    plays steps with blue's controls and returns the packet of each step's start."""
    simulation = _simulation()
    watcher = simulation._drivers[ORANGE] = _Watcher()
    messages = MatchMessages(simulation.cars, simulation.car_bodies, pad_spots(),
                             {ORANGE: FIXTURE} if bots is None else bots)

    def play(steps, controls=NO_CONTROLS):
        packets = []
        for _ in range(steps):
            simulation.step({BLUE: controls})
            packets.append(messages.game_packet(watcher.views[-1]))
        return packets

    return simulation, messages, watcher, play


def _shoot_into_oranges_goal(simulation):
    simulation._arena._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 5000, 300),
                                                         vel=rs.Vec(0, 3000, 0)))


# --- The match as RLBot's messages tell it ---

def test_every_car_is_a_custom_bot_with_its_own_id_and_a_program_is_told_its_cars_by_them():
    hive = HostedBot("author/hive", "Hive", hivemind=True)
    messages = MatchMessages(match_cars(2), match_car_bodies(2), pad_spots(),
                             {BLUE2: HostedBot("author/solo", "Solo"), ORANGE: hive,
                              ORANGE2: hive})
    players = messages.match_configuration().player_configurations
    assert all(isinstance(player.variety, flat.CustomBot) for player in players)
    assert [player.team for player in players] == [0, 0, 1, 1]
    assert [player.variety.name for player in players] == ["blue1", "Solo", "Hive", "Hive (2)"]
    assert [player.variety.agent_id for player in players] == [
        "soccar-gym/blue1", "author/solo", "author/hive", "author/hive"]
    assert [player.variety.hivemind for player in players] == [False, False, True, True]
    ids = [player.player_id for player in players]
    assert len(set(ids)) == 4 and 0 not in ids
    told = messages.controllable_team_info([ORANGE, ORANGE2])
    assert told.team == 1
    assert [(car.index, car.identifier) for car in told.controllables] == [(2, ids[2]),
                                                                          (3, ids[3])]
    assert all(players[car.index].team == told.team for car in told.controllables)
    with pytest.raises(ValueError, match="cars of this match"):
        MatchMessages(match_cars(1), match_car_bodies(1), pad_spots(), {BLUE2: FIXTURE})


def test_the_configuration_lets_no_program_set_the_games_state_or_draw_on_it():
    config = _watched_match()[1].match_configuration()
    assert config.enable_state_setting is False
    assert config.enable_rendering == flat.DebugRendering.AlwaysOff
    assert config.game_mode == flat.GameMode.Soccar and config.mutators is not None


def test_the_field_has_two_goals_and_its_pads_go_by_y_then_x():
    field = _watched_match()[1].field_info()
    spots = [(pad.location.y, pad.location.x) for pad in field.boost_pads]
    assert len(spots) == 34 and spots == sorted(spots)
    assert sum(pad.is_full_boost for pad in field.boost_pads) == 6
    blue, orange = field.goals
    assert (blue.team_num, blue.location.y, blue.direction.y) == (0, -5120, 1)
    assert (orange.team_num, orange.location.y, orange.direction.y) == (1, 5120, -1)


def test_a_taken_pads_timer_is_the_seconds_since_its_pickup():
    simulation, messages, _, play = _watched_match()
    spots = pad_spots()
    big = next(pad for pad, (_, is_big) in enumerate(spots) if is_big)
    small = next(pad for pad, (_, is_big) in enumerate(spots) if not is_big)
    simulation._arena._pads[big].set_state(rs.BoostPadState(is_active=False, cooldown=7.5))
    simulation._arena._pads[small].set_state(rs.BoostPadState(is_active=False, cooldown=3.0))
    states = dict(zip([(pad.location.x, pad.location.y)
                       for pad in messages.field_info().boost_pads],
                      play(1)[0].boost_pads, strict=True))
    taken = {spots[big][0][:2]: 10 - 7.5, spots[small][0][:2]: 4 - 3.0}
    for spot, state in states.items():
        if spot in taken:
            assert not state.is_active and state.timer == pytest.approx(taken[spot])
        else:
            assert state.is_active and state.timer == 0


def test_the_players_are_the_matchs_cars_in_its_order_each_with_its_bodys_hitbox():
    simulation = _simulation(team_size=2, client_cars=(BLUE,))
    watcher = _Watcher()
    simulation._drivers = dict.fromkeys(simulation._drivers, watcher)
    messages = MatchMessages(simulation.cars, simulation.car_bodies, pad_spots(),
                             {ORANGE: FIXTURE})
    simulation.step({BLUE: NO_CONTROLS})
    packet = messages.game_packet(watcher.views[0])
    assert [(player.name, player.team) for player in packet.players] == [
        ("blue1", 0), ("blue2", 0), ("Fixture", 1), ("orange2", 1)]
    assert [player.player_id for player in packet.players] == list(messages.player_ids)
    assert all(player.is_bot and player.boost == pytest.approx(100 / 3)
               for player in packet.players)
    assert packet.players[0].physics.location.y < 0 < packet.players[2].physics.location.y
    for player, car in zip(packet.players, simulation.cars, strict=True):
        hitbox = rs.CarConfig(getattr(rs.CarConfig, simulation.car_bodies[car].name)).hitbox_size
        assert (player.hitbox.length, player.hitbox.width,
                player.hitbox.height) == pytest.approx(hitbox.as_tuple())
    assert simulation.car_bodies[BLUE] is not simulation.car_bodies[ORANGE]
    assert CarBody.OCTANE in simulation.car_bodies.values()


def test_a_goal_takes_the_ball_away_until_the_countdown_and_the_clock_never_goes_back():
    simulation, _, _, play = _watched_match()
    packets = play(COUNTDOWN_STEPS + 1)
    _shoot_into_oranges_goal(simulation)
    packets += play(GOAL_PAUSE_STEPS + COUNTDOWN_STEPS + 20)
    phases = [packet.match_info.match_phase for packet in packets]
    assert [phase for phase, _ in itertools.groupby(phases)] == [
        flat.MatchPhase.Countdown, flat.MatchPhase.Kickoff, flat.MatchPhase.GoalScored,
        flat.MatchPhase.Countdown, flat.MatchPhase.Kickoff]
    for packet in packets:
        after_a_goal = packet.match_info.match_phase == flat.MatchPhase.GoalScored
        assert len(packet.balls) == (0 if after_a_goal else 1)
        assert [team.team_index for team in packet.teams] == [0, 1]
    frames = [packet.match_info.frame_num for packet in packets]
    assert frames == list(range(0, TICKS_PER_STEP * len(packets), TICKS_PER_STEP))
    assert [packet.match_info.seconds_elapsed for packet in packets] == pytest.approx(
        [frame / TICKS_PER_SECOND for frame in frames])
    assert [team.score for team in packets[0].teams] == [0, 0]
    assert [team.score for team in packets[-1].teams] == [1, 0]
    ball = packets[-1].balls[0]
    assert ball.physics.location.z == pytest.approx(93.15) and ball.shape.diameter == 182.5
    info = packets[-1].match_info
    assert info.game_time_remaining == pytest.approx(300, abs=0.2) and not info.is_overtime
    assert (info.world_gravity_z, info.game_speed) == (-650, 1)


def test_only_a_demolished_car_has_a_demolished_timeout():
    simulation, _, _, play = _watched_match()
    packets = play(COUNTDOWN_STEPS + 1)
    assert all(player.demolished_timeout == -1
               for packet in packets for player in packet.players)
    simulation._arena._rocketsim_cars[ORANGE].demolish()
    packets = play(RESPAWN_TICKS // TICKS_PER_STEP + 2)[1:]
    timeouts = [packet.players[1].demolished_timeout for packet in packets]
    assert timeouts[0] == pytest.approx(RESPAWN_TICKS / TICKS_PER_SECOND, abs=0.03)
    assert all(later < earlier for earlier, later in zip(timeouts, timeouts[1:-1]))
    assert timeouts[-2] > 0 and timeouts[-1] == -1
    assert all(packet.players[0].demolished_timeout == -1 for packet in packets)


def test_a_cars_latest_touch_stays_with_it_through_a_kickoff():
    simulation, _, _, play = _watched_match()
    packets = play(COUNTDOWN_STEPS + 1)
    assert all(player.latest_touch is None for packet in packets for player in packet.players)
    car = simulation._arena._rocketsim_cars[BLUE]
    state = car.get_state()
    state.pos, state.vel = rs.Vec(0, -400, 17), rs.Vec(0, 1400, 0)
    state.rot_mat = rs.Angle(math.pi / 2, 0, 0).as_rot_mat()
    car.set_state(state)
    packets = play(30, Controls(throttle=1.0))
    first = next(packet for packet in packets if packet.players[0].latest_touch is not None)
    touch = first.players[0].latest_touch
    now = first.match_info.seconds_elapsed
    assert now - TICKS_PER_STEP / TICKS_PER_SECOND < touch.game_seconds <= now
    assert math.dist((touch.location.x, touch.location.y, touch.location.z),
                     (0, 0, 93.15)) == pytest.approx(91.25, abs=0.01)
    assert math.hypot(touch.normal.x, touch.normal.y, touch.normal.z) == pytest.approx(1)
    assert touch.normal.y > 0.5 and touch.ball_index == 0
    assert first.players[1].latest_touch is None
    last = packets[-1].players[0].latest_touch         # The car pushed the ball on.
    assert last.game_seconds >= touch.game_seconds
    _shoot_into_oranges_goal(simulation)
    after = play(GOAL_PAUSE_STEPS + COUNTDOWN_STEPS + 20)[-1]
    assert after.match_info.match_phase == flat.MatchPhase.Kickoff
    assert not simulation._arena.car(BLUE).ball_hit_info.is_valid   # RocketSim forgot it.
    kept = after.players[0].latest_touch
    assert (kept.game_seconds, kept.location.y) == (last.game_seconds, last.location.y)
    assert after.players[1].latest_touch is None


def test_a_jump_and_a_dodge_are_told_as_rlbot_tells_them():
    _, _, _, play = _watched_match()
    resting = play(COUNTDOWN_STEPS + 1)[-1].players[0]
    assert resting.air_state == flat.AirState.OnGround and resting.dodge_timeout == -1
    assert not (resting.has_jumped or resting.has_double_jumped or resting.has_dodged)
    jump = [packet.players[0] for packet in play(3, Controls(jump=True)) + play(7)]
    assert flat.AirState.Jumping in [player.air_state for player in jump]
    assert jump[-1].air_state == flat.AirState.InAir and jump[-1].has_jumped
    assert 1.0 < jump[-1].dodge_timeout < 1.25 and not jump[-1].has_dodged
    dodge = [packet.players[0] for packet in play(2, Controls(jump=True, pitch=-1.0)) + play(8)]
    assert dodge[-1].air_state == flat.AirState.Dodging and dodge[-1].has_dodged
    assert dodge[-1].dodge_timeout == -1
    assert (dodge[-1].dodge_dir.x, dodge[-1].dodge_dir.y) == pytest.approx((1, 0))
    assert 0 < dodge[-2].dodge_elapsed < dodge[-1].dodge_elapsed < 0.2
    landed = play(150)[-1].players[0]
    assert landed.air_state == flat.AirState.OnGround and landed.dodge_elapsed == 0
    assert not (landed.has_jumped or landed.has_dodged) and landed.dodge_timeout == -1


def test_a_second_jump_is_a_double_jump_for_thirteen_ticks():
    _, _, _, play = _watched_match()
    play(COUNTDOWN_STEPS + 1)
    play(3, Controls(jump=True))
    play(7)
    states = [packet.players[0] for packet in play(2, Controls(jump=True)) + play(20)]
    air_states = [player.air_state for player in states if player.has_double_jumped]
    assert len(air_states) > 10 and not states[-1].has_dodged
    assert air_states == ([flat.AirState.DoubleJumping] * 7
                          + [flat.AirState.InAir] * (len(air_states) - 7))
    assert all(player.dodge_timeout == -1 for player in states if player.has_double_jumped)


def test_the_balls_path_is_six_seconds_a_tick_apart_from_the_packets_moment():
    simulation, messages, watcher, play = _watched_match()
    simulation._arena._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, 800),
                                                         vel=rs.Vec(300, 900, 0)))
    packet = play(5)[-1]
    slices = messages.ball_prediction(watcher.views[-1]).slices
    assert len(slices) == 720
    assert slices[0].game_seconds == pytest.approx(packet.match_info.seconds_elapsed)
    assert slices[-1].game_seconds - slices[0].game_seconds == pytest.approx(719 / 120)
    first, second = slices[0].physics, slices[1].physics
    assert (first.location.x, first.location.y, first.location.z) == (0, 0, 800)
    assert (second.location.x, second.location.y) == pytest.approx((300 / 120, 900 / 120),
                                                                    abs=0.01)
    assert second.velocity.z < 0 and slices[-1].physics.location.z < 200
    play(COUNTDOWN_STEPS)
    _shoot_into_oranges_goal(simulation)
    play(30)
    assert messages.ball_prediction(watcher.views[-1]) is None


# --- Programs playing through the host ---

@pytest.fixture
def start_bot(tmp_path):
    """Start the fixture bot as a program of its own, for a host: ``start(host, **environment)``
    returns its process and the file it reports to. Whatever still runs is stopped after."""
    started = []

    def start(host, agent_id=FIXTURE.agent_id, **environment):
        report = tmp_path / f"report{len(started)}.json"
        log = open(tmp_path / f"bot{len(started)}.log", "w", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, "-B", str(FIXTURE_FILE)], stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "RLBOT_SERVER_PORT": str(host.port), "RLBOT_AGENT_ID": agent_id,
                 "FIXTURE_REPORT": str(report), **environment})
        started.append((process, log))
        return process, report

    yield start
    for process, log in started:
        if process.poll() is None:
            process.kill()
        process.wait()
        log.close()


def _host(simulation, bots=None, **waits):
    waits = {"connect_seconds": 20.0, "answer_seconds": 5.0, **waits}
    return RLBotHost(simulation.cars, simulation.car_bodies, pad_spots(),
                     {ORANGE: FIXTURE} if bots is None else bots, **waits)


def _obeyed(frame):
    """The controls a car takes from the fixture bot's answer to the packet of ``frame``."""
    return controls_from(fixture_bot.controls_at(frame))


def test_a_bot_on_rlbots_python_interface_is_told_the_match_and_drives_its_car(start_bot):
    simulation = _simulation()
    with _host(simulation) as host:
        process, report = start_bot(host)
        host.connect()
        told = json.loads(report.read_text())
        assert told["initialized"] and (told["index"], told["team"]) == (1, 1)
        assert told["name"] == "Fixture" and (told["pads"], told["goals"]) == (34, 2)
        assert told["players"] == [["blue1", "soccar-gym/blue1", 0, 1],
                                   ["Fixture", "test/fixture", 1, told["player_id"]]]
        assert told["state_setting"] is False and told["rendering"].endswith("AlwaysOff")
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        for step in range(600):
            simulation.step({BLUE: NO_CONTROLS})
            obeyed = NO_CONTROLS if step < COUNTDOWN_STEPS else _obeyed(step * TICKS_PER_STEP)
            assert simulation.snapshot().car(ORANGE).controls == obeyed
        assert (host.packets, host.answers, host.strays) == (600, {ORANGE: 600}, 0)
    assert process.wait(10) == 0
    seen = json.loads(report.read_text())
    assert seen["packets"] == 600 and not seen["frames_went_back"]
    assert seen["phases"] == ["MatchPhase.Countdown", "MatchPhase.Kickoff"]
    assert seen["longest_path"] == 720 and seen["paths_starting_at_the_packet"] == 600


def test_the_balls_path_goes_only_to_a_program_that_asked_for_it(start_bot):
    simulation = _simulation()
    with _host(simulation) as host:
        process, report = start_bot(host, FIXTURE_PREDICTIONS="0")
        host.connect()
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        for _ in range(30):
            simulation.step({BLUE: NO_CONTROLS})
    assert process.wait(10) == 0
    seen = json.loads(report.read_text())
    assert seen["packets"] == 30 and seen["longest_path"] == 0


def test_a_match_a_program_asks_the_server_to_start_changes_nothing(start_bot):
    simulation = _simulation()
    steps = COUNTDOWN_STEPS + 80
    with _host(simulation) as host:
        process, report = start_bot(host, FIXTURE_MODE="configures:400",
                                    FIXTURE_PREDICTIONS="0")
        host.connect()
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        for step in range(steps):
            simulation.step({BLUE: NO_CONTROLS})
            if step >= COUNTDOWN_STEPS:
                assert simulation.snapshot().car(ORANGE).controls == _obeyed(
                    step * TICKS_PER_STEP)
        assert (host.packets, host.answers, host.strays) == (steps, {ORANGE: steps}, 0)
    assert process.wait(10) == 0
    seen = json.loads(report.read_text())
    assert (seen["packets"], seen["player_counts"]) == (steps, [2])


def test_a_second_answer_to_a_packet_is_no_packets_answer(start_bot):
    """The protocol does not say which packet an answer is to. One that comes when no packet
    waits for it is set aside, and the next packet's answer is its own."""
    simulation = _simulation()
    steps = COUNTDOWN_STEPS + 80
    with _host(simulation) as host:
        start_bot(host, FIXTURE_MODE="twice:400", FIXTURE_PREDICTIONS="0")
        host.connect()
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        for step in range(steps):
            simulation.step({BLUE: NO_CONTROLS})
            if step * TICKS_PER_STEP == 400 and not host.strays:
                assert host._selector.select(5)         # The second answer has come.
            if step >= COUNTDOWN_STEPS:
                assert simulation.snapshot().car(ORANGE).controls == _obeyed(
                    step * TICKS_PER_STEP)
        assert (host.packets, host.answers, host.strays) == (steps, {ORANGE: steps}, 1)


def test_two_programs_of_one_bot_drive_a_car_each(start_bot):
    simulation = _simulation(client_cars=())
    with _host(simulation, {BLUE: FIXTURE, ORANGE: FIXTURE}) as host:
        reports = [start_bot(host, FIXTURE_PREDICTIONS="0")[1] for _ in range(2)]
        host.connect()
        told = [json.loads(report.read_text()) for report in reports]
        assert sorted((bot["index"], bot["team"], bot["name"]) for bot in told) == [
            (0, 0, "Fixture"), (1, 1, "Fixture (2)")]
        simulation._drivers = {car: host.driver(car) for car in simulation.cars}
        for step in range(COUNTDOWN_STEPS + 20):
            simulation.step({})
        obeyed = _obeyed((COUNTDOWN_STEPS + 19) * TICKS_PER_STEP)
        assert [car.controls for car in simulation.snapshot().cars] == [obeyed, obeyed]
        assert host.answers == dict.fromkeys([BLUE, ORANGE], COUNTDOWN_STEPS + 20)


def test_a_hivemind_is_one_program_for_its_teams_cars(start_bot):
    hive = HostedBot("test/hive", "Hive", hivemind=True)
    simulation = _simulation(team_size=2, client_cars=(BLUE, BLUE2))
    with _host(simulation, {ORANGE: hive, ORANGE2: hive}) as host:
        _, report = start_bot(host, agent_id="test/hive", FIXTURE_HIVEMIND="1",
                              FIXTURE_PREDICTIONS="0")
        host.connect()
        told = json.loads(report.read_text())
        assert (told["indices"], told["team"]) == ([2, 3], 1)
        assert told["names"] == ["Hive", "Hive (2)"]
        simulation._drivers = {car: host.driver(car) for car in (ORANGE, ORANGE2)}
        for step in range(COUNTDOWN_STEPS + 20):
            simulation.step({BLUE: NO_CONTROLS, BLUE2: NO_CONTROLS})
        frame = (COUNTDOWN_STEPS + 19) * TICKS_PER_STEP
        snapshot = simulation.snapshot()
        assert snapshot.car(ORANGE).controls == _obeyed(frame + 2)
        assert snapshot.car(ORANGE2).controls == _obeyed(frame + 3)
        assert host.answers == dict.fromkeys([ORANGE, ORANGE2], COUNTDOWN_STEPS + 20)
        assert host.strays == 0


def test_a_connection_that_is_no_expected_program_is_closed(start_bot):
    simulation = _simulation()
    with _host(simulation) as host:
        with socket.create_connection(("127.0.0.1", host.port)) as stranger, \
                socket.create_connection(("127.0.0.1", host.port)) as babbler:
            settings = flat.InterfacePacket(flat.ConnectionSettings("someone/else")).pack()
            stranger.sendall(len(settings).to_bytes(2, "big") + settings)
            babbler.sendall(b"\x00\x04what")
            start_bot(host, FIXTURE_PREDICTIONS="0")
            host.connect()
            for connection in (stranger, babbler):
                connection.settimeout(5)
                assert connection.recv(1) == b""
        with pytest.raises(OSError):                    # No program can connect any more.
            socket.create_connection(("127.0.0.1", host.port), timeout=5)
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        simulation.step({BLUE: NO_CONTROLS})
        assert host.answers == {ORANGE: 1}


def test_a_program_that_has_not_come_is_a_failure_that_names_it_and_can_still_come(start_bot):
    simulation = _simulation()
    with _host(simulation, connect_seconds=0.2) as host:
        with pytest.raises(ValueError, match="not connected"):
            host.controls(None)
        with pytest.raises(BotFailure, match=r"test/fixture \(orange1\): never connected"):
            host.connect()
        start_bot(host, FIXTURE_PREDICTIONS="0")

        def connects():
            try:
                host.connect()
            except BotFailure:
                return False
            return True

        assert any(connects() for _ in range(100))      # 20 s at the most.
        with pytest.raises(ValueError, match="connected already"):
            host.connect()
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        simulation.step({BLUE: NO_CONTROLS})
        assert host.answers == {ORANGE: 1}
    with pytest.raises(ValueError, match="at least one hosted car"):
        _host(simulation, {})
    with pytest.raises(ValueError, match="no hosted program drives"):
        _host(simulation).driver(BLUE)


def test_a_program_that_leaves_or_stops_answering_is_a_failure(start_bot):
    for mode, waits, failure in (("leaves:40", {}, "closed its connection"),
                                 ("silent:40", {"answer_seconds": 1.0},
                                  r"no answer in 1 s to the packet of tick 40 from "
                                  r"test/fixture \(orange1\)")):
        simulation = _simulation()
        with _host(simulation, **waits) as host:
            start_bot(host, FIXTURE_MODE=mode, FIXTURE_PREDICTIONS="0")
            host.connect()
            simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
            for _ in range(20):
                simulation.step({BLUE: NO_CONTROLS})
            with pytest.raises(BotFailure, match=failure):
                simulation.step({BLUE: NO_CONTROLS})


# --- A bot started from its run command and tried out ---

def _started_fixture(folder, **environment):
    """The fixture bot as a bot that is started from its run command, in ``folder``."""
    folder.mkdir()
    (folder / "weights.bin").write_bytes(b"weights")
    return HostedBot(FIXTURE.agent_id, FIXTURE.name, root_dir=str(folder),
                     run_command=f'"{sys.executable}" -B "{FIXTURE_FILE}"',
                     environment=environment)


def test_a_check_starts_a_bot_plays_and_reports_its_answers_and_what_it_left(tmp_path):
    bot = _started_fixture(tmp_path / "bot", FIXTURE_REPORT=str(tmp_path / "report.json"))
    report = check({ORANGE: bot}, seconds=4.0)
    assert (report.steps, report.match_seconds, report.strays) == (240, 4.0, 0)
    assert report.score == {Team.BLUE: 0, Team.ORANGE: 0} and report.left_running == ()
    car, = report.cars
    assert (car.car, car.bot, car.answers, len(car.latencies)) == (ORANGE, bot, 240, 240)
    assert list(car.latencies) == sorted(car.latencies) and 0 < car.latencies[0]
    assert car.latency(0.5) <= car.latency(0.99) <= car.latency(1.0) == car.latencies[-1]
    assert car.late_answers == sum(latency > STEP_SECONDS for latency in car.latencies)
    assert car.files_changed == () and (car.first_touch_seconds, car.touches) == (None, 0)
    assert report.failures == ["test/fixture (orange1) never touched the ball"]
    assert report.lines()[0].startswith("240 steps, 4.0 s of match, in ")
    # The bot was told the match was over, and ended by itself.
    seen = json.loads((tmp_path / "report.json").read_text())
    assert seen["packets"] == 240 and seen["players"][1][0] == "Fixture"


def test_a_check_says_which_files_of_its_folder_a_bot_changed(tmp_path):
    folder = tmp_path / "bot"
    bot = _started_fixture(folder, FIXTURE_REPORT=str(folder / "saved" / "report.json"))
    (folder / "saved").mkdir()
    car, = check({ORANGE: bot}, seconds=0.5).cars
    assert car.files_changed == ("saved/report.json",)
    assert (folder / "weights.bin").read_bytes() == b"weights"


def test_a_check_of_two_bots_has_each_drive_its_car(tmp_path):
    blue = _started_fixture(tmp_path / "blue", FIXTURE_REPORT=str(tmp_path / "blue.json"))
    orange = HostedBot("test/other", "Other", root_dir=str(tmp_path / "blue"),
                       run_command=blue.run_command,
                       environment={"FIXTURE_REPORT": str(tmp_path / "orange.json")})
    report = check({BLUE: blue, ORANGE: orange}, seconds=1.0)
    assert [(car.car, car.bot.agent_id, car.answers) for car in report.cars] == [
        (BLUE, "test/fixture", 60), (ORANGE, "test/other", 60)]
    assert report.left_running == ()
    assert [json.loads((tmp_path / name).read_text())["index"]
            for name in ("blue.json", "orange.json")] == [0, 1]


def test_a_check_of_a_bot_whose_program_ends_fails_at_once_with_what_it_wrote(tmp_path):
    never_comes = HostedBot(
        "test/broken", "Broken", root_dir=str(tmp_path),
        run_command=f'"{sys.executable}" -c "print(\'no libtorch_cpu.so\'); raise '
                    f'SystemExit(3)"')
    started = time.monotonic()
    with pytest.raises(BotFailure, match=r"(?s)the program of test/broken ended with exit "
                                         r"code 3.*test/broken ends:\nno libtorch_cpu.so"):
        check({ORANGE: never_comes}, connect_seconds=60.0)
    assert time.monotonic() - started < 30
    leaves = _started_fixture(tmp_path / "bot", FIXTURE_MODE="leaves:40")
    with pytest.raises(BotFailure, match=r"(?s)closed its connection.*program of "
                                         r"test/fixture"):
        check({ORANGE: leaves})


def test_soccar_bots_check_plays_a_bot_of_the_fetched_pack(tmp_path, capsys):
    folder = store.pack_path(store.store_path(), store.pinned_release()) / "Fixture"
    folder.mkdir(parents=True)
    command = f'"{sys.executable}" -B "{FIXTURE_FILE}"'
    (folder / "bot.toml").write_text(
        f"[settings]\nagent_id = 'test/fixture'\nname = 'Fixture'\n"
        f"run_command = '{command}'\nrun_command_linux = '{command}'\n"
        f"[settings.environment]\nFIXTURE_REPORT = '{tmp_path / 'report.json'}'\n")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["check", "test/fixture", "--seconds", "1", "--seed", "4"])
    assert stopped.value.code == ("soccar-bots: the check failed:\n"
                                  "test/fixture (orange1) never touched the ball")
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith("60 steps, 1.0 s of match, in ")
    assert shown[2:4] == ["orange1: Fixture (test/fixture)",
                          "  60 answers to 60 packets; never touched the ball"]
    assert shown[-1] == "  its folder: 0 files changed"
    assert json.loads((tmp_path / "report.json").read_text())["packets"] == 60


# --- A hosted bot named by a spec, in a match and in the env ---

def _bot_toml(folder, agent_id="test/fixture", name="Fixture", command=None, **environment):
    """A ``bot.toml`` in ``folder``, new, for the fixture bot or for ``command``."""
    command = f'"{sys.executable}" -B "{FIXTURE_FILE}"' if command is None else command
    folder.mkdir(parents=True)
    config = folder / "bot.toml"
    config.write_text(
        f"[settings]\nagent_id = '{agent_id}'\nname = '{name}'\n"
        f"run_command = '{command}'\nrun_command_linux = '{command}'\n"
        "[settings.environment]\n"
        + "".join(f"{variable} = '{value}'\n" for variable, value in environment.items()))
    return config


def test_a_spec_names_a_bot_of_the_fetched_pack_by_its_agent_id(tmp_path):
    tag = store.pinned_release().tag
    pack = store.pack_path(store.store_path(), store.pinned_release())
    with pytest.raises(ValueError, match="soccar-bots fetch"):
        resolve("rlbot:test/fixture")
    _bot_toml(pack / "Fixture")
    _bot_toml(pack / "Kilobyte", store.KILOBYTE, "Kilobyte[Champ I]", "bin/GGLBot")
    bot = resolve("rlbot:test/fixture")
    assert resolve(f"rlbot:test/fixture@{tag}") == bot and resolve(bot) is bot
    assert (bot.spec, bot.kind, bot.id, bot.version) == (
        f"rlbot:test/fixture@{tag}", "rlbot", "test/fixture", tag)
    assert (bot.licence, bot.deterministic, bot.options) == ("pack default", False, {})
    assert bot.sha256 == store.folder_digest(pack / "Fixture")
    assert bot.hosted == HostedBot("test/fixture", "Fixture", False, str(pack / "Fixture"),
                                   f'"{sys.executable}" -B "{FIXTURE_FILE}"', {})
    (pack / "Fixture" / "weights.bin").write_bytes(b"other weights")
    assert resolve("rlbot:test/fixture").sha256 != bot.sha256
    # Kilobyte is started at a skill, the strongest unless the spec says which.
    kilobyte = resolve(f"rlbot:{store.KILOBYTE}?skill=7")
    assert kilobyte.spec == f"rlbot:{store.KILOBYTE}@{tag}?skill=7"
    assert (kilobyte.options, kilobyte.hosted.name) == ({"skill": "7"}, "Kilobyte[Gold I]")
    assert kilobyte.hosted.run_command == "bin/GGLBot --skill 7 --no-ui"
    strongest = resolve(f"rlbot:{store.KILOBYTE}")
    assert strongest.spec.endswith("?skill=22") and strongest.hosted.name == "Kilobyte"
    for spec, refusal in (
            ("rlbot:test/gone", r"no bot with the agent id 'test/gone'. It has "
                                r"\['SubparNova/KilobyteReduced', 'test/fixture'\]"),
            ("rlbot:test/fixture@r-1", f"fetches release {tag} of RLBot's pack, not r-1"),
            ("rlbot:test/fixture?skill=7", r"it takes no option, not \['skill'\]"),
            (f"rlbot:{store.KILOBYTE}?skill=23", "a whole number from 1 to 22, not '23'"),
            (f"rlbot:{store.KILOBYTE}?skill=high", "a whole number from 1 to 22, not 'high'"),
            (f"rlbot:{store.KILOBYTE}?speed=2", r"it takes the options \['skill'\]"),
            ("rlbot:test/fixture?skill", "option=value pairs")):
        with pytest.raises(ValueError, match=refusal):
            resolve(spec)


def test_a_spec_names_any_bot_by_the_path_of_its_bot_toml(tmp_path):
    config = _bot_toml(tmp_path / "bot")
    bot = resolve(f"file:{config}")
    assert (bot.spec, bot.kind, bot.id, bot.version) == (
        f"file:{config}", "file", str(config), None)
    assert (bot.licence, bot.deterministic) == ("not stated", False)
    assert bot.sha256 == store.folder_digest(tmp_path / "bot")
    assert bot.hosted.agent_id == "test/fixture" and bot.hosted.root_dir == str(tmp_path / "bot")
    (tmp_path / "bot" / "LICENSE").write_text("MIT")
    assert resolve(f"file:{config}").licence == "bot/LICENSE"
    for spec, refusal in ((f"file:{tmp_path / 'none.toml'}", "cannot be read as a bot.toml"),
                          (f"file:{config}?skill=7", "it takes no option"),
                          (f"file:{tmp_path / 'bot' / 'LICENSE'}", "cannot be read")):
        with pytest.raises(ValueError, match=refusal):
            resolve(spec)
    (tmp_path / "bot" / "other.toml").write_text("[settings]\nname = 'No agent id'\n")
    with pytest.raises(ValueError, match="its settings give no agent_id"):
        resolve(f"file:{tmp_path / 'bot' / 'other.toml'}")


def _ended(process_ids, seconds=10.0):
    """Whether every one of the processes has ended, ``seconds`` from now at the latest."""
    deadline = time.monotonic() + seconds
    left = set(process_ids)
    while left and time.monotonic() < deadline:
        for process_id in list(left):
            try:
                os.kill(process_id, 0)
            except ProcessLookupError:
                left.discard(process_id)
        time.sleep(0.05)
    return not left


def test_an_env_plays_a_hosted_bot_whose_program_lives_as_long_as_its_match(tmp_path):
    config = _bot_toml(tmp_path / "bot", FIXTURE_REPORT=tmp_path / "report.json",
                       FIXTURE_LIFE=tmp_path / "life.txt")
    env = SoccarEnv(bots={"orange1": f"file:{config}"})
    assert env.provenance()["bots"] == {"orange1": f"file:{config}"}
    assert not (tmp_path / "life.txt").exists()         # No program before a match.
    action = np.zeros(env.action_space.shape, np.int8)
    for seed, steps in ((1, 600), (2, 30), (3, 45)):
        env.reset(seed=seed)
        for step in range(steps):
            env.step(action)
            obeyed = NO_CONTROLS if step < COUNTDOWN_STEPS else _obeyed(step * TICKS_PER_STEP)
            assert env._simulation.snapshot().car(ORANGE).controls == obeyed
        # One program at a time: the one before this match's has retired.
        life = (tmp_path / "life.txt").read_text().split()
        assert life[::2] == ["start", "end"] * (len(life) // 4) + ["start"]
    env.close()
    env.close()
    life = (tmp_path / "life.txt").read_text().split()
    events, process_ids = life[::2], [int(process_id) for process_id in life[1::2]]
    assert events == ["start", "end"] * 3
    assert process_ids[::2] == process_ids[1::2] and len(set(process_ids)) == 3
    assert json.loads((tmp_path / "report.json").read_text())["packets"] == 45
    if os.name != "nt":
        assert _ended(process_ids)


def test_a_match_against_a_hosted_bot_replays_from_its_samples_without_the_bot(tmp_path):
    config = _bot_toml(tmp_path / "bot")
    spec = f"file:{config}"
    action = np.zeros(SoccarEnv().action_space.shape, np.int8)
    action[[0, 7]] = 1                                  # Throttle and boost.

    def played(env, steps=COUNTDOWN_STEPS + 300):
        env.reset(seed=8)
        digests, samples = [], []
        for _ in range(steps):
            env.step(action)
            digests.append(snapshot_digest(env._snapshot))
            samples.append(env.sample())
        return digests, samples

    env = SoccarEnv(bots={"orange1": spec})
    provenance = env.provenance()
    assert provenance["replay"] == "seed, actions and returned controls"
    assert provenance["bot_details"] == {"orange1": {
        "kind": "file", "id": str(config), "version": None,
        "sha256": store.folder_digest(tmp_path / "bot"), "licence": "not stated",
        "deterministic": False, "options": {}}}
    json.dumps(provenance)
    digests, samples = played(env)
    env.close()
    step = COUNTDOWN_STEPS + 20
    assert samples[step]["orange1_returned_steer"] == _obeyed(step * TICKS_PER_STEP).steer
    # The samples as a log's lines hold them, read back.
    logged = [json.loads(json.dumps(sample)) for sample in samples]
    (tmp_path / "bot" / "bot.toml").unlink()            # The bot is no longer there.
    replaying = SoccarEnv()
    replaying.replay_bots_from(logged)
    replayed, replayed_samples = played(replaying)
    assert replayed == digests and replayed_samples == samples


def test_a_match_whose_hosted_bot_does_not_come_fails_with_what_its_program_wrote(tmp_path):
    config = _bot_toml(tmp_path / "bot", command=f'"{sys.executable}" -c "import sys; '
                                                 f'print(1 / 3); sys.exit(3)"')
    env = SoccarEnv(bots={"orange1": f"file:{config}"})
    with pytest.raises(BotFailure, match=r"(?s)the program of test/fixture ended with exit "
                                         r"code 3.*test/fixture ends:\n0.3333"):
        env.reset(seed=1)
    env.close()
    simulation = _simulation()
    with pytest.raises(ValueError, match="no client drives"):
        MatchSimulation(1, 300 * TICKS_PER_SECOND, TICKS_PER_STEP, (ORANGE,),
                        np.random.default_rng(0), bots={ORANGE: f"file:{config}"})
    simulation.close()                                  # A match without hosted bots.


# --- A match played at its own speed, and a bot's program that fails ---

def test_a_match_at_its_own_speed_does_not_wait_for_a_late_answer_and_the_car_keeps_its_controls(
        tmp_path):
    config = _bot_toml(tmp_path / "bot", FIXTURE_MODE="stalls:100", FIXTURE_PREDICTIONS="0")
    simulation = MatchSimulation(1, 300 * TICKS_PER_SECOND, TICKS_PER_STEP, (),
                                 np.random.default_rng(1), bots={ORANGE: f"file:{config}"},
                                 bot_wait_seconds=0.004)
    host = simulation._match_bots._host
    events, returned, seconds = [], [], []
    try:
        for _ in range(COUNTDOWN_STEPS + 400):
            started = time.perf_counter()
            simulation.step({})
            seconds.append(time.perf_counter() - started)
            events.append(simulation.bot_events[ORANGE])
            returned.append(simulation.returned_controls[ORANGE])
            assert simulation.bot_events[BLUE] == ""
        sent, answers = host.sent[ORANGE], host.answers[ORANGE]
    finally:
        simulation.close()
    late = [step for step, event in enumerate(events) if event == "late"]
    assert set(events) == {"", "late"} and len(late) >= 10
    # No car obeys controls in the countdown: nothing is late there, and nothing waits.
    assert late[0] >= COUNTDOWN_STEPS
    # A late car keeps the controls of its bot's latest answer.
    assert all(returned[step] == returned[step - 1] for step in late)
    assert len({returned[step] for step in range(COUNTDOWN_STEPS, len(returned))}) > 10
    # The bot was sent nothing while it owed an answer, and answered all it was sent.
    assert sent < host.packets == len(events) and sent - answers in (0, 1)
    assert host.strays == 0
    # A step waits 4 ms for an answer that takes 50: most late steps take about that long.
    assert sorted(seconds[step] for step in late)[len(late) // 2] < 0.03


def test_a_match_does_with_a_failed_bots_car_what_it_was_told_to(tmp_path):
    leaves = _bot_toml(tmp_path / "leaves", FIXTURE_MODE="leaves:400",
                       FIXTURE_PREDICTIONS="0")
    stays = _bot_toml(tmp_path / "stays", "test/other", "Other", FIXTURE_PREDICTIONS="0")
    left_at = 400 // TICKS_PER_STEP                     # The step of the packet of tick 400.

    def played(policy, steps=left_at + 60):
        simulation = MatchSimulation(
            1, 300 * TICKS_PER_SECOND, TICKS_PER_STEP, (), np.random.default_rng(1),
            bots={BLUE: f"file:{leaves}", ORANGE: f"file:{stays}"}, on_bot_failure=policy)
        events, returned = [], []
        try:
            for _ in range(steps):
                simulation.step({})
                events.append(dict(simulation.bot_events))
                returned.append(dict(simulation.returned_controls))
        finally:
            simulation.close()
        return simulation, events, returned

    with pytest.raises(BotFailure, match=r"test/fixture \(blue1\) closed its connection"):
        played("raise")
    for policy in ("idle", "chaser"):
        simulation, events, returned = played(policy)
        assert [step for step, event in enumerate(events) if event[BLUE]] == [left_at]
        assert events[left_at] == {BLUE: "failed", ORANGE: ""}
        assert "closed its connection" in simulation.bot_failures[BLUE]
        assert set(simulation.bot_failures) == {BLUE}
        after = [controls[BLUE] for controls in returned[left_at:]]
        if policy == "idle":
            assert set(after) == {NO_CONTROLS}
        else:
            assert all(controls.throttle == 1.0 for controls in after[-30:])  # The chaser.
        # The other bot plays on, a packet a step.
        assert all(returned[step][ORANGE] == _obeyed(step * TICKS_PER_STEP)
                   for step in range(COUNTDOWN_STEPS, len(returned)))
    with pytest.raises(ValueError, match="on_bot_failure 'retry': one of"):
        played("retry")


def test_a_bot_that_stays_silent_has_failed_once_its_time_to_answer_is_over(start_bot):
    simulation = _simulation()
    with _host(simulation, answer_seconds=1.0, step_wait_seconds=0.002) as host:
        start_bot(host, FIXTURE_MODE="silent:400", FIXTURE_PREDICTIONS="0")
        host.connect()
        simulation.set_driver(ORANGE, FIXTURE.agent_id, host.driver(ORANGE))
        started = time.monotonic()
        with pytest.raises(BotFailure, match=r"no answer in 1 s to the packet of tick 400 "
                                             r"from test/fixture \(orange1\)"):
            while time.monotonic() - started < 20:
                simulation.step({BLUE: NO_CONTROLS})
        assert 1.0 <= time.monotonic() - started < 10
        assert host.late == frozenset() and host.failure(ORANGE) is not None


def test_the_env_logs_what_happened_to_a_hosted_bot_and_says_how_it_waits(tmp_path):
    config = _bot_toml(tmp_path / "bot", FIXTURE_MODE="leaves:400", FIXTURE_PREDICTIONS="0")
    env = SoccarEnv(bots={"orange1": f"file:{config}"}, bot_wait_seconds=0.008,
                    on_bot_failure="chaser")
    provenance = env.provenance()
    assert (provenance["bot_wait_seconds"], provenance["on_bot_failure"]) == (0.008, "chaser")
    assert (SoccarEnv().provenance()["bot_wait_seconds"],
            SoccarEnv().provenance()["on_bot_failure"]) == (None, "raise")
    env.reset(seed=1)
    assert (env.sample()["orange1_bot_event"], env.sample()["blue1_bot_event"]) == ("", "")
    action = np.zeros(env.action_space.shape, np.int8)
    events = []
    for _ in range(260):
        env.step(action)
        events.append(env.sample()["orange1_bot_event"])
        assert env.sample()["blue1_bot_event"] == ""
    env.close()
    assert events.count("failed") == 1 and events.index("failed") == 200
    assert set(events[201:]) == {""}
    for arguments, refusal in (({"bot_wait_seconds": -1}, "bot_wait_seconds -1"),
                               ({"bot_wait_seconds": True}, "bot_wait_seconds True"),
                               ({"on_bot_failure": "retry"}, "on_bot_failure 'retry'")):
        with pytest.raises(ValueError, match=refusal):
            SoccarEnv(**arguments)
