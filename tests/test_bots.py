"""The bots a match can name: what an RLBot bot reads of a match, and Beast from the East at
the wheel."""

import importlib.metadata
import math
import os
import platform
import subprocess
import sys

import numpy as np
import pytest
import RocketSim as rs

from soccar_gym import simulation as simulation_module
from soccar_gym.bots import BOT_NAMES, make_driver
from soccar_gym.bots.beast.utility.vec import Vec3, euler_to_rotation
from soccar_gym.bots.recorded import RecordedDriver
from soccar_gym.bots.registry import BotDescription, resolve
from soccar_gym.bots.rlbot import (AirState, MatchPhase, ball_prediction, controls_from,
                                   ControllerState, field_info, game_packet)
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.env import SoccarEnv
from soccar_gym.lan.match_log import snapshot_digest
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


def test_a_parked_car_is_a_bot_a_scenario_can_name_and_no_menu_offers():
    from soccar_gym.bots import PARKED
    assert PARKED == "parked" and PARKED not in BOT_NAMES
    assert resolve("parked").record()["id"] == "parked" and resolve("parked").deterministic
    simulation = _simulation({ORANGE: "parked"}, client_cars=(BLUE,), seed=1)
    for _ in range(400):
        simulation.step({BLUE: NO_CONTROLS})
    assert simulation.returned_controls[ORANGE] == NO_CONTROLS
    assert np.abs(simulation.snapshot().car(ORANGE).velocity).max() < 0.01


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
    # By how much is the processor's and the system's to say: 3 goals to 1 on Windows.
    assert score[Team.ORANGE] > score[Team.BLUE]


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


def _played(simulation, steps):
    """Play ``steps`` steps of a match no client is in. Return each step's digest, and for
    each car the controls its driver returned and the controls its snapshots show."""
    digests = []
    returned = {car: [] for car in simulation.cars}
    obeyed = {car: [] for car in simulation.cars}
    for _ in range(steps):
        simulation.step({})
        snapshot = simulation.snapshot()
        digests.append(snapshot_digest(snapshot))
        for car in simulation.cars:
            returned[car].append(simulation.returned_controls[car])
            obeyed[car].append(snapshot.car(car).controls)
    return digests, returned, obeyed


def _replayed(records, steps, seed):
    """The digests of a 1v1 from ``seed`` in which each car is given its record."""
    simulation = _simulation({}, seed=seed)
    for car, record in records.items():
        simulation.set_driver(car, "recorded", RecordedDriver(record))
    return _played(simulation, steps)[0]


def _first_difference(one, other):
    """The first place where two lists of the same length differ, or None."""
    return next((place for place, pair in enumerate(zip(one, other, strict=True))
                 if pair[0] != pair[1]), None)


def test_a_match_replays_from_the_controls_its_drivers_returned_without_its_bots(monkeypatch):
    # How the match goes is this computer's own: Beast's numbers round by the CPU's kernels,
    # so who scores when is asked of the match that was played, not written here.
    steps, seed = 2400, 0
    simulation = _simulation({BLUE: "chaser", ORANGE: "beast"}, seed=seed)
    assert simulation.returned_controls == {BLUE: NO_CONTROLS, ORANGE: NO_CONTROLS}
    digests, returned, obeyed = _played(simulation, steps)
    # A goal was scored, and through the pause and the countdown after it the chaser gave
    # controls that its car did not obey.
    assert sum(simulation.snapshot().match.score.values()) >= 1
    ignored = _first_difference(returned[BLUE], obeyed[BLUE])
    assert ignored is not None and obeyed[BLUE][ignored] == NO_CONTROLS
    make = simulation_module.make_driver

    def make_no_beast(name, car, cars):
        assert name != "beast"
        return make(name, car, cars)

    monkeypatch.setattr(simulation_module, "make_driver", make_no_beast)
    assert _replayed(returned, steps, seed) == digests
    # The controls of the snapshots are what a car obeyed at a step's end, and the match is
    # not theirs: where it parts from them, it is after the first controls a car ignored.
    parts = _first_difference(_replayed(obeyed, steps, seed), digests)
    assert parts is None or parts > ignored
    # One car from its record, the other's bot playing again: the same match too.
    assert _replayed({ORANGE: returned[ORANGE]}, steps, seed) == digests


def test_a_record_gives_each_steps_controls_and_none_past_its_end():
    simulation = _simulation({})
    record = [Controls(throttle=1.0), Controls(steer=-1.0, boost=True)]
    simulation.set_driver(ORANGE, "recorded", RecordedDriver(record))
    for controls in record:
        simulation.step({})
        assert simulation.returned_controls[ORANGE] == controls
    with pytest.raises(ValueError, match="the controls of 2 steps: none for step 2"):
        simulation.step({})
    with pytest.raises(ValueError, match="blue2: no bot drives it"):
        simulation.set_driver(Car(Team.BLUE, 2), "recorded", RecordedDriver(record))
    assert simulation.bots == {BLUE: "chaser", ORANGE: "recorded"}


def test_a_clients_controls_are_returned_as_they_were_given():
    simulation = _simulation({}, client_cars=(BLUE,))
    given = Controls(throttle=1.0, jump=True)
    simulation.step({BLUE: given})
    assert simulation.returned_controls[BLUE] == given
    assert simulation.snapshot().car(BLUE).controls == NO_CONTROLS     # The countdown.
    with pytest.raises(ValueError, match="blue1: no bot drives it"):
        simulation.set_driver(BLUE, "recorded", RecordedDriver([given]))


def _numbers_are_the_pinned_ones() -> bool:
    """Whether this computer does the bots' arithmetic as the one the digests were pinned on.
    A bot's numbers come out of numpy, whose kernels are chosen for the CPU: another kernel
    rounds a last bit otherwise, and the match is another from there on. CI's computers vary,
    so nothing is pinned there."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    return (sys.platform == "linux" and platform.machine() == "x86_64"
            and bool(features.get("AVX512_SKX")) and "CI" not in os.environ)


@pytest.mark.skipif(not _numbers_are_the_pinned_ones(),
                    reason="a match's numbers are pinned for Linux on an x86_64 CPU with "
                           "AVX-512: numpy's kernels for another CPU round otherwise")
@pytest.mark.parametrize("bot, digest", [("chaser", "48d759e5094a3d57"),
                                         ("beast", "fb9f585623f02d44")])
def test_each_bot_plays_the_match_it_played_when_its_digest_was_pinned(bot, digest):
    # A bot that decides differently from one version to the next breaks no replay made from
    # recorded controls, but it is another opponent: this says when that happens.
    simulation = _simulation({BLUE: "chaser", ORANGE: bot}, seed=0)
    assert _played(simulation, 1300)[0][-1] == digest


@pytest.mark.skipif(not _numbers_are_the_pinned_ones(),
                    reason="a match's numbers are pinned for Linux on an x86_64 CPU with "
                           "AVX-512: numpy's kernels for another CPU round otherwise")
def test_a_match_is_not_the_one_of_the_controls_its_snapshots_show():
    # On the CPU the numbers are pinned for, Beast scores at steps 896 and 1847. The pause
    # after its second goal ends within step 2027: the chaser's car obeys in that step's first
    # tick, and its snapshot shows the second, where it obeys nothing. From the kickoff after
    # that pause, step 2207, the match replayed from the snapshots' controls is another.
    steps, seed = 2400, 0
    simulation = _simulation({BLUE: "chaser", ORANGE: "beast"}, seed=seed)
    digests, returned, obeyed = _played(simulation, steps)
    assert simulation.snapshot().match.score == {Team.BLUE: 0, Team.ORANGE: 2}
    assert returned[BLUE][2026] != obeyed[BLUE][2026] == NO_CONTROLS
    assert _first_difference(_replayed(obeyed, steps, seed), digests) == 2206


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
from soccar_gym.lan.match_log import snapshot_digest
env = SoccarEnv(bots={"orange1": "beast"})
env.reset(seed=1)
env.step(np.zeros(env.action_space.shape, np.int8))
try:
    import soccar_gym.bots.rlbot_host
except ImportError as error:
    print("import:", error)
for spec in ("rlbot:rlgym/nexto", "file:bot.toml"):
    try:
        SoccarEnv(bots={"orange1": spec})
    except ValueError as error:
        print("spec:", error)
"""


def test_a_match_needs_none_of_rlbots_packages_and_the_host_says_which_it_needs():
    result = subprocess.run([sys.executable, "-c", _WITHOUT_RLBOTS_MESSAGES],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    said = result.stdout.splitlines()
    assert [line.split(":")[0] for line in said] == ["import", "spec", "spec"]
    assert all("install soccar-gym[rlbot]" in line for line in said)
    assert said[1].startswith("spec: bots: orange1's bot 'rlbot:rlgym/nexto': hosting RLBot")


def test_a_spec_names_a_bot_this_package_holds_at_this_packages_version():
    version = importlib.metadata.version("soccar-gym")
    beast = resolve("beast")
    assert beast == BotDescription("beast", "builtin", "beast", version, None, "MIT", True)
    assert resolve(f"beast@{version}") == beast and resolve(beast) is beast
    assert (beast.options, beast.hosted) == ({}, None)
    for spec, refusal in (("nexto", r"is not one of \['chaser', 'beast', 'kilobyte'\], nor rlbot:"),
                          ("nexto", "soccar-bots fetch"),
                          ("chaser@0.0.1", f"this soccar-gym is version {version}"),
                          ("chaser?delay=12", "it takes no option, not \\['delay'\\]"),
                          ("ladder:7", "is not one of")):
        with pytest.raises(ValueError, match=refusal):
            resolve(spec)
    simulation = _simulation({ORANGE: beast})
    assert simulation.bots == {BLUE: "chaser", ORANGE: "beast"}
    assert simulation.bot_descriptions == {BLUE: resolve("chaser"), ORANGE: beast}
