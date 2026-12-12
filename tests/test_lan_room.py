"""A server's room: who it lets in, when a match starts, pauses and goes on, what the experimenter
can do, how each seat's controls queue up, and the log a match leaves, which replays."""

import json
import subprocess
import sys

import numpy as np
import pytest

from soccar_gym.bots import registry, store
from soccar_gym.controls import NO_CONTROLS, Controls
from soccar_gym.lan.match_log import replay_match, snapshot_digest
from soccar_gym.lan.protocol import (TICKS_PER_STEP, ControlsEntry, ControlsMessage,
                                        JoinRequest, Refusal, RoomStatus, Setup, Welcome)
from soccar_gym.lan.room import (QUEUE_BURST, QUEUE_DEEP_STEPS, QUEUE_TARGET,
                                    RESUME_SECONDS, SILENCE_SECONDS, ControlsQueue, Room)
from soccar_gym.match import TICKS_PER_SECOND, Car, Phase, Team
from soccar_gym.simulation import MatchSimulation, load_homemade_arena

VERSION, MESHES = "test", load_homemade_arena()
#: Where this computer keeps fetched bots, read before a test's own store takes its place.
REAL_STORE = store.store_path()
SETUP = Setup(1, ("blue1", "orange1"), 20)
BLUE1, ORANGE1 = Car(Team.BLUE, 1), Car(Team.ORANGE, 1)
STEP = TICKS_PER_STEP / TICKS_PER_SECOND


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Lab:
    """A room, its clock, its news, and the clients in it, stepped by hand."""

    def __init__(self, log_folder, seed=7, bots=None):
        self.clock, self.news = Clock(), []
        self.room = Room(VERSION, MESHES, "server", 47800, log_folder, seed, self.news.append,
                         self.clock, bots)
        self.sequences = {}

    def join(self, seat, setup=SETUP, version=VERSION, meshes=MESHES):
        return self.room.join(JoinRequest(version, meshes, setup, seat, f"pc-{seat}"),
                              self.clock.now)

    def step(self, *talking, controls=NO_CONTROLS, steps=1):
        """Step the room, each client in ``talking`` sending its controls first."""
        for _ in range(steps):
            self.clock.now += STEP
            for welcome in talking:
                sequence = self.sequences.get(welcome.seat, 0) + 1
                self.sequences[welcome.seat] = sequence
                entries = tuple(ControlsEntry(sequence - back, self.room.frame_number, controls)
                                for back in range(min(sequence, 4)))
                self.room.controls(ControlsMessage(welcome.token, entries),
                                   ("127.0.0.1", 5000), self.clock.now)
            self.room.step(self.clock.now)

    def start_match(self):
        blue, orange = self.join("blue1"), self.join("orange1")
        self.room.ready(blue.token, self.clock.now)
        self.room.ready(orange.token, self.clock.now)
        self.step(blue, orange)
        assert self.room.status is RoomStatus.PLAYING
        return blue, orange


def test_the_first_client_sets_the_room_and_another_setup_waits_until_it_empties(tmp_path):
    lab = Lab(tmp_path)
    blue = lab.join("blue1")
    assert isinstance(blue, Welcome) and lab.room.setup == SETUP
    other_setup = Setup(2, ("blue1", "blue2"), 20)
    refusal = lab.join("blue2", setup=other_setup)
    assert isinstance(refusal, Refusal) and not refusal.is_final and "plays" in refusal.reason
    lab.room.leave(blue.token, "quit", lab.clock.now)
    assert lab.room.setup is None
    assert isinstance(lab.join("blue2", setup=other_setup), Welcome)
    assert lab.room.setup == other_setup


def test_a_client_of_another_version_or_arena_is_refused_for_good(tmp_path):
    lab = Lab(tmp_path)
    for refusal in (lab.join("blue1", version="other"),
                    lab.join("blue1", meshes={"soccar/real.cmf": "11"})):
        assert isinstance(refusal, Refusal) and refusal.is_final
    assert "same version" in lab.join("blue1", version="other").reason


def test_a_client_takes_the_seat_it_asks_for_or_any_free_one(tmp_path):
    lab = Lab(tmp_path)
    assert lab.join("blue1").seat == "blue1"
    assert "taken" in lab.join("blue1").reason
    assert lab.join(None).seat == "orange1"
    full = lab.join(None)
    assert isinstance(full, Refusal) and not full.is_final
    assert lab.join("orange2").is_final


def test_a_match_starts_once_every_seat_is_ready_and_never_for_a_client_that_only_joined(
        tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.join("blue1"), lab.join("orange1")
    lab.room.ready(blue.token, lab.clock.now)
    lab.step(blue, steps=120)
    assert lab.room.status is RoomStatus.LOBBY
    assert lab.room.frame().waiting_for == {ORANGE1}
    lab.room.ready(orange.token, lab.clock.now)
    lab.step(blue, orange)
    assert lab.room.status is RoomStatus.PLAYING and lab.room.match_id
    assert len(list(tmp_path.glob("match-*.jsonl"))) == 1


def test_silence_pauses_a_running_match_but_never_the_lobby(tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.join("blue1"), lab.join("orange1")
    lab.step(steps=round(10 * SILENCE_SECONDS / STEP))
    assert lab.room.status is RoomStatus.LOBBY and lab.room.seats[BLUE1].token == blue.token
    lab.room.ready(blue.token, lab.clock.now)
    lab.room.ready(orange.token, lab.clock.now)
    lab.step(blue, orange, steps=240)  # past the kickoff's countdown
    lab.step(blue, steps=round(SILENCE_SECONDS / STEP) + 2)
    assert lab.room.status is RoomStatus.PAUSED
    assert lab.room.frame().waiting_for == {ORANGE1}
    assert lab.room.resume(lab.clock.now).startswith("waiting for orange1")
    lab.step(blue, orange)
    assert any("heard again" in line for line in lab.news)
    assert lab.room.resume(lab.clock.now) == "resuming"
    lab.step(blue, orange, steps=RESUME_SECONDS * TICKS_PER_SECOND // TICKS_PER_STEP)
    assert lab.room.status is RoomStatus.PLAYING


def test_a_client_that_leaves_pauses_the_match_and_one_that_takes_its_seat_brings_it_back(
        tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.start_match()
    lab.step(blue, orange, steps=200)
    lab.room.leave(orange.token, "quit", lab.clock.now)
    assert lab.room.status is RoomStatus.PAUSED
    step_paused = lab.room._snapshot.step
    lab.step(blue, steps=30)
    assert lab.room._snapshot.step == step_paused
    assert lab.room.resume(lab.clock.now).startswith("waiting for orange1")
    back = lab.join("orange1")
    assert isinstance(back, Welcome)
    lab.room.ready(back.token, lab.clock.now)
    lab.step(blue, back)
    assert lab.room.resume(lab.clock.now) == "resuming"


def test_a_bot_drives_a_seat_to_the_end_of_the_match(tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.start_match()
    lab.step(blue, orange, steps=200)  # past the kickoff's countdown
    lab.room.leave(orange.token, "error", lab.clock.now)
    assert lab.room.hand_to_bot("orange1", lab.clock.now).startswith("a bot drives orange1")
    assert lab.room.resume(lab.clock.now) == "resuming"
    refusal = lab.join("orange1")
    assert isinstance(refusal, Refusal) and not refusal.is_final
    assert lab.room.frame().bots == {ORANGE1}
    lab.step(blue, steps=RESUME_SECONDS * TICKS_PER_SECOND // TICKS_PER_STEP + 60)
    assert lab.room.status is RoomStatus.PLAYING
    assert lab.room._snapshot.car(ORANGE1).controls != NO_CONTROLS


def test_the_experimenter_ends_a_match_and_the_next_waits_for_ready_with_the_next_seed(
        tmp_path):
    lab = Lab(tmp_path, seed=7)
    blue, orange = lab.start_match()
    assert lab.room.seed == 7
    lab.step(blue, orange, steps=100)
    assert lab.room.pause(lab.clock.now) == "paused"
    assert lab.room.end(lab.clock.now) == "ended"
    assert lab.room.status is RoomStatus.STOPPED
    lab.step(blue, orange, steps=10)
    lab.room.ready(blue.token, lab.clock.now)
    assert lab.room.status is RoomStatus.LOBBY and lab.room.seed == 8
    lab.room.ready(orange.token, lab.clock.now)
    lab.step(blue, orange)
    assert lab.room.status is RoomStatus.PLAYING and lab.room.matches_started == 2
    (log,) = [path for path in tmp_path.glob("match-*.jsonl")
              if json.loads(path.read_text().splitlines()[0])["seed"] == 7]
    assert json.loads(log.read_text().splitlines()[-1])["how"] == "ended by the experimenter"


def test_a_pause_in_a_kickoff_countdown_goes_on_without_another_countdown(tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.start_match()
    assert lab.room._snapshot.match.phase is Phase.COUNTDOWN
    lab.room.pause(lab.clock.now)
    assert lab.room.resume(lab.clock.now) == "playing"


def test_the_input_delay_is_the_frames_from_showing_to_applying(tmp_path):
    lab = Lab(tmp_path)
    blue, orange = lab.start_match()
    lab.step(blue, orange, steps=30)
    # Each client sent its controls with the frame before this step's as the one it showed.
    assert lab.room.frame().input_delays == (1, 1)


def test_a_match_log_replays_to_its_digests_in_another_process(tmp_path):
    lab = Lab(tmp_path, seed=11)
    blue, orange = lab.start_match()
    rng = np.random.default_rng(3)
    for step in range(900):
        throttle, steer = rng.uniform(-1, 1, 2)
        lab.step(blue, orange, controls=Controls(throttle=throttle, steer=steer,
                                                 jump=bool(rng.integers(2)),
                                                 boost=bool(rng.integers(2))))
        if step == 500:
            lab.room.leave(orange.token, "quit", lab.clock.now)
            lab.room.hand_to_bot("orange1", lab.clock.now)
            lab.room.resume(lab.clock.now)
            orange = None
            break
    lab.step(blue, steps=400)
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    code = ("import sys; from soccar_gym.lan.match_log import replay_match; "
            "replay = replay_match(sys.argv[1]); print(replay.steps, len(replay.mismatched_steps))")
    result = subprocess.run([sys.executable, "-c", code, str(log)], capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stderr
    output = result.stdout.split()
    steps = sum(1 for line in log.read_text().splitlines() if '"type": "step"' in line)
    assert output == [str(steps), "0"] and steps > 700


def lines_of(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def play_alone(lab, setup, steps):
    """Blue's first car joins a match of ``setup`` and drives ``steps`` steps of it."""
    blue = lab.join("blue1", setup=setup)
    lab.room.ready(blue.token, lab.clock.now)
    lab.step(blue)
    rng = np.random.default_rng(5)
    for _ in range(steps):
        throttle, steer = rng.uniform(-1, 1, 2)
        lab.step(blue, controls=Controls(throttle=throttle, steer=steer,
                                         boost=bool(rng.integers(2))))
    return blue


def with_kilobyte(bot, monkeypatch):
    """Skip a test of Kilobyte where its weights are not; else give the test this computer's."""
    if bot.startswith("kilobyte"):
        if store.find_kilobyte_weights(REAL_STORE) is None:
            pytest.skip("Kilobyte's weights are not on this computer: soccar-bots fetch "
                        "kilobyte")
        monkeypatch.setenv(store.STORE_VARIABLE, str(REAL_STORE))


def replayed_without_bots(log, monkeypatch):
    """A log's replay, and the specs of the bots built for it."""
    built = []
    real = registry.MatchBots.__init__

    def watched(self, bots, *arguments, **keywords):
        built.extend(description.spec for description in bots.values())
        real(self, bots, *arguments, **keywords)

    monkeypatch.setattr(registry.MatchBots, "__init__", watched)
    return replay_match(log), built


@pytest.mark.parametrize("bot", ["beast", "kilobyte?skill=5"])
def test_a_match_with_a_chosen_bot_is_logged_with_it_and_replays_without_it(
        tmp_path, monkeypatch, bot):
    with_kilobyte(bot, monkeypatch)
    lab = Lab(tmp_path, seed=3, bots={"orange1": bot, "orange2": "beast"})
    play_alone(lab, Setup(1, ("blue1",), 120), 1499)
    assert f"bots: orange1 {bot}" in lab.news[-1]
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    header, *records = lines_of(log)
    assert header["format"] == 2 and header["bots"] == {"orange1": bot}
    details = header["bot_details"]["orange1"]
    assert details["kind"] == "builtin" and details["deterministic"] is True
    assert (details["sha256"] is None) == (bot == "beast")
    steps = [record for record in records if record["type"] == "step"]
    assert len(steps) == 1500
    assert all(list(step["bot_controls"]) == ["orange1"] and list(step["controls"]) == ["blue1"]
               for step in steps)
    assert len({tuple(step["bot_controls"]["orange1"]) for step in steps}) > 5
    # Replayed with no bot to build but the chaser, which is then not asked: the bot's car is
    # given the controls the log holds. A 1v1 replays step for step.
    replay, built = replayed_without_bots(log, monkeypatch)
    assert built == ["chaser"]
    assert (replay.steps, replay.mismatched_steps) == (1500, ())
    # Other controls for the bot's car, another match: the log's are what the replay obeys.
    changed = tmp_path / "changed.jsonl"
    lines = [header, *records]
    for record in lines:
        if record["type"] == "step" and record["step"] >= 400:
            record["bot_controls"]["orange1"] = [1.0, 1.0, 0.0, 0.0, 0.0, False, True, False]
    changed.write_text("".join(json.dumps(line) + "\n" for line in lines))
    mismatched = replay_match(changed).mismatched_steps
    assert mismatched[0] == 400 and len(mismatched) > 500
    del steps[700]["bot_controls"]["orange1"]
    changed.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="lacks the controls of orange1's bot"):
        replay_match(changed)


@pytest.mark.parametrize("bot", ["beast", "kilobyte?skill=5"])
def test_each_car_no_player_has_is_logged_with_its_bot_and_its_controls(
        tmp_path, monkeypatch, bot):
    with_kilobyte(bot, monkeypatch)
    lab = Lab(tmp_path, seed=3, bots={"orange1": bot, "orange2": "beast", "blue3": "beast"})
    play_alone(lab, Setup(2, ("blue1",), 120), 1499)
    assert any(f"bots: blue2 chaser, orange1 {bot}, orange2 beast" in line for line in lab.news)
    assert f"  orange1: the bot {bot}" in lab.room.describe(lab.clock.now)
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    header, *records = lines_of(log)
    assert header["bots"] == {"blue2": "chaser", "orange1": bot, "orange2": "beast"}
    assert sorted(header["bot_details"]) == ["blue2", "orange1", "orange2"]
    steps = [record for record in records if record["type"] == "step"]
    assert all(sorted(step["bot_controls"]) == ["blue2", "orange1", "orange2"]
               and sorted(step["controls"]) == ["blue1"] for step in steps)
    replay, built = replayed_without_bots(log, monkeypatch)
    assert built == ["chaser", "chaser", "chaser"] and len(steps) == 1500
    assert (replay.steps, replay.mismatched_steps) == (1500, ())


def test_a_3v3_replays_step_for_step_through_its_cars_meeting(tmp_path):
    # This match left its log at step 858, where cars touch, in most processes that replayed
    # it, until every arena stepped its cars in the same order (test_engine.py).
    lab = Lab(tmp_path, seed=49)
    play_alone(lab, Setup(3, ("blue1",), 120), 1199)
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    for _ in range(3):                                    # Each replay in an arena of its own.
        replay = replay_match(log)
        assert (replay.steps, replay.mismatched_steps) == (1200, ())


def test_a_seat_handed_to_a_bot_replays_from_its_logged_controls_too(tmp_path):
    lab = Lab(tmp_path, seed=11, bots={"orange1": "beast"})
    blue, orange = lab.start_match()                      # Both seats are clients': no bot.
    lab.step(blue, orange, steps=300)
    lab.room.leave(orange.token, "quit", lab.clock.now)
    lab.room.hand_to_bot("orange1", lab.clock.now)
    lab.room.resume(lab.clock.now)
    lab.step(blue, steps=600)
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    header, *records = lines_of(log)
    assert header["bots"] == {} and header["bot_details"] == {}
    steps = [record for record in records if record["type"] == "step"]
    assert steps[0]["bot_controls"] == {} and sorted(steps[-1]["bot_controls"]) == ["orange1"]
    replay = replay_match(log)
    assert replay.steps == len(steps) > 600 and replay.mismatched_steps == ()


def test_a_log_of_format_1_still_replays_with_the_chaser_at_its_bots_wheels(tmp_path):
    lab = Lab(tmp_path, seed=4)
    play_alone(lab, Setup(1, ("blue1",), 120), 899)
    lab.room.end(lab.clock.now)
    (log,) = tmp_path.glob("match-*.jsonl")
    # What a server wrote before its bots could be chosen: no bots, no controls of theirs.
    lines = lines_of(log)
    assert lines[0]["format"] == 2 and lines[0]["bots"] == {"orange1": "chaser"}
    lines[0]["format"] = 1
    del lines[0]["bots"], lines[0]["bot_details"]
    for line in lines:
        line.pop("bot_controls", None)
    old = tmp_path / "format-1.jsonl"
    old.write_text("".join(json.dumps(line) + "\n" for line in lines))
    replay = replay_match(old)
    assert (replay.steps, replay.mismatched_steps) == (900, ())
    lines[0]["format"] = 3
    old.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="not a match log of format 1 or 2"):
        replay_match(old)


@pytest.mark.parametrize("bot, built", [("beast", ["lobby"]), ("chaser", [])])
def test_beasts_ball_predictor_is_built_in_the_lobby_after_the_join_is_answered(
        tmp_path, monkeypatch, bot, built):
    lab = Lab(tmp_path, bots={"orange1": bot})
    seen = []
    real = MatchSimulation.warm_up

    def watched(self):
        seen.append(lab.room.status.value)
        real(self)

    monkeypatch.setattr(MatchSimulation, "warm_up", watched)
    blue = lab.join("blue1", setup=Setup(1, ("blue1",), 20))
    assert seen == []                                     # The join is answered first.
    digest = snapshot_digest(lab.room._snapshot)
    lab.step(blue)
    assert seen == built and snapshot_digest(lab.room._simulation.snapshot()) == digest
    lab.room.ready(blue.token, lab.clock.now)
    lab.step(blue, steps=240)                             # Into the first kickoff and past it.
    assert lab.room.status is RoomStatus.PLAYING and seen == built


@pytest.mark.parametrize("beasts, said", [(1, False), (2, True)])
def test_a_match_with_several_beasts_begins_with_a_word_on_its_step_times(
        tmp_path, beasts, said):
    lab = Lab(tmp_path, bots=dict.fromkeys(["orange1", "orange2"][:beasts], "beast"))
    blue = lab.join("blue1", setup=Setup(2, ("blue1",), 20))
    lab.room.ready(blue.token, lab.clock.now)
    lab.step(blue, steps=2)
    word = ("2 cars on beast: its turns are long, and a step in a few hundred can take longer "
            "than the 16.7 ms a step has, its frame going out late")
    assert lab.room.status is RoomStatus.PLAYING and (word in lab.news) == said


def test_a_room_is_given_only_bots_that_run_inside_the_match(tmp_path):
    with pytest.raises(ValueError, match="bots: 'orange4' is no car of a match, which are"):
        Lab(tmp_path, bots={"orange4": "beast"})
    with pytest.raises(ValueError, match="bots: orange1's bot 'nobody' is not one of"):
        Lab(tmp_path, bots={"orange1": "nobody"})
    hosted = registry.BotDescription("file:/somewhere/bot.toml", "file", "/somewhere/bot.toml",
                                     None, "00", "not stated", False, {}, object())
    with pytest.raises(ValueError, match="bots: orange1's bot 'file:/somewhere/bot.toml' is "
                                         "a program that runs beside the match, and a server "
                                         "plays the bots that run inside it"):
        Lab(tmp_path, bots={"orange1": hosted})
    # A bot named for a car that a client drives, or that the match does not have, waits.
    lab = Lab(tmp_path, bots={"orange1": "beast", "orange3": "beast"})
    lab.start_match()
    assert lab.room._simulation.bots == {}


def _entries(sequences, controls=NO_CONTROLS):
    return [ControlsEntry(sequence, 0, controls) for sequence in sequences]


def test_the_queue_takes_each_entry_once_in_order_and_holds_the_last_while_one_is_late():
    queue = ControlsQueue()
    jump = Controls(jump=True)
    queue.add(_entries([1]))
    queue.add(_entries([2, 1], jump))
    assert [queue.take().entry.sequence, queue.take().entry.sequence] == [1, 2]
    late = queue.take()
    assert late.entry is None and late.controls == jump
    queue.add(_entries([5, 4, 3]))
    assert queue.take().entry.sequence == 3


def test_a_jittery_lossy_client_loses_no_one_step_jump():
    rng = np.random.default_rng(0)
    queue, in_flight, jumps_sent, jumps_applied = ControlsQueue(), [], [], []
    history = []
    for sequence in range(1, 3001):
        jump = bool(rng.random() < 0.1)
        history.append(ControlsEntry(sequence, 0, Controls(jump=jump)))
        if jump:
            jumps_sent.append(sequence)
        datagram = list(reversed(history[-4:]))
        if rng.random() > 0.05:  # 5% of datagrams lost
            in_flight.append((sequence + rng.integers(0, 3), datagram))  # 0 to 2 steps late
        for arrived in [flight for flight in in_flight if flight[0] <= sequence]:
            queue.add(arrived[1])
            in_flight.remove(arrived)
        take = queue.take()
        if take.entry is not None and take.controls.jump:
            jumps_applied.append(take.entry.sequence)
    # Each jump once and in order; all of them but those before the queue started (its first
    # datagram's newest entry) and those still in flight at the end.
    assert jumps_applied == sorted(set(jumps_applied))
    assert {jump for jump in jumps_sent if 10 < jump <= 2990} <= set(jumps_applied)


def test_a_client_running_ahead_has_its_oldest_entry_dropped_after_a_while():
    queue = ControlsQueue()
    queue.add(_entries([1]))
    sequence, dropped = 1, 0
    for step in range(QUEUE_DEEP_STEPS + QUEUE_TARGET + 2):
        sequence += 2 if step < QUEUE_TARGET + 1 else 1
        queue.add(_entries(range(sequence, sequence - 4, -1)))
        dropped += queue.take().dropped
    assert dropped == 1


def test_a_burst_drops_back_to_the_target_at_once():
    queue = ControlsQueue()
    queue.add(_entries([1]))
    queue.add(_entries(range(QUEUE_BURST + 5, 1, -1)))
    take = queue.take()
    assert take.dropped == QUEUE_BURST + 4 - QUEUE_TARGET
    assert take.entry.sequence == 1


@pytest.mark.parametrize("seat", [None, "blue1"])
def test_a_room_without_a_setup_refuses_a_client_without_one(tmp_path, seat):
    refusal = Lab(tmp_path).join(seat, setup=None)
    assert isinstance(refusal, Refusal) and "no match yet" in refusal.reason
