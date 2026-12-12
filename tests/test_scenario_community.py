"""The community's training packs: read from a release's archive, converted, kept as a
collection, and removed again. The packs here are made up in the test: none of the community's
is in the repository."""

import gzip
import hashlib
import io
import json
import math
import tarfile

import pytest

from soccar_gym.env import SoccarEnv
from soccar_gym.scenarios import PLAYER, community
from soccar_gym.scenarios.cli import main
from soccar_gym.scenarios.demos import Demonstration, read_take
from soccar_gym.scenarios.files import collections, find, load_pack, pack_files, user_folder

MEMBER = "tools-1.0/data/packs.jsonl.gz"


def shot(ball=(0.0, 3000.0, 100.0), launch=(0.0, 500.0, 300.0), car=(0.0, 1000.0, 25.05),
         yaw=math.pi / 2, seconds=8.0):
    return {"time_limit": seconds,
            "ball": {"position": list(ball), "linear_velocity": list(launch),
                     "euler_angles": [0.0, 0.0, 0.0]},
            "car": {"position": list(car), "linear_velocity": [0.0, 0.0, 0.0],
                    "euler_angles": [-0.01, yaw, 0.0]}}


def training_pack(title, code, shots, kind="Striker", author="Someone", tags=("Shots",),
                  difficulty="Pro"):
    return {"metadata": {"title": title, "code": code, "author": author, "map": "Park_P",
                         "tags": list(tags), "type": kind, "difficulty": difficulty},
            "shots": shots}


PACKS = [
    training_pack("Ground Shots", "AAAA-1111-2222-3333", [
        shot(),
        shot(ball=(0.0, 9000.0, 100.0)),                         # another map's pitch
        shot(ball=(500.0, 2000.0, 800.0), launch=(0.0, 0.0, 0.0), yaw=4.5, seconds=2.0)]),
    training_pack("Ground Shots", "AAAA-9999-2222-3333", [shot()], author="Another"),
    training_pack("Saves", "BBBB-1111-2222-3333", [
        shot(ball=(0.0, -1500.0, 93.0), launch=(0.0, -1500.0, 0.0), car=(0.0, -5400.0, 17.0))],
        kind="Goalie", tags=("Saves", "Defense"), difficulty="Unknown"),
    training_pack('A "quoted"\n\x07title \\ of note', "CCCC-1111-2222-3333", [shot()], tags=()),
    training_pack("Elsewhere", "DDDD-1111-2222-3333", [shot(car=(6000.0, 0.0, 17.0))]),
    training_pack("Hoops", "EEEE-1111-2222-3333", [shot()], kind="Hoops"),
]
SOURCE = community.Source("tools", "1.0", "https://example.invalid/tools-1.0.tar.gz", "", MEMBER)


def data_file(packs=PACKS):
    return gzip.compress("\n".join(json.dumps(pack) for pack in packs).encode())


def archive(packs=PACKS, member=MEMBER):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in (("tools-1.0/setup.py", b"raise SystemExit('never run')\n"),
                           (member, data_file(packs))):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return out.getvalue()


@pytest.fixture
def installed(tmp_path):
    folder = tmp_path / "packs"
    return folder, community.install(community.read_packs(archive(), MEMBER), SOURCE, folder)


def test_the_packs_are_read_from_the_release_or_from_its_data_file_and_nothing_is_unpacked(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert community.read_packs(archive(), MEMBER) == PACKS
    assert community.read_packs(data_file(), MEMBER) == PACKS
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(community.CommunityPacksError, match="the archive has no"):
        community.read_packs(archive(member="tools-1.0/other.gz"), MEMBER)
    for junk in (b"not packs at all", gzip.compress(b"[1, 2]\n"), gzip.compress(b"{oops\n")):
        with pytest.raises(community.CommunityPacksError, match="does not hold packs"):
            community.read_packs(junk, MEMBER)


def test_each_training_pack_becomes_a_pack_that_names_its_author_title_and_code(installed):
    folder, report = installed
    assert sorted(path.name for path in folder.iterdir()) == [
        "README.txt", "a-quoted-title-of-note-cccc.toml", "ground-shots-aaaa.toml",
        "ground-shots-aaaa9999.toml", "saves-bbbb.toml"]
    pack = load_pack(folder / "ground-shots-aaaa.toml")
    assert (pack.title, pack.author, pack.tags) == ("Ground Shots", "Someone",
                                                    ("Striker", "Shots"))
    assert pack.description == "Striker pack by Someone, Pro. Code AAAA-1111-2222-3333."
    assert pack.source == "Rocket League training pack AAAA-1111-2222-3333, as decoded in " \
                          "tools 1.0"
    assert load_pack(folder / "ground-shots-aaaa9999.toml").author == "Another"
    assert load_pack(folder / "saves-bbbb.toml").description == \
        "Goalie pack by Someone. Code BBBB-1111-2222-3333."
    # A title is a line of printable text, whatever the pack's maker typed.
    assert load_pack(folder / "a-quoted-title-of-note-cccc.toml").title == \
        'A "quoted"title \\ of note'
    assert "their authors' work" in (folder / "README.txt").read_text()


def test_what_starts_outside_the_arena_is_left_out_and_reported(installed):
    folder, report = installed
    assert (report.packs, report.shots) == (4, 5)
    assert dict(report.left_out) == {
        "the ball starts outside this arena (a pack made for another map)": 1,
        "the car starts outside this arena (a pack made for another map)": 1}
    assert report.packs_left_out == [
        "Elsewhere (DDDD-1111-2222-3333): none of its 1 shots starts in this arena",
        "Hoops (EEEE-1111-2222-3333): neither a striker's nor a goalie's pack"]
    assert report.lines()[0] == f"4 packs, 5 shots, written to {folder}"
    # The shots keep the numbers they have in the game.
    assert [scenario.name for scenario in
            load_pack(folder / "ground-shots-aaaa.toml").scenarios] == ["shot-01", "shot-03"]


def test_a_strikers_shot_passes_on_a_goal_and_plays_on_until_the_ball_lands(installed):
    first, third = load_pack(installed[0] / "ground-shots-aaaa.toml").scenarios
    assert (first.passes, first.fails, first.after_time, first.time_limit) == \
        (("goal",), ("conceded",), "until_ball_lands", 8.0)
    assert (first.unlimited_boost, first.pads, first.demo) == (True, False, None)
    assert (first.ball.position, first.ball.velocity) == ((0.0, 3000.0, 100.0),
                                                          (0.0, 500.0, 300.0))
    car = first.cars[PLAYER]
    # On its wheels, whatever height the pack's marker has, and level.
    assert car.position == (0.0, 1000.0, 17.0) and (car.pitch, car.roll) == (0.0, 0.0)
    assert math.degrees(car.yaw) == pytest.approx(90.0)
    # A ball set at rest in the air drops, as in the game; an angle is one of -180 to 180.
    assert third.ball.velocity == (0.0, 0.0, -0.01) and third.time_limit == 2.0
    assert math.degrees(third.cars[PLAYER].yaw) == pytest.approx(math.degrees(4.5) - 360.0, abs=0.01)


def test_a_goalies_shot_passes_on_a_save_or_at_the_end_and_fails_on_a_goal(installed):
    save, = load_pack(installed[0] / "saves-bbbb.toml").scenarios
    assert (save.passes, save.fails, save.after_time) == (("save",), ("conceded",), "pass")
    assert save.ball.position == (0.0, -1500.0, 93.15)       # not in the floor
    assert save.cars[PLAYER].position == (0.0, -5400.0, 17.0)       # in its goal


def test_a_download_is_kept_only_with_the_pinned_sha256(tmp_path, monkeypatch):
    data = archive()
    asked = []

    def urlopen(request, timeout):
        asked.append((request.full_url, request.get_header("User-agent"), timeout))
        return io.BytesIO(data)

    monkeypatch.setattr(community.urllib.request, "urlopen", urlopen)
    pinned = community.Source("tools", "1.0", SOURCE.url, hashlib.sha256(data).hexdigest(),
                              MEMBER)
    report = community.fetch(pinned, folder=tmp_path / "packs")
    assert report.packs == 4 and asked == [(SOURCE.url, "soccar-gym", 60)]
    other = community.Source("tools", "1.0", SOURCE.url, "0" * 64, MEMBER)
    with pytest.raises(community.CommunityPacksError, match="not the file that was pinned"):
        community.fetch(other, folder=tmp_path / "other")
    assert not (tmp_path / "other").exists()

    def no_network(request, timeout):
        raise community.urllib.error.URLError("no route")

    monkeypatch.setattr(community.urllib.request, "urlopen", no_network)
    with pytest.raises(community.CommunityPacksError, match="give the file with --from"):
        community.fetch(pinned, folder=tmp_path / "other")


def test_the_release_soccar_gym_pins_is_rlgym_tools_source_on_pypi():
    source = community.RLGYM_TOOLS
    assert source.url.startswith("https://files.pythonhosted.org/") \
        and source.url.endswith("/rlgym_tools-2.6.5.tar.gz") and len(source.sha256) == 64
    assert source.member.endswith("/training_pack_states.jsonl.gz")


def test_a_fetch_replaces_what_the_last_one_wrote_and_remove_leaves_other_files(installed):
    folder, _ = installed
    own = ('[[scenario]]\nname = "{}"\ntime_limit = false\n'
           '[scenario.cars.blue1]\nposition = [0, 0, 17]\n')
    (folder / "mine.toml").write_text(own.format("mine"))
    (folder / "saves-bbbb.toml").write_text(own.format("my-saves"))
    report = community.install(PACKS[:1] + PACKS[2:3], SOURCE, folder)
    # The pack a fetch no longer has is gone; the player's file of a pack's name stays.
    assert sorted(path.name for path in folder.glob("*.toml")) == [
        "ground-shots-aaaa.toml", "mine.toml", "saves-bbbb.toml"]
    assert report.packs == 1 and "saves-bbbb.toml is there" in report.packs_left_out[-1]
    assert load_pack(folder / "saves-bbbb.toml").scenarios[0].name == "my-saves"
    assert community.remove(folder) == 1
    assert sorted(path.name for path in folder.iterdir()) == ["mine.toml", "saves-bbbb.toml"]
    (folder / "mine.toml").unlink()
    (folder / "saves-bbbb.toml").unlink()
    community.install(PACKS[:1], SOURCE, folder)
    assert community.remove(folder) == 1 and not folder.exists() and community.remove(folder) == 0


def test_the_command_fetches_into_the_players_folder_as_a_collection_and_removes(
        tmp_path, capsys):
    file = tmp_path / "release.tar.gz"
    file.write_bytes(archive(member=community.RLGYM_TOOLS.member))
    main(["fetch", "--from", str(file)])
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == f"4 packs, 5 shots, written to {community.collection_folder()}"
    assert "left out, 1 shot: the ball starts outside this arena" in printed[1]
    assert printed[-2].startswith("Play them from Training in soccar-play's menu")
    assert "soccar-scenarios examples looks for them" in printed[-1]
    assert community.collection_folder() == user_folder() / "community-packs"
    # A collection's packs are listed apart from the player's own, and named as any pack is.
    assert list(collections()) == ["community-packs"]
    assert sorted(collections()["community-packs"]) == [
        "a-quoted-title-of-note-cccc", "ground-shots-aaaa", "ground-shots-aaaa9999",
        "saves-bbbb"]
    assert "saves-bbbb" not in pack_files()
    pack, place = find("ground-shots-aaaa/shot-03")
    assert (pack.title, place) == ("Ground Shots", 1)
    with pytest.raises(ValueError, match="nor among the 4 of community-packs"):
        find("ground-shots")
    env = SoccarEnv(scenario="saves-bbbb", attempt_start="now")
    _, info = env.reset(seed=0)
    assert info["scenario"] == "saves-bbbb/shot-01"
    assert env.provenance()["scenarios"]["pack"] == "saves-bbbb"
    main(["remove"])
    assert capsys.readouterr().out.startswith("4 packs removed from")
    assert collections() == {}
    with pytest.raises(SystemExit, match="soccar-scenarios: error: .*missing"):
        main(["fetch", "--from", str(tmp_path / "missing")])


EASY = training_pack("Easy", "FFFF-1111-2222-3333", [
    shot(ball=(0.0, 4000.0, 93.15), launch=(0.0, 0.0, 0.0), car=(0.0, 2500.0, 17.0)),   # open goal
    shot(ball=(0.0, 1000.0, 1900.0), launch=(0.0, 0.0, 0.0), car=(0.0, -5000.0, 17.0),
         yaw=-math.pi / 2, seconds=1.0)])                       # out of reach, facing away


def test_an_example_is_looked_for_by_playing_each_shot_and_kept_in_its_file(tmp_path,
                                                                            monkeypatch):
    folder = tmp_path / "packs"
    community.install([EASY], SOURCE, folder)
    (folder / "mine.toml").write_text(
        '[[scenario]]\nname = "mine"\npasses = ["goal"]\n[scenario.cars.blue1]\n'
        'position = [0, 0, 17]\n')
    monkeypatch.setattr(community, "_candidates",
                        lambda kind: [{"driver": "pilot", "aim": "shot"}])
    told = []
    examples = community.add_examples(folder, processes=1, report=told.append)
    assert (examples.shots, dict(examples.found)) == (2, {"pilot": 1})
    assert told == ["1 of 1 packs: 1 of 2 shots have an example"]
    assert examples.lines() == ["1 of 2 shots have an example now, 1 by pilot",
                                "1 have none: no driver passes them"]
    first, second = load_pack(folder / "easy-ffff.toml").scenarios
    assert (first.demo, second.demo) == ({"driver": "pilot", "aim": "shot"}, None)
    assert load_pack(folder / "mine.toml").scenarios[0].demo is None      # not a fetched pack
    # The example found is one that passes, and a second search leaves it alone.
    assert Demonstration(first).play().outcome == "passed"
    again = community.add_examples(folder, processes=1)
    assert (again.shots, dict(again.found)) == (1, {})
    assert community.remove(folder) == 1


def test_a_driver_that_fails_on_a_shot_is_no_example_of_it(tmp_path, monkeypatch):
    folder = tmp_path / "packs"
    community.install([EASY], SOURCE, folder)

    def fails(self, steps=6000):
        raise ZeroDivisionError("float division by zero")

    monkeypatch.setattr(Demonstration, "play", fails)
    examples = community.add_examples(folder, processes=1)
    assert (examples.shots, dict(examples.found)) == (2, {})


def test_a_goalies_shot_that_only_runs_out_of_time_gets_no_example(tmp_path, monkeypatch):
    folder = tmp_path / "packs"
    far = shot(ball=(0.0, 3000.0, 93.15), launch=(0.0, 0.0, 0.0), car=(0.0, -5000.0, 17.0),
               seconds=1.0)                           # passes with nothing done, a second on
    community.install([training_pack("Far", "ABAB-1111-2222-3333", [far], kind="Goalie")],
                      SOURCE, folder)
    monkeypatch.setattr(community, "_candidates",
                        lambda kind: [{"driver": "pilot", "aim": "block"}])
    examples = community.add_examples(folder, processes=1)
    assert (examples.shots, dict(examples.found)) == (1, {})


def test_a_bot_that_is_asked_first_leaves_its_passing_attempt_as_a_recording(tmp_path):
    folder = tmp_path / "packs"
    community.install([EASY], SOURCE, folder)
    told = community.add_examples(folder, processes=1, bots=["beast"])
    assert (told.shots, dict(told.found)) == (2, {"beast": 1})
    assert told.lines()[1] == "1 have none: no driver passes them"
    recordings = folder / "examples" / "easy-ffff.npz"
    first, second = load_pack(folder / "easy-ffff.toml").scenarios
    assert first.demo == {"driver": "recorded", "file": str(recordings), "take": "shot-01",
                          "by": "beast"}
    assert 'file = "examples/easy-ffff.npz"' in (folder / "easy-ffff.toml").read_text()
    assert second.demo is None
    # What is kept is the attempt: its controls, a row a step, which pass the shot again.
    steps = read_take(recordings, "shot-01")
    assert steps.shape[1] == 8 and steps.dtype == "float32"
    status = Demonstration(first).play()
    assert (status.outcome, status.reason) == ("passed", "goal")
    assert round(status.seconds * 60) == len(steps)             # 60 steps a second
    # Searching again forgets the examples there are, and their recordings with them.
    again = community.add_examples(folder, processes=1, again=True)
    assert (again.shots, dict(again.found)) == (2, {"pilot": 1})
    assert not recordings.exists()
    community.add_examples(folder, processes=1, bots=["beast"], again=True)
    assert recordings.exists() and community.remove(folder) == 1
    assert not folder.exists()                       # the recordings went with the packs
    with pytest.raises(ValueError, match="nobody"):
        community.add_examples(folder, bots=["nobody"])


def test_the_command_asks_the_bots_it_is_given_and_the_best_that_were_fetched(capsys,
                                                                             monkeypatch):
    assert community.fetched_bots(["beast", "rlbot:no/such"]) == (["beast"], ["rlbot:no/such"])
    community.install([EASY], SOURCE, community.collection_folder())
    main(["examples", "--bots", "--bot", "beast", "--processes", "1"])
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("Not on this computer, so not asked: rlbot:rolv/ripple/1.1, ")
    assert printed[-2] == "1 of 2 shots have an example now, 1 by beast"
    with pytest.raises(SystemExit, match="soccar-scenarios: error: .*nobody"):
        main(["examples", "--bot", "nobody"])


def test_the_drivers_tried_are_the_pilot_then_beast():
    assert community._candidates("Striker") == [{"driver": "pilot", "aim": "shot"},
                                                {"driver": "beast"}]
    assert community._candidates("Goalie")[0] == {"driver": "pilot", "aim": "block"}


def test_the_command_looks_for_examples(tmp_path, capsys, monkeypatch):
    community.install([EASY], SOURCE, community.collection_folder())
    monkeypatch.setattr(community, "_candidates",
                        lambda kind: [{"driver": "pilot", "aim": "shot"}])
    main(["examples", "--processes", "1"])
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "1 of 2 shots have an example now, 1 by pilot",
        "1 have none: no driver passes them"]
