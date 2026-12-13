"""Packs of scenarios as TOML files: what a file says, where packs are found, what is refused."""

import hashlib
import math

import pytest

from soccar_gym.match import Car, Team
from soccar_gym.scenarios import PLAYER
from soccar_gym.scenarios.files import (BUILT_IN_FOLDER, ScenarioFileError, find, load_pack,
                                        pack_files, user_folder)

PACK = """
[pack]
title = "Two shots"
description = "For the tests."

[[scenario]]
name = "first"
title = "First"
instructions = "Score"
explanation = '''
Hold {boost}.
The ball is in the air.'''
passes = ["goal"]
fails = ["ball_landed"]
time_limit = 6
after_time = "until_ball_lands"
boost = 40
unlimited_boost = false
pads = true

[scenario.ball]
position = [100, 2000, 300]
velocity = [0, 500, 200]
angular_velocity = [1, 2, 3]

[scenario.cars.blue1]
position = [0, 0, 17]
yaw = 90
speed = 1000

[scenario.cars.orange1]
position = [0, 4000, 17]
yaw = -90
bot = "chaser"

[[scenario]]
name = "second"
passes = ["gates"]
ball = false

[scenario.cars.blue1]
position = [0, 0, 600]
pitch = 30
speed = 100
jumped_ago = 1.4
boost = 12

[[scenario.gates]]
position = [0, 1000, 500]
radius = 200
normal = [0, 2, 0]
one_way = true
"""


@pytest.fixture
def pack_file(tmp_path):
    path = tmp_path / "two-shots.toml"
    path.write_text(PACK)
    return path


def test_a_pack_file_reads_into_its_scenarios(pack_file):
    pack = load_pack(pack_file)
    assert (pack.name, pack.title, pack.description) == ("two-shots", "Two shots",
                                                         "For the tests.")
    # Of the file's bytes: its line ends are the platform's.
    assert pack.sha256 == hashlib.sha256(pack_file.read_bytes()).hexdigest()
    first, second = pack.scenarios
    assert (first.name, first.title, first.instructions) == ("first", "First", "Score")
    assert first.explanation == "Hold {boost}.\nThe ball is in the air."
    assert second.explanation == ""
    assert (first.passes, first.fails) == (("goal",), ("ball_landed",))
    assert (first.time_limit, first.after_time) == (6, "until_ball_lands")
    assert (first.boost, first.unlimited_boost, first.pads) == (40, False, True)
    assert first.ball.position == (100, 2000, 300) and first.ball.velocity == (0, 500, 200)
    assert first.ball.angular_velocity == (1, 2, 3)
    assert first.cars[Car(Team.ORANGE, 1)].bot == "chaser"
    assert first.cars[Car(Team.ORANGE, 1)].yaw == pytest.approx(-math.pi / 2)
    assert second.ball is None and second.time_limit == 10
    assert (second.unlimited_boost, second.pads, second.boost) == (True, False, 100)
    gate, = second.gates
    assert (gate.position, gate.radius, gate.normal, gate.one_way) == (
        (0, 1000, 500), 200, (0, 1, 0), True)


def test_angles_are_degrees_and_a_speed_is_along_the_nose(pack_file):
    first, second = load_pack(pack_file).scenarios
    assert first.cars[PLAYER].yaw == pytest.approx(math.pi / 2)
    assert first.cars[PLAYER].velocity == pytest.approx((0, 1000, 0), abs=1e-9)
    car = second.cars[PLAYER]
    assert car.pitch == pytest.approx(math.radians(30))
    assert car.velocity == pytest.approx((100 * math.cos(car.pitch), 0, 50))
    assert (car.jumped_ago, car.boost) == (1.4, 12)


def test_a_pack_and_one_of_its_scenarios_are_found_by_path_and_by_name(pack_file):
    pack, place = find(str(pack_file))
    assert place is None and len(pack.scenarios) == 2
    assert find(f"{pack_file}/second")[1] == 1
    user_folder().mkdir(parents=True)
    (user_folder() / "mine.toml").write_text(PACK)
    assert "mine" in pack_files() and "basics" in pack_files()
    pack, place = find("mine/second")
    assert (pack.name, place) == ("mine", 1)
    assert (pack.index("first"), pack.index(1)) == (0, 1)


def test_a_pack_says_who_made_it_what_it_trains_and_where_it_comes_from(tmp_path):
    path = tmp_path / "theirs.toml"
    path.write_text(PACK.replace('title = "Two shots"', 'title = "Two shots"\nauthor = "Ada"\n'
                                 'tags = ["Shots", "Aerials"]\nsource = "a training pack"'))
    pack = load_pack(path)
    assert (pack.author, pack.tags, pack.source) == ("Ada", ("Shots", "Aerials"),
                                                     "a training pack")
    path.write_text(PACK)
    assert (load_pack(path).author, load_pack(path).tags, load_pack(path).source) == ("", (), "")
    path.write_text(PACK.replace('title = "Two shots"', 'title = "Two shots"\ntags = "Shots"'))
    with pytest.raises(ScenarioFileError, match="tags are a list of texts"):
        load_pack(path)


def test_a_pack_of_the_players_does_not_hide_one_of_soccar_gyms(pack_file):
    user_folder().mkdir(parents=True)
    (user_folder() / "basics.toml").write_text(PACK)
    assert pack_files()["basics"].parent == BUILT_IN_FOLDER


@pytest.mark.parametrize("reference, problem", [
    ("nowhere", "no pack 'nowhere'"), ("basics/no-such", "has no scenario 'no-such'"),
    ("somewhere/else.toml", "no file"), ("", "PACK or PACK/SCENARIO")])
def test_a_reference_to_nothing_is_refused(reference, problem):
    with pytest.raises(ValueError, match=problem):
        find(reference)


@pytest.mark.parametrize("old, new, problem", [
    ('name = "first"', 'name = "First one"', "scenario First one.*name"),
    ('passes = ["goal"]', 'passes = ["score"]', r"scenario first: .*\['score'\] are not marks"),
    ("yaw = 90\nspeed", 'yaw = "north"\nspeed', "scenario first: cars.blue1.yaw 'north'"),
    ("speed = 1000", "speed = 1000\nvelocity = [0, 0, 0]", "speed along its nose, or velocity"),
    ("[scenario.cars.orange1]", "[scenario.cars.green1]", "cars.green1: a car's name"),
    ('title = "First"', 'title = "First"\ndifficulty = 3', r"has no \['difficulty'\]"),
    ("radius = 200", "radius = -1", "scenario second: .*radius"),
    ("time_limit = 6", "time_limit = true", "time_limit: seconds, or false"),
    ("Hold {boost}.", "Hold {nitro}.",
     r"scenario first: its explanation: \{nitro\} is not an input"),
    ('instructions = "Score"', 'instructions = "Press {fire}"', "scenario first: its instructions"),
    ("time_limit = 6", 'time_limit = 6\ndemo = { driver = "magic" }',
     "scenario first: demo: driver 'magic' is not one of"),
    ("time_limit = 6", 'time_limit = 6\ndemo = { driver = "pilot", wings = 2 }',
     "scenario first: demo: driver 'pilot': .*wings"),
    ("time_limit = 6", 'time_limit = 6\ndemo = "pilot"', "scenario first: demo"),
    ("time_limit = 6", "time_limit = 6\nball_cam = 0", "scenario first: ball_cam is true or"),
    ('name = "second"', 'name = "first"', r"scenarios \['first'\] are there twice"),
    ("[scenario.ball]\nposition = [100, 2000, 300]", "[scenario.ball]\nposition = [100, 2000]",
     "scenario first: .*position"),
    ("[pack]", "[pack]\nmaker = 3", r"\[pack\] has no \['maker'\]"),
    ("[pack]", "[pack]\nauthor = 3", r"\[pack\]: title, description, author and source are"),
    ('[[scenario]]\nname = "first"', '[[scenario]]', "scenario number 1: it has no name"),
    ("[pack]", "[pack", "not a TOML file"),
])
def test_a_file_that_does_not_make_a_pack_is_refused_with_what_is_wrong(tmp_path, old, new,
                                                                         problem):
    assert old in PACK
    path = tmp_path / "broken.toml"
    path.write_text(PACK.replace(old, new, 1))
    with pytest.raises(ScenarioFileError, match=problem) as error:
        load_pack(path)
    assert str(path) in str(error.value)


def test_a_file_without_scenarios_is_refused(tmp_path):
    path = tmp_path / "empty.toml"
    path.write_text('[pack]\ntitle = "Nothing"\n')
    with pytest.raises(ScenarioFileError, match="at least one"):
        load_pack(path)


def test_the_packs_that_come_with_soccar_gym_load():
    names = [path.stem for path in sorted(BUILT_IN_FOLDER.glob("*.toml"))]
    assert {"basics", "free-play"} <= set(names)
    for name in names:
        pack, _ = find(name)
        assert pack.title and pack.description and pack.scenarios
        for scenario in pack.scenarios:
            assert scenario.title and scenario.instructions, scenario.name
            assert len(scenario.instructions) <= 60, scenario.name
            assert scenario.team_size == 1, scenario.name
            # What can be passed is shown how.
            assert (scenario.demo is not None) == (scenario.time_limit is not None)
