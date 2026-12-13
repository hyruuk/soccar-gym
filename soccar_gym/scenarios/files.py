"""Packs of scenarios, as files: one TOML file is one pack, an ordered list of scenarios.

.. code-block:: toml

    [pack]
    title = "Basics"
    description = "The first things to learn."
    author = "soccar-gym"          # these three are optional: who made it, what it trains
    tags = ["Shots"]               # (a collection's packs are picked by tag), and where it
    source = ""                    # comes from

    [[scenario]]
    name = "open-goal"
    title = "Open goal"
    instructions = "Drive the ball into the goal."
    explanation = "A lesson's words, before the attempt starts. {boost} is your boost button."
    passes = ["goal"]              # marks; see soccar_gym.scenarios.model
    fails = []
    time_limit = 8                 # seconds; false for none
    after_time = "fail"            # or "until_ball_lands"
    boost = 100                    # what each car starts with
    unlimited_boost = true
    pads = false
    ball_cam = true                # false: the camera starts on car cam
    demo = { driver = "pilot", aim = "shot" }   # who shows how: soccar_gym.scenarios.demos

    [scenario.ball]                # left out: at rest on the centre spot; ball = false: none
    position = [0, 4000, 93.15]
    velocity = [0, 0, 0]

    [scenario.cars.blue1]          # the player's car; other cars by their names
    position = [0, 2500, 17]
    yaw = 90                       # degrees, like pitch and roll; 90 faces orange's goal
    speed = 500                    # along its nose; or velocity = [x, y, z]

    [[scenario.gates]]
    position = [0, 3000, 300]
    radius = 250
    normal = [0, 1, 0]

Lengths are in uu, speeds in uu/s, angular velocities in rad/s, and angles in degrees. A pack is
named by its file: ``basics.toml`` is the pack ``basics``, and ``basics/open-goal`` one scenario
of it. The packs that come with soccar-gym are in :data:`BUILT_IN_FOLDER`; a player's own go in
:func:`user_folder`. A folder in the player's folder is a **collection**: many packs kept
together and listed apart (:func:`collections`), as the community's packs are
(:mod:`soccar_gym.scenarios.community`); a pack of a collection is named as any other. A file is
read whole and checked before anything is played from it.
"""

from __future__ import annotations

import hashlib
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ..match import Car, Team
from .demos import make_driver
from .model import BallStart, CarStart, Gate, Scenario

#: The packs that come with soccar-gym.
BUILT_IN_FOLDER = Path(__file__).resolve().parent / "packs"
#: The tutorial: the packs to play first, in their order. The training menu keeps them
#: together, ahead of the others.
TUTORIAL = ("tutorial-controls", "tutorial-rules")
#: The packs that teach, in the order they teach in; any other comes after, by name.
TEACHING_ORDER = (*TUTORIAL, "basics", "mechanics", "aerial-shots")
_PACK_KEYS = {"title", "description", "author", "tags", "source"}
_SCENARIO_KEYS = {"name", "title", "instructions", "explanation", "passes", "fails", "time_limit",
                  "after_time", "boost", "unlimited_boost", "pads", "ball_cam", "demo", "ball",
                  "cars", "gates"}
_BALL_KEYS = {"position", "velocity", "angular_velocity"}
_CAR_KEYS = {"position", "yaw", "pitch", "roll", "speed", "velocity", "angular_velocity",
             "boost", "jumped_ago", "bot"}
_GATE_KEYS = {"position", "radius", "normal", "one_way"}


class ScenarioFileError(ValueError):
    """A pack's file does not make a pack; the message names the file and what is wrong."""


@dataclass(frozen=True)
class Pack:
    """An ordered list of scenarios.

    :ivar name: the pack's name: its file's, without ``.toml``.
    :ivar sha256: the SHA-256 of the file's bytes.
    :ivar path: the file it was read from.
    :ivar author: who made it, or "".
    :ivar tags: what it trains, in its maker's words: a collection's packs are picked by them.
    :ivar source: where it comes from, or "".
    """

    name: str
    title: str
    description: str
    scenarios: tuple[Scenario, ...]
    sha256: str
    path: Path
    author: str = ""
    tags: tuple[str, ...] = ()
    source: str = ""

    def index(self, scenario: int | str) -> int:
        """The place in the pack of ``scenario``, given by its name or by its place.

        :raises ValueError: the pack has no such scenario.
        """
        names = [each.name for each in self.scenarios]
        if isinstance(scenario, str) and scenario in names:
            return names.index(scenario)
        if isinstance(scenario, int) and not isinstance(scenario, bool) \
                and 0 <= scenario < len(names):
            return scenario
        raise ValueError(f"pack {self.name} has no scenario {scenario!r}: {names}, or a place "
                         f"from 0 to {len(names) - 1}")


def user_folder() -> Path:
    """Where this computer keeps a player's own packs: ``scenarios``, beside the settings."""
    from ..settings import settings_path
    return settings_path().parent / "scenarios"


def pack_files() -> dict[str, Path]:
    """Every pack there is, by name: soccar-gym's own, those that teach first and in their
    order (:data:`TEACHING_ORDER`), then the player's, by name (one named as one of
    soccar-gym's is not listed)."""
    def place(path: Path) -> tuple[int, str]:
        taught = TEACHING_ORDER.index(path.stem) if path.stem in TEACHING_ORDER \
            else len(TEACHING_ORDER)
        return taught, path.stem

    files: dict[str, Path] = {}
    for folder in (BUILT_IN_FOLDER, user_folder()):
        if folder.is_dir():
            for path in sorted(folder.glob("*.toml"), key=place):
                files.setdefault(path.stem, path)
    return files


def collections() -> dict[str, dict[str, Path]]:
    """The collections in the player's folder, by name: each one's packs, by name."""
    folder = user_folder()
    found = {}
    if folder.is_dir():
        for collection in sorted(path for path in folder.iterdir() if path.is_dir()):
            files = {path.stem: path for path in sorted(collection.glob("*.toml"))}
            if files:
                found[collection.name] = files
    return found


def find(reference: str) -> tuple[Pack, int | None]:
    """The pack ``reference`` names, and the place of the one scenario it names, if it does.

    :param reference: ``PACK`` or ``PACK/SCENARIO``, where PACK is a pack's name or the path of
        a ``.toml`` file.
    :raises ValueError: no such pack or scenario, or the file does not make a pack.
    """
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"scenario {reference!r}: PACK or PACK/SCENARIO, PACK a pack's name or "
                         f"a .toml file")
    if ".toml" in reference:
        path_text, _, scenario = reference.partition(".toml")
        path, scenario = Path(path_text + ".toml"), scenario.lstrip("/")
        if not path.is_file():
            raise ValueError(f"scenario {reference!r}: no file {path}")
    else:
        name, _, scenario = reference.partition("/")
        files = pack_files()
        kept = collections()
        for collection in kept.values():
            if name in collection:
                files.setdefault(name, collection[name])
        if name not in files:
            raise ValueError(f"scenario {reference!r}: no pack {name!r} among "
                             f"{sorted(pack_files())}"
                             + "".join(f", nor among the {len(packs)} of {collection}"
                                       for collection, packs in kept.items()))
        path = files[name]
    pack = load_pack(path)
    return pack, (pack.index(scenario) if scenario else None)


def load_pack(path: Path) -> Pack:
    """The pack in the file ``path``.

    :raises ScenarioFileError: the file is not TOML, or does not make a pack.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        document = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ScenarioFileError(f"{path}: not a TOML file ({error})") from None
    try:
        _only(document, {"pack", "scenario"}, "the file")
        header = document.get("pack", {})
        _only(_table(header, "[pack]"), _PACK_KEYS, "[pack]")
        entries = document.get("scenario", [])
        if not isinstance(entries, list) or not entries:
            raise ValueError("a pack has at least one [[scenario]]")
        scenarios = []
        for place, entry in enumerate(entries):
            name = entry.get("name", f"number {place + 1}") if isinstance(entry, dict) else place
            try:
                scenarios.append(_scenario(entry, path.parent))
            except ValueError as error:
                message = str(error)
                prefix = "" if message.startswith(f"scenario {name}") else f"scenario {name}: "
                raise ValueError(prefix + message) from None
        names = [scenario.name for scenario in scenarios]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"scenarios {twice} are there twice")
        title, description = header.get("title", path.stem), header.get("description", "")
        author, source, tags = (header.get("author", ""), header.get("source", ""),
                                header.get("tags", []))
        if not all(isinstance(text, str) for text in (title, description, author, source)):
            raise ValueError("[pack]: title, description, author and source are text")
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError("[pack]: tags are a list of texts")
    except ValueError as error:
        raise ScenarioFileError(f"{path}: {error}") from None
    return Pack(path.stem, title, description, tuple(scenarios),
                hashlib.sha256(data).hexdigest(), path, author, tuple(tags), source)


def _table(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} is a table")
    return value


def _only(table: Mapping[str, Any], keys: set[str], what: str) -> None:
    unknown = sorted(set(table) - keys)
    if unknown:
        raise ValueError(f"{what} has no {unknown}: it has {sorted(keys)}")


def _car(name: str) -> Car:
    for team in Team:
        number = name.removeprefix(team.value)
        if number != name and number.isdecimal() and int(number) >= 1:
            return Car(team, int(number))
    raise ValueError(f"cars.{name}: a car's name, such as blue1 or orange2")


def _degrees(table: Mapping[str, Any], key: str, what: str) -> float:
    value = table.get(key, 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what}.{key} {value!r}: degrees")
    return math.radians(value)


def _car_start(table: Any, what: str) -> CarStart:
    _only(_table(table, what), _CAR_KEYS, what)
    if "position" not in table:
        raise ValueError(f"{what} has no position")
    yaw, pitch, roll = (_degrees(table, key, what) for key in ("yaw", "pitch", "roll"))
    if "speed" in table and "velocity" in table:
        raise ValueError(f"{what}: speed along its nose, or velocity, not both")
    velocity = table.get("velocity", (0.0, 0.0, 0.0))
    if "speed" in table:
        speed = table["speed"]
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise ValueError(f"{what}.speed {speed!r}: uu/s")
        velocity = (speed * math.cos(pitch) * math.cos(yaw),
                    speed * math.cos(pitch) * math.sin(yaw), speed * math.sin(pitch))
    return CarStart(table["position"], yaw, pitch, roll, velocity,
                    table.get("angular_velocity", (0.0, 0.0, 0.0)), table.get("boost"),
                    table.get("jumped_ago"), table.get("bot"))


def _stays_inside(named: str) -> bool:
    """Whether ``named`` is a path that stays in the folder it is taken from, on any system:
    no root, no drive, no step up, whichever way its slashes lean."""
    windows, posix = PureWindowsPath(named), PurePosixPath(named.replace("\\", "/"))
    return bool(named) and not (windows.drive or windows.root or posix.is_absolute()
                                or ".." in windows.parts or ".." in posix.parts)


def _scenario(entry: Any, folder: Path) -> Scenario:
    _only(_table(entry, "a [[scenario]]"), _SCENARIO_KEYS, "a scenario")
    if "name" not in entry:
        raise ValueError("it has no name")
    values: dict[str, Any] = {key: entry[key] for key in (
        "name", "title", "instructions", "explanation", "passes", "fails", "after_time", "boost",
        "unlimited_boost", "pads", "ball_cam", "demo") if key in entry}
    if "demo" in entry:
        demo = dict(_table(entry["demo"], "demo"))
        if "file" in demo:
            # A recording's file is named from the pack's folder, and is in it.
            named = demo["file"]
            if not isinstance(named, str) or not _stays_inside(named):
                raise ValueError("demo: file: a file's path from the pack's folder, in it")
            demo["file"] = str(folder / named)
        make_driver(demo)                               # Refuses a driver there is not.
        values["demo"] = demo
    if "time_limit" in entry:
        if entry["time_limit"] is True:
            raise ValueError("time_limit: seconds, or false for none")
        values["time_limit"] = None if entry["time_limit"] is False else entry["time_limit"]
    ball = entry.get("ball", {})
    if ball is False:
        values["ball"] = None
    else:
        _only(_table(ball, "ball"), _BALL_KEYS, "ball")
        values["ball"] = BallStart(**ball)
    cars = _table(entry.get("cars", {}), "cars")
    values["cars"] = {_car(name): _car_start(table, f"cars.{name}")
                      for name, table in cars.items()}
    gates = entry.get("gates", [])
    if not isinstance(gates, list):
        raise ValueError("gates are [[scenario.gates]] tables")
    for gate in gates:
        _only(_table(gate, "a gate"), _GATE_KEYS, "a gate")
        if "position" not in gate:
            raise ValueError("a gate has no position")
    values["gates"] = tuple(Gate(**gate) for gate in gates)
    return Scenario(**values)
