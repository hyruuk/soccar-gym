"""The community's training packs, fetched and converted into packs of scenarios.

Rocket League's players publish training packs: lists of shots, each a ball's start and launch,
a car's start and a time limit. rlgym-tools (https://github.com/RLGym/rlgym-tools, Apache-2.0)
carries 297 of them, decoded, in one data file. :func:`fetch` downloads the pinned release
that holds it (:data:`RLGYM_TOOLS`), checks it against its SHA-256, and writes each pack as a
TOML pack into a collection of the player's folder (:data:`COLLECTION`,
:func:`~soccar_gym.scenarios.files.collections`). Nothing of it comes with soccar-gym: the
packs are their authors', and each converted file names its pack's author, title and code.

What a shot becomes:

- a striker pack's: passed on a goal; at 0:00 play goes on until the ball touches the floor, as
  in the game (``after_time = "until_ball_lands"``);
- a goalie pack's: passed on a ``save``, or when the time runs out; failed on a goal conceded;
- the ball starts where and as fast as the pack says (one set at rest in the air drops, as in
  the game); the car starts at rest on its wheels where the pack puts it, with unlimited boost.

These packs are not curated. Nothing checks that a shot can be scored, and a shot made for
another map may start somewhere odd; a shot whose ball or car starts outside this arena is left
out, and the report says so (:class:`Report`).

No pack comes with an example of a shot being scored. :func:`add_examples` looks for one on
this computer: it plays each shot with the drivers soccar-gym has (the pilot of its own packs'
examples, then Beast, its stronger bot), and the first that passes becomes the shot's ``demo``,
which "Show example" plays. A shot neither passes is left without one, and so is a goalie's
shot that neither saves: one that passes because the time ran out shows nothing. It is done here and not
ahead of time because a driver's arithmetic differs in its last bits from one CPU to the next,
and with it the attempt: an example is one where it was found.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import tarfile
import os
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..arena_geometry import SoccarArenaDimensions
from .files import ScenarioFileError, load_pack, user_folder
from .model import BALL_REST_Z, CAR_REST_Z

#: The collection the converted packs go in: a folder of the player's folder of packs.
COLLECTION = "community-packs"
#: The first line of every file written here: what :func:`remove` goes by.
MARKER = "# Converted by soccar-gym from a Rocket League training pack: see README.txt."
_BALL_RADIUS = 91.25
#: A car that starts lower than this starts on its wheels: the packs give a marker's height.
_GROUNDED_BELOW = 40.0
_KINDS = {"Striker": "Striker", "Goalie": "Goalie"}
_MAX_ARCHIVE_BYTES, _MAX_DATA_BYTES = 64 * 2 ** 20, 256 * 2 ** 20
_MAX_PACKS, _MAX_SHOTS = 5000, 100


class CommunityPacksError(Exception):
    """The packs could not be fetched or read; the message says why."""


@dataclass(frozen=True)
class Source:
    """A published file that holds decoded training packs.

    :ivar url, sha256: where the archive is, and the SHA-256 it must have.
    :ivar member: the data file's name in the archive: gzipped lines of JSON, one pack each.
    """

    name: str
    version: str
    url: str
    sha256: str
    member: str


#: rlgym-tools' source release on PyPI, which holds its data file of 297 packs.
RLGYM_TOOLS = Source(
    "rlgym-tools", "2.6.5",
    "https://files.pythonhosted.org/packages/06/aa/"
    "1330f59c3231a6142a99967715b8e89fc100877ac5f67b0048b635677451/rlgym_tools-2.6.5.tar.gz",
    "e402f05e2c2329d1938f5cd87377f7f3cad82e7c12cdb69dec0619d966b2790d",
    "rlgym_tools-2.6.5/rlgym_tools/rocket_league/state_mutators/training_pack_states.jsonl.gz")


@dataclass
class Report:
    """What a fetch came to.

    :ivar folder: where the packs were written.
    :ivar packs, shots: how many were written.
    :ivar left_out: why shots were left out, and how many for each reason.
    :ivar packs_left_out: the packs of which nothing was written, each with why.
    """

    folder: Path
    packs: int = 0
    shots: int = 0
    left_out: Counter = field(default_factory=Counter)
    packs_left_out: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = [f"{self.packs} packs, {self.shots} shots, written to {self.folder}"]
        lines += [f"  left out, {count} shot{'s' if count != 1 else ''}: {reason}"
                  for reason, count in self.left_out.most_common()]
        lines += [f"  left out, a pack: {pack}" for pack in self.packs_left_out]
        return lines


@dataclass
class Examples:
    """What a search for examples came to.

    :ivar shots: the shots that had none.
    :ivar found: how many of them got one, by the driver that passes them.
    """

    shots: int = 0
    found: Counter = field(default_factory=Counter)

    def lines(self) -> list[str]:
        found = sum(self.found.values())
        return [f"{found} of {self.shots} shots have an example now"
                + "".join(f", {count} by {driver}" for driver, count in self.found.items()),
                f"{self.shots - found} have none: neither driver passes them"]


def collection_folder() -> Path:
    """Where this computer keeps the converted packs."""
    return user_folder() / COLLECTION


def fetch(source: Source = RLGYM_TOOLS, archive: Path | None = None,
          folder: Path | None = None) -> Report:
    """Download ``source``'s archive, or read it from ``archive``, and write its packs,
    converted, into ``folder`` in place of what an earlier fetch wrote there.

    :param archive: the archive as a file on this computer, or the data file itself; None
        downloads it. A downloaded archive must have the pinned SHA-256; a file given is read
        as it is.
    :param folder: where the packs go; None for :func:`collection_folder`.
    :raises CommunityPacksError: no download, another file than the pinned one, or a file that
        does not hold packs.
    """
    if archive is None:
        data = _download(source)
    else:
        try:
            data = Path(archive).read_bytes()
        except OSError as error:
            raise CommunityPacksError(f"{archive}: {error}") from None
    return install(read_packs(data, source.member), source,
                   collection_folder() if folder is None else Path(folder))


def remove(folder: Path | None = None) -> int:
    """Delete the packs a fetch wrote into ``folder``, and the folder if nothing else is in it;
    how many packs went. Files that were not written here are left alone."""
    folder = collection_folder() if folder is None else Path(folder)
    removed = 0
    if not folder.is_dir():
        return 0
    for path in sorted(folder.glob("*.toml")):
        if _is_converted(path):
            path.unlink()
            removed += 1
    readme = folder / "README.txt"
    if readme.is_file() and readme.read_text(encoding="utf-8", errors="replace") \
            .startswith(_README_FIRST_LINE):
        readme.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()
    return removed


def add_examples(folder: Path | None = None, processes: int | None = None,
                 report: Callable[[str], None] = lambda line: None) -> Examples:
    """Look for an example of each shot of the packs a fetch wrote into ``folder``, and write
    the ones found into the packs' files as the shots' ``demo``. A shot that has one keeps it.

    :param processes: how many processes play the shots; None for one a processor, 1 for
        this one alone.
    :param report: told how far the search is, a line at a time.
    """
    folder = collection_folder() if folder is None else Path(folder)
    files = [path for path in sorted(folder.glob("*.toml")) if _is_converted(path)]
    processes = (os.cpu_count() or 1) if processes is None else processes
    examples = Examples()
    if processes <= 1:
        found = map(_examples_of, map(str, files))
        pool = None
    else:
        pool = ProcessPoolExecutor(processes)
        found = pool.map(_examples_of, map(str, files))
    try:
        for done, (path, (shots, demos)) in enumerate(zip(files, found, strict=True), start=1):
            examples.shots += shots
            if demos:
                _write_demos(path, demos)
                examples.found.update(demo["driver"] for demo in demos.values())
            if done % 20 == 0 or done == len(files):
                report(f"{done} of {len(files)} packs: {sum(examples.found.values())} of "
                       f"{examples.shots} shots have an example")
    finally:
        if pool is not None:
            pool.shutdown()
    return examples


def _candidates(kind: str) -> list[dict[str, Any]]:
    """The examples to try for a shot of a ``kind`` of pack, the cheapest first."""
    return [{"driver": "pilot", "aim": "shot" if kind == "Striker" else "block"},
            {"driver": "beast"}]


def _examples_of(path_text: str) -> tuple[int, dict[str, dict[str, Any]]]:
    """How many shots of the pack in the file have no example, and the example found for each
    of those that one was found for. Runs in a process of its own."""
    import dataclasses

    from ..simulation import load_homemade_arena
    from .demos import Demonstration
    load_homemade_arena()
    pack = load_pack(Path(path_text))
    kind = "Goalie" if "Goalie" in pack.tags else "Striker"
    without = [scenario for scenario in pack.scenarios if scenario.demo is None]
    demos = {}
    for scenario in without:
        for demo in _candidates(kind):
            tried = Demonstration(dataclasses.replace(scenario, demo=demo))
            try:
                status = tried.play()
                # Passed by what the driver did: a goalie's shot that only ran out of time
                # passes with nothing done, and shows nothing.
                passed = status.outcome == "passed" and status.reason != "time"
            except Exception:       # noqa: BLE001
                # A driver that fails on a shot is no example of it: Beast, which is not
                # soccar-gym's code, divides by zero when the ball is right over a car.
                passed = False
            finally:
                tried.simulation.close()
            if passed:
                demos[scenario.name] = demo
                break
    return len(without), demos


def _write_demos(path: Path, demos: Mapping[str, Mapping[str, Any]]) -> None:
    """Write each scenario's ``demo`` into the pack's file, under the scenario's name. The
    file stays as it was if it would no longer make a pack."""
    before = path.read_text(encoding="utf-8")
    lines = []
    for line in before.splitlines():
        lines.append(line)
        name = re.fullmatch(r'name = "([a-z0-9-]+)"', line)
        if name and name[1] in demos:
            values = ", ".join(f"{key} = {_quoted(value) if isinstance(value, str) else value}"
                               for key, value in demos[name[1]].items())
            lines.append(f"demo = {{ {values} }}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    try:
        load_pack(path)
    except ScenarioFileError:
        path.write_text(before, encoding="utf-8", newline="\n")
        raise


def _is_converted(path: Path) -> bool:
    with open(path, encoding="utf-8", errors="replace") as file:
        return file.readline().rstrip("\n") == MARKER


def _download(source: Source) -> bytes:
    request = urllib.request.Request(source.url, headers={"User-Agent": "soccar-gym"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(_MAX_ARCHIVE_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise CommunityPacksError(
            f"{source.url} could not be downloaded ({error}); download it another way and "
            f"give the file with --from") from None
    measured = hashlib.sha256(data).hexdigest()
    if len(data) > _MAX_ARCHIVE_BYTES or measured != source.sha256:
        raise CommunityPacksError(
            f"{source.url} is not the file that was pinned: its SHA-256 is {measured}, not "
            f"{source.sha256}. Nothing was written.")
    return data


def read_packs(data: bytes, member: str) -> list[Mapping[str, Any]]:
    """The packs in ``data``: an archive that holds the data file as ``member``, or the data
    file itself. Only that one file is read, in memory; nothing is unpacked.

    :raises CommunityPacksError: ``data`` is neither, or its lines are not packs.
    """
    packed = data
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            entry = next((entry for entry in archive if entry.name == member and entry.isfile()),
                         None)
            if entry is None:
                raise CommunityPacksError(f"the archive has no {member}")
            if entry.size > _MAX_ARCHIVE_BYTES:
                raise CommunityPacksError(f"{member} is too large to be the packs' file")
            packed = archive.extractfile(entry).read()
    except tarfile.TarError:
        pass        # Not an archive: the data file itself, perhaps.
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as file:
            text = file.read(_MAX_DATA_BYTES + 1)
        if len(text) > _MAX_DATA_BYTES:
            raise CommunityPacksError("the packs' file is too large")
        packs = [json.loads(line) for line in text.decode("utf-8").splitlines() if line.strip()]
    except (OSError, EOFError, UnicodeDecodeError, ValueError) as error:
        raise CommunityPacksError(f"the file does not hold packs: {error}") from None
    if not packs or len(packs) > _MAX_PACKS or not all(isinstance(pack, dict) for pack in packs):
        raise CommunityPacksError("the file does not hold packs: lines of JSON, a pack each")
    return packs


def install(packs: Iterable[Mapping[str, Any]], source: Source, folder: Path) -> Report:
    """Write ``packs``, converted, into ``folder``, in place of what was written there before.
    Each file is read back as a pack before it stays."""
    report = Report(folder)
    converted: dict[str, str] = {}
    for pack in packs:
        try:
            title, code, text, shots = convert(pack, source, report.left_out)
        except ValueError as error:
            report.packs_left_out.append(str(error))
            continue
        name = _file_name(title, code, converted)
        converted[name] = text
        report.shots += shots
    remove(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in converted.items():
        path = folder / f"{name}.toml"
        if path.exists():       # A file of the player's own with that name: it stays.
            report.packs_left_out.append(f"{name}: {path} is there, and not from a fetch")
            continue
        path.write_text(text, encoding="utf-8", newline="\n")      # The same bytes everywhere.
        try:
            load_pack(path)
        except ScenarioFileError as error:
            path.unlink()
            report.packs_left_out.append(str(error))
            continue
        report.packs += 1
    (folder / "README.txt").write_text(_readme(source), encoding="utf-8", newline="\n")
    return report


def convert(pack: Mapping[str, Any], source: Source,
            left_out: Counter | None = None) -> tuple[str, str, str, int]:
    """One decoded training pack as a pack file: its title, its code, the file's text, and
    how many shots it has.

    :param left_out: counts, by reason, the shots that are left out.
    :raises ValueError: nothing of the pack can be played; the message names it.
    """
    left_out = Counter() if left_out is None else left_out
    metadata = pack.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    title = _text(metadata.get("title"), 40) or "Untitled"
    code = _text(metadata.get("code"), 24)
    named = f"{title} ({code})" if code else title
    kind = _KINDS.get(metadata.get("type"))
    if kind is None:
        raise ValueError(f"{named}: neither a striker's nor a goalie's pack")
    shots = pack.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError(f"{named}: no shots")
    author = _text(metadata.get("author"), 30)
    difficulty = _text(metadata.get("difficulty"), 20)
    given = metadata.get("tags")
    tags = [kind] + [tag for tag in (_text(tag, 24) for tag in
                                     (given if isinstance(given, list) else [])[:8]) if tag]
    description = f"{kind} pack" + (f" by {author}" if author else "") \
        + (f", {difficulty}" if difficulty and difficulty != "Unknown" else "") \
        + (f". Code {code}." if code else ".")
    lines = [MARKER, "", "[pack]", f"title = {_quoted(title)}",
             f"description = {_quoted(description)}", f"author = {_quoted(author)}",
             f"tags = [{', '.join(_quoted(tag) for tag in dict.fromkeys(tags))}]",
             f"source = {_quoted(_source_line(code, source))}"]
    kept = 0
    for number, shot in enumerate(shots[:_MAX_SHOTS], start=1):
        try:
            lines += ["", *_scenario_lines(number, shot, kind)]
            kept += 1
        except ValueError as error:
            left_out[str(error)] += 1
    if not kept:
        raise ValueError(f"{named}: none of its {len(shots)} shots starts in this arena")
    return title, code, "\n".join(lines) + "\n", kept


def _scenario_lines(number: int, shot: Any, kind: str) -> list[str]:
    try:
        ball, car = shot["ball"], shot["car"]
        ball_position, ball_velocity = _vector(ball["position"]), _vector(ball["linear_velocity"])
        car_position, yaw = _vector(car["position"]), float(_vector(car["euler_angles"])[1])
        seconds = float(shot["time_limit"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("values that do not make a shot") from None
    if not (math.isfinite(seconds) and 0.0 < seconds <= 600.0):
        raise ValueError("a time limit that is none")
    if not _inside(ball_position, _BALL_RADIUS):
        raise ValueError("the ball starts outside this arena (a pack made for another map)")
    if not _inside(car_position, 0.0):
        raise ValueError("the car starts outside this arena (a pack made for another map)")
    ball_position = (*ball_position[:2], max(ball_position[2], BALL_REST_Z))
    if not any(ball_velocity) and ball_position[2] > BALL_REST_Z + 2.0:
        # At rest in the air it would hang there until touched; in the game it drops.
        ball_velocity = (0.0, 0.0, -0.01)
    if car_position[2] < _GROUNDED_BELOW:
        car_position = (*car_position[:2], CAR_REST_Z)
    yaw = (math.degrees(yaw) + 180.0) % 360.0 - 180.0
    rule = (['instructions = "Score"', 'passes = ["goal"]', 'fails = ["conceded"]',
             'after_time = "until_ball_lands"'] if kind == "Striker" else
            ['instructions = "Keep the ball out of your goal"', 'passes = ["save"]',
             'fails = ["conceded"]', 'after_time = "pass"'])
    return ["[[scenario]]", f'name = "shot-{number:02d}"', f'title = "Shot {number}"', *rule,
            f"time_limit = {_number(seconds)}", "",
            "[scenario.ball]", f"position = {_numbers(ball_position)}",
            f"velocity = {_numbers(ball_velocity)}", "",
            "[scenario.cars.blue1]", f"position = {_numbers(car_position)}",
            f"yaw = {_number(yaw)}"]


def _inside(position: Sequence[float], margin: float) -> bool:
    """Whether a centre ``margin`` wide at ``position`` is in the arena: between its walls and
    under its ceiling, or in a goal."""
    arena = SoccarArenaDimensions()
    x, y, z = abs(position[0]), abs(position[1]), position[2]
    if not 0.0 <= z <= arena.ceiling_z - margin:
        return False
    if y > arena.back_wall_y - margin:
        return (y <= arena.goal_back_y - margin and x <= arena.goal_half_width - margin
                and z <= arena.goal_height - margin)
    return (x <= arena.side_wall_x - margin
            and x + y <= arena.corner_wall_line - margin * math.sqrt(2.0))


def _vector(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("not three numbers")
    numbers = tuple(float(number) for number in value
                    if isinstance(number, (int, float)) and not isinstance(number, bool))
    if len(numbers) != 3 or not all(math.isfinite(number) for number in numbers):
        raise ValueError("not three numbers")
    return numbers


def _number(value: float) -> str:
    rounded = round(value, 2)
    return str(int(rounded)) if rounded == int(rounded) else repr(rounded)


def _numbers(values: Sequence[float]) -> str:
    return "[" + ", ".join(_number(value) for value in values) + "]"


def _text(value: Any, longest: int) -> str:
    """``value`` as a line of text for a file and a menu: printable, of one line, and short."""
    if not isinstance(value, str):
        return ""
    return "".join(character for character in value if character.isprintable()) \
        .strip()[:longest].strip()


def _quoted(text: str) -> str:
    """``text`` as a TOML string: what JSON writes for printable text is TOML's too."""
    return json.dumps(text, ensure_ascii=False)


def _file_name(title: str, code: str, taken: Mapping[str, Any]) -> str:
    """A name for the pack's file that no other pack has: its title, and enough of its code."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-") or "pack"
    letters = re.sub(r"[^a-z0-9]", "", code.lower())
    for length in (4, 8, len(letters)):
        name = f"{slug}-{letters[:length]}" if letters else slug
        if name not in taken:
            return name
    number = 2
    while f"{name}-{number}" in taken:
        number += 1
    return f"{name}-{number}"


def _source_line(code: str, source: Source) -> str:
    return (f"Rocket League training pack{' ' + code if code else ''}, as decoded in "
            f"{source.name} {source.version}")


_README_FIRST_LINE = "Community training packs, converted by soccar-gym"


def _readme(source: Source) -> str:
    return f"""{_README_FIRST_LINE}
=================================================

The .toml files in this folder that begin with the line

    {MARKER}

were written by `soccar-scenarios fetch` from {source.name} {source.version}
({source.url}),
which holds Rocket League training packs that their authors published in the game. Each file
names its pack's author, title and code. The packs are their authors' work: soccar-gym does not
come with them and grants no rights over them. They are here for your own practice.

They are not curated: nothing checks that a shot can be scored, and shots whose ball or car
would start outside soccar-gym's arena were left out. `soccar-scenarios examples` looks, on
this computer, for an example of each shot being passed, by one of soccar-gym's own drivers.

`soccar-scenarios remove` deletes these files again, and leaves any other file alone.
"""
