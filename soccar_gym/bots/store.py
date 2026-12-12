"""The community's bots on this computer: RLBot's official pack, fetched and listed.

RLBot publishes a pack of the community's bots, every one prebuilt, as one archive a platform
(https://github.com/RLBot/botpack). A bot is a folder with a ``bot.toml`` that names it and
says how its program is started. The pack's C++ bots load PyTorch's libraries, which are not
in it: RLBot installs them from an archive of their own, into the pack's folder.
``botpack.toml``, next to this module, pins the release that soccar-gym fetches: its tag, and
each platform's archives, the pack's and the libraries', by size and SHA-256.

:func:`fetch` downloads the pinned archives, or takes them from files, checks them against
the pins and unpacks them into one folder of the store, this computer's folder for bots.
Nothing in them is moved or renamed: the bots find the libraries from where they are, as
under RLBot. :func:`packed_bots` reads the ``bot.toml`` files of a fetched pack, as RLBot's
server reads them (its ``ConfigParser``).

The pack is other people's programs. Fetching and listing it runs none of them.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import platform as platform_module
import shutil
import sys
import tarfile
import tomllib
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .rlbot_launch import HostedBot, with_arguments

#: The environment variable that names the store, in place of the platform's own place.
STORE_VARIABLE = "SOCCAR_GYM_BOTS"
PINNED_RELEASE_FILE = Path(__file__).resolve().parent / "botpack.toml"
#: What a pack's bot is under when no licence file is nearer to it than the pack's own.
PACK_DEFAULT_LICENCE = "pack default"

_LICENCE_FILE_NAMES = ("license", "licence", "copying", "unlicense")
_CHUNK_BYTES = 1 << 20


class StoreError(Exception):
    """The pack cannot be fetched, or it is not there to be read."""


def store_path() -> Path:
    """Where this computer keeps fetched bots: the folder ``SOCCAR_GYM_BOTS`` names, else the
    platform's place for an app's data, in ``soccar-gym/bots``."""
    named = os.environ.get(STORE_VARIABLE)
    if named:
        return Path(named)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "soccar-gym" / "bots"


def platform_name() -> str:
    """This computer's platform, as ``botpack.toml`` names platforms: ``linux-x86_64``."""
    system = {"linux": "linux", "win32": "windows", "darwin": "macos"}.get(sys.platform,
                                                                         sys.platform)
    machine = platform_module.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    return f"{system}-{machine}"


@dataclass(frozen=True)
class PackArchive:
    """One archive of a release of the pack, for one platform.

    :ivar name: what it holds, for a line of progress.
    :ivar url: where it is downloaded from.
    :ivar size: its size (bytes).
    :ivar sha256: its SHA-256, in hexadecimal.
    """

    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class PackRelease:
    """A release of the pack, with what its bots need to run.

    :ivar tag: its tag, such as ``r-60``.
    :ivar archives: by platform name, the archives that make the release there: the pack's,
        then those of what its bots need.
    """

    tag: str
    archives: Mapping[str, tuple[PackArchive, ...]]

    def platform_archives(self, platform: str | None = None) -> tuple[PackArchive, ...]:
        """The archives for ``platform``, this computer's when None.

        :raises StoreError: the pack is not built for it.
        """
        platform = platform or platform_name()
        if platform not in self.archives:
            raise StoreError(f"RLBot's pack is not built for {platform}: it is built for "
                             f"{', '.join(sorted(self.archives))}")
        return self.archives[platform]


def pinned_release() -> PackRelease:
    """The release of the pack that this version of soccar-gym fetches."""
    pins = tomllib.loads(PINNED_RELEASE_FILE.read_text(encoding="utf-8"))
    return PackRelease(pins["tag"], {
        platform: tuple(PackArchive(archive["name"], archive["url"], archive["size"],
                                    archive["sha256"]) for archive in archives)
        for platform, archives in pins["archives"].items()})


def pack_path(store: Path, release: PackRelease) -> Path:
    """Where ``store`` keeps ``release``, once fetched."""
    return store / "botpack" / release.tag


def fetch(store: Path, release: PackRelease, archive_files: Sequence[Path] = (),
          platform: str | None = None, report: Callable[[str], None] = print) -> Path:
    """Put ``release`` in ``store``, unless it is there already, and return its folder.

    Each of the platform's archives is read from the one of ``archive_files`` that has its
    size and SHA-256, or downloaded, and must then have them too. They are unpacked into one
    folder, beside the folder it then becomes, so a release that is there is whole. Whatever
    fails, nothing is left of the attempt; what a killed attempt leaves, the next one clears.

    :param archive_files: copies of the platform's archives, to use in place of downloads.
    :param platform: the platform to fetch for; this computer's when None.
    :param report: called with each line of progress.
    :raises StoreError: the pack is not built for the platform; a file is none of the
        release's archives; an archive cannot be had, is not the pinned one, or has a member
        that would land outside the release's folder.
    """
    archives = release.platform_archives(platform)
    pack = pack_path(store, release)
    if pack.is_dir():
        report(f"RLBot's pack {release.tag} is already in {pack}")
        return pack
    if not hasattr(tarfile, "data_filter"):
        raise StoreError("this Python does not check where an archive's files land: fetching "
                         "needs Python 3.11.4 or later")
    given = {}
    for archive_file in archive_files:
        report(f"checking {archive_file}")
        measured = _measured(archive_file)
        archive = next((archive for archive in archives
                        if (archive.size, archive.sha256.lower()) == measured), None)
        if archive is None:
            raise StoreError(
                f"{archive_file} is none of the pinned archives of {release.tag}: it has "
                f"{measured[0]} bytes and the SHA-256 {measured[1]}, and they have "
                + "; ".join(f"{archive.size} bytes and {archive.sha256} ({archive.name})"
                            for archive in archives))
        given[archive] = archive_file
    pack.parent.mkdir(parents=True, exist_ok=True)
    unpacking = pack.parent / f"{release.tag}.unpacking"
    download = pack.parent / f"{release.tag}.download"
    shutil.rmtree(unpacking, ignore_errors=True)       # What a fetch that was killed left.
    try:
        unpacking.mkdir()
        for archive in archives:
            archive_file = given.get(archive)
            if archive_file is None:
                archive_file = download
                _download(archive, download, report)
            report(f"unpacking {archive.name} in {pack}")
            try:
                with tarfile.open(archive_file) as tar:
                    # The filter refuses a member that would land outside the folder, by its
                    # path or through a link, and one that is a device.
                    tar.extractall(unpacking, filter="data")
            except (tarfile.TarError, OSError, EOFError) as error:
                raise StoreError(f"the archive of {archive.name} cannot be unpacked: "
                                 f"{error}") from error
            download.unlink(missing_ok=True)
        unpacking.rename(pack)
    finally:
        download.unlink(missing_ok=True)
        shutil.rmtree(unpacking, ignore_errors=True)
    return pack


def _download(archive: PackArchive, target: Path, report: Callable[[str], None]) -> None:
    report(f"downloading {archive.name}, {archive.size / 1e6:,.0f} MB, from {archive.url}")
    digest = hashlib.sha256()
    size = reported = 0
    try:
        with urllib.request.urlopen(archive.url, timeout=60) as response, \
                open(target, "wb") as file:
            while chunk := response.read(_CHUNK_BYTES):
                file.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                if size - reported >= archive.size / 10:
                    report(f"  {size / 1e6:,.0f} MB")
                    reported = size
    except (OSError, http.client.HTTPException) as error:
        raise StoreError(f"{archive.url} cannot be downloaded: {error}") from error
    if (size, digest.hexdigest()) != (archive.size, archive.sha256.lower()):
        raise StoreError(f"{archive.url} is not the pinned archive of {archive.name}: it has "
                         f"{size} bytes and the SHA-256 {digest.hexdigest()}, where "
                         f"{archive.size} bytes and {archive.sha256} are pinned")


def _measured(file_path: Path) -> tuple[int, str]:
    """A file's size (bytes) and its SHA-256."""
    digest = hashlib.sha256()
    size = 0
    try:
        with open(file_path, "rb") as file:
            while chunk := file.read(_CHUNK_BYTES):
                digest.update(chunk)
                size += len(chunk)
    except OSError as error:
        raise StoreError(f"{file_path} cannot be read: {error}") from error
    return size, digest.hexdigest()


@dataclass(frozen=True)
class PackedBot:
    """A bot of the pack, as its ``bot.toml`` describes it.

    :ivar agent_id: what its program announces itself by to RLBot's server.
    :ivar name: its name.
    :ivar hivemind: whether one program drives every car it has on a team.
    :ivar root_dir: the folder its program runs in.
    :ivar run_command: the command that starts its program on the platform asked for, or None
        when it has none for that platform.
    :ivar environment: the environment variables its ``bot.toml`` gives its program on that
        platform, each value as it is written.
    :ivar licence: its licence file, the nearest one in its folder or above it in the pack, as
        a path from the pack's folder; ``"pack default"`` when that is the pack's own, or none.
    :ivar config: its ``bot.toml``.
    """

    agent_id: str
    name: str
    hivemind: bool
    root_dir: Path
    run_command: str | None
    environment: Mapping[str, str]
    licence: str
    config: Path


def packed_bots(pack: Path, platform: str | None = None) -> list[PackedBot]:
    """The bots of the pack in the folder ``pack``, by agent id, then by name.

    A bot is a file named ``bot.toml``, or ``<something>.bot.toml``, whose ``settings`` give an
    agent id. Its run command is the platform's: ``run_command_linux`` on Linux and
    ``run_command`` on Windows. Its environment is the strings of its ``environment`` table,
    then those of that table's own table for the platform, ``linux`` or ``windows``. RLBot
    fills ``$NAME`` in the latter's values from its own environment; here a value stays as
    written, since a bot's program is not given this process's environment.

    :param platform: the platform whose run commands to give; this computer's when None.
    :raises StoreError: ``pack`` is not a folder.
    """
    if not pack.is_dir():
        raise StoreError(f"{pack} is not there: soccar-bots fetch puts RLBot's pack in it")
    bots = []
    for folder, _, names in os.walk(pack):
        for name in names:
            if name == "bot.toml" or name.endswith(".bot.toml"):
                try:
                    bots.append(read_bot(Path(folder) / name, pack, platform))
                except StoreError:
                    pass                                # Not a bot's file.
    return sorted(bots, key=lambda bot: (bot.agent_id.lower(), bot.name.lower(), bot.config))


def read_bot(config: Path, pack: Path | None = None, platform: str | None = None) -> PackedBot:
    """The bot that the ``bot.toml`` file ``config`` describes.

    :param pack: the folder of the pack it is in; its own folder when None, for a bot that is
        in no pack. The bot's licence file is looked for up to there.
    :param platform: the platform whose run command to give; this computer's when None.
    :raises StoreError: the file cannot be read, or gives no agent id.
    """
    system = (platform or platform_name()).split("-")[0]
    command_key = {"linux": "run_command_linux", "windows": "run_command"}.get(system)
    try:
        settings = tomllib.loads(config.read_text(encoding="utf-8")).get("settings")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise StoreError(f"{config} cannot be read as a bot.toml: {error}") from error
    if not isinstance(settings, dict) or not settings.get("agent_id"):
        raise StoreError(f"{config} is not a bot's: its settings give no agent_id")
    return PackedBot(
        str(settings["agent_id"]), str(settings.get("name", "")),
        bool(settings.get("hivemind", False)),
        config.parent / str(settings.get("root_dir", "")),
        str(settings.get(command_key) or "") or None,
        _environment(settings.get("environment"), system),
        _licence(config.parent, config.parent.parent if pack is None else pack), config)


def file_digests(folder: Path) -> dict[str, str]:
    """The SHA-256 of each file in ``folder`` and below, by its path from ``folder``."""
    digests = {}
    for parent, _, names in os.walk(folder):
        for name in names:
            path = Path(parent) / name
            with open(path, "rb") as file:
                digests[path.relative_to(folder).as_posix()] = hashlib.file_digest(
                    file, "sha256").hexdigest()
    return digests


def folder_digest(folder: Path) -> str:
    """One SHA-256 for ``folder``: of its files' paths and digests, in the paths' order."""
    digest = hashlib.sha256()
    for path, file_digest in sorted(file_digests(folder).items()):
        digest.update(f"{path}\0{file_digest}\n".encode())
    return digest.hexdigest()


def _environment(table: object, system: str) -> dict[str, str]:
    if not isinstance(table, dict):
        return {}
    environment = {name: value for name, value in table.items() if isinstance(value, str)}
    platform_table = table.get(system)
    if isinstance(platform_table, dict):
        environment.update({name: value for name, value in platform_table.items()
                            if isinstance(value, str)})
    return environment


#: Kilobyte, the pack's bot whose strength is set when it is started.
KILOBYTE = "SubparNova/KilobyteReduced"
#: Kilobyte's weakest and strongest skill. Each skill up to 21 is a rank of the game, Bronze I
#: to Grand Champion III, and 22 is the bot at full strength.
KILOBYTE_SKILLS = (1, 22)
_KILOBYTE_RANKS = ("Bronze", "Silver", "Gold", "Platinum", "Diamond", "Champ", "Grand Champion")


def kilobyte_launch(skill: int) -> tuple[tuple[str, ...], str]:
    """How Kilobyte is started at ``skill``: its arguments, and its car's name.

    Started without ``--no-ui`` it opens a window from which its skill can be changed during
    a match. It reads a skill from its car's name too, so the name says the same.

    :raises StoreError: ``skill`` is not one of :data:`KILOBYTE_SKILLS`.
    """
    lowest, highest = KILOBYTE_SKILLS
    if not lowest <= skill <= highest:
        raise StoreError(f"Kilobyte's skill is {lowest} to {highest}, not {skill}")
    name = "Kilobyte"
    if skill < highest:
        rank, division = divmod(skill - 1, 3)
        name = f"Kilobyte[{_KILOBYTE_RANKS[rank]} {'I' * (division + 1)}]"
    return ("--skill", str(skill), "--no-ui"), name


def kilobyte_weights_path(store: Path) -> Path:
    """Where ``store`` keeps the weights of Kilobyte fetched on their own, for the Kilobyte
    that runs inside the match (:mod:`soccar_gym.bots.policies.kilobyte`)."""
    from .policies.kilobyte import SOURCE_COMMIT
    return store / "kilobyte" / SOURCE_COMMIT[:7]


def find_kilobyte_weights(store: Path) -> Path | None:
    """The folder that holds Kilobyte's two weight files on this computer: the one they were
    fetched into, else that of RLBot's fetched pack, which has them beside Kilobyte's
    program. None when this computer has neither."""
    from .policies.kilobyte import WEIGHT_FILES, weights_digest
    folders = [kilobyte_weights_path(store)]
    pack = pack_path(store, pinned_release())
    if pack.is_dir():
        first = next(iter(WEIGHT_FILES))
        folders += sorted(path.parent for path in pack.glob(f"*/**/{first}"))
    for folder in folders:
        # The pack's Megabyte has files of the same names: only the pinned ones count.
        if all((folder / name).is_file() for name in WEIGHT_FILES):
            try:
                weights_digest(folder)
            except ValueError:
                continue
            return folder
    return None


def fetch_kilobyte(store: Path, files: Sequence[Path] = (),
                   report: Callable[[str], None] = print) -> Path:
    """Put Kilobyte's two weight files, 17 MB, in ``store``: downloaded from its source at
    the commit this package pins, or taken from ``files``, and checked against the pinned
    sizes and SHA-256.

    :param files: copies of the weight files, to use in place of downloading them.
    :raises StoreError: a file cannot be downloaded, or is not the pinned one.
    :returns: the folder that holds them.
    """
    from .policies.kilobyte import SOURCE, SOURCE_COMMIT, WEIGHT_FILES
    folder = kilobyte_weights_path(store)
    given = {_measured(Path(file)): Path(file) for file in files}
    pinned = {(size, sha256) for _, size, sha256 in WEIGHT_FILES.values()}
    strangers = [str(file) for measure, file in given.items() if measure not in pinned]
    if strangers:
        raise StoreError(f"{', '.join(strangers)}: not one of Kilobyte's weight files at "
                         f"{SOURCE_COMMIT[:7]}, {', '.join(WEIGHT_FILES)}")
    folder.mkdir(parents=True, exist_ok=True)
    raw = SOURCE.replace("https://github.com/", "https://raw.githubusercontent.com/")
    for name, (path, size, sha256) in WEIGHT_FILES.items():
        target = folder / name
        if target.is_file() and _measured(target) == (size, sha256):
            report(f"{name} is there already")
            continue
        partial = folder / (name + ".download")
        if (size, sha256) in given:
            report(f"copying {name} from {given[size, sha256]}")
            shutil.copyfile(given[size, sha256], partial)
        else:
            _download(PackArchive(f"Kilobyte's {name}", f"{raw}/{SOURCE_COMMIT}/{path}", size,
                                  sha256), partial, report)
        os.replace(partial, target)
    return folder


def hosted(bot: PackedBot, arguments: Sequence[str] = (), name: str | None = None) -> HostedBot:
    """``bot``'s program on this computer, as a host starts it.

    The pack's C++ bots load PyTorch's libraries. As RLBot does, the folder they are fetched
    in, ``torch-archive/torch/lib`` in one of the five folders above the bot's ``bot.toml``,
    is added to where the system looks for libraries, unless the bot's own environment says
    where that is.

    :param arguments: what its run command is given after what the ``bot.toml`` gives it.
    :param name: its car's name; the ``bot.toml``'s when None.
    :raises StoreError: the bot has no run command for this platform.
    """
    if bot.run_command is None:
        raise StoreError(f"{bot.agent_id} has no run command for this platform: its bot.toml "
                         f"is {bot.config}")
    environment = dict(bot.environment)
    variable = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    libraries = next((folder / "torch-archive" / "torch" / "lib"
                      for folder in list(bot.config.parents)[:5]
                      if (folder / "torch-archive" / "torch" / "lib").is_dir()), None)
    if libraries is not None and variable not in environment:
        ahead = [os.environ["PATH"]] if os.name == "nt" and "PATH" in os.environ else []
        environment[variable] = os.pathsep.join([*ahead, str(libraries)])
    return HostedBot(bot.agent_id, name or bot.name, bot.hivemind, str(bot.root_dir),
                     with_arguments(bot.run_command, arguments), environment)


def _licence(folder: Path, pack: Path) -> str:
    while folder != pack and pack in folder.parents:
        files = sorted(entry for entry in folder.iterdir()
                       if entry.is_file() and entry.name.lower().startswith(_LICENCE_FILE_NAMES))
        if files:
            return files[0].relative_to(pack).as_posix()
        folder = folder.parent
    return PACK_DEFAULT_LICENCE
