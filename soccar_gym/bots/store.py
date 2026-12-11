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
    :ivar licence: its licence file, the nearest one in its folder or above it in the pack, as
        a path from the pack's folder; ``"pack default"`` when that is the pack's own, or none.
    :ivar config: its ``bot.toml``.
    """

    agent_id: str
    name: str
    hivemind: bool
    root_dir: Path
    run_command: str | None
    licence: str
    config: Path


def packed_bots(pack: Path, platform: str | None = None) -> list[PackedBot]:
    """The bots of the pack in the folder ``pack``, by agent id, then by name.

    A bot is a file named ``bot.toml``, or ``<something>.bot.toml``, whose ``settings`` give an
    agent id. Its run command is the platform's: ``run_command_linux`` on Linux and
    ``run_command`` on Windows.

    :param platform: the platform whose run commands to give; this computer's when None.
    :raises StoreError: ``pack`` is not a folder.
    """
    if not pack.is_dir():
        raise StoreError(f"{pack} is not there: soccar-bots fetch puts RLBot's pack in it")
    system = (platform or platform_name()).split("-")[0]
    command_key = {"linux": "run_command_linux", "windows": "run_command"}.get(system)
    bots = []
    for folder, _, names in os.walk(pack):
        for name in names:
            if name != "bot.toml" and not name.endswith(".bot.toml"):
                continue
            config = Path(folder) / name
            try:
                settings = tomllib.loads(config.read_text(encoding="utf-8")).get("settings")
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
                continue
            if not isinstance(settings, dict) or not settings.get("agent_id"):
                continue
            bots.append(PackedBot(
                str(settings["agent_id"]), str(settings.get("name", "")),
                bool(settings.get("hivemind", False)),
                config.parent / str(settings.get("root_dir", "")),
                str(settings.get(command_key) or "") or None,
                _licence(config.parent, pack), config))
    return sorted(bots, key=lambda bot: (bot.agent_id.lower(), bot.name.lower(), bot.config))


def _licence(folder: Path, pack: Path) -> str:
    while folder != pack and pack in folder.parents:
        files = sorted(entry for entry in folder.iterdir()
                       if entry.is_file() and entry.name.lower().startswith(_LICENCE_FILE_NAMES))
        if files:
            return files[0].relative_to(pack).as_posix()
        folder = folder.parent
    return PACK_DEFAULT_LICENCE
