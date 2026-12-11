"""The bot store: RLBot's pack fetched from an archive that is checked, and its bots listed."""

import hashlib
import io
import os
import tarfile

import pytest

from soccar_gym.bots import cli, store
from soccar_gym.bots.rlbot_launch import HostedBot
from soccar_gym.bots.store import (PACK_DEFAULT_LICENCE, PackArchive, PackRelease, StoreError,
                                   fetch, hosted, kilobyte_launch, pack_path, packed_bots,
                                   pinned_release, store_path)

LINUX, WINDOWS = "linux-x86_64", "windows-x86_64"

ALPHA = """
[settings]
name = "Alpha"
agent_id = "ann/alpha"
loadout_file = "loadout.toml"
run_command = "alpha.exe"
run_command_linux = "./alpha --fast"

[details]
developer = "Ann"

[settings.environment]
VARIANT = "standard"
THREADS = 2

[settings.environment.linux]
SAVES = "$HOME/alpha"

[settings.environment.windows]
SAVES = "%APPDATA%/alpha"
"""
HIVE = """
[settings]
name = "Hive"
agent_id = "bo/hive"
root_dir = "bin"
run_command = "hive.exe"
hivemind = true
"""
#: A small pack: two bots, and toml files that are not a bot's.
PACK = {
    "LICENSE": "The pack's licence.",
    "Alpha/bot.toml": ALPHA,
    "Alpha/LICENSE.txt": "Alpha's licence.",
    "Alpha/loadout.toml": "[blue_loadout]\n",
    "Alpha/alpha": "#!/bin/sh\n",
    "Shared/hive/hive.bot.toml": HIVE,
    "Shared/hive/bin/hive.exe": "MZ",
    "Shared/robot.toml": "[settings]\nagent_id = 'not/abot'\n",
    "Broken/bot.toml": "[settings\n",
    "Nameless/bot.toml": "[settings]\nname = 'No agent id'\n",
}


#: What the pack's bots need, in an archive of its own.
LIBRARIES = {"torch-archive/torch/lib/libtorch_cpu.so": "ELF"}


def _archive(folder, files=PACK, members=(), name="botpack_x86_64-linux.tar.xz"):
    """An archive of ``files``, each a name and its text, then of ``members``."""
    path = folder / name
    with tarfile.open(path, "w:xz") as tar:
        for file_name, text in files.items():
            member = tarfile.TarInfo(file_name)
            member.size = len(text.encode())
            member.mode = 0o755 if file_name == "Alpha/alpha" else 0o644
            tar.addfile(member, io.BytesIO(text.encode()))
        for member in members:
            tar.addfile(member, io.BytesIO(b"x" * member.size))
    return path


def _pin(path, **pinned):
    """The archive in the file ``path``, as a release pins it: to be downloaded from there."""
    data = path.read_bytes()
    return PackArchive(**{"name": path.stem, "url": path.as_uri(), "size": len(data),
                          "sha256": hashlib.sha256(data).hexdigest(), **pinned})


def _release(*archives):
    return PackRelease("r-test", {LINUX: tuple(archives)})


def _pack(folder, **arguments):
    """The small pack's archive, and the release that is that archive alone."""
    path = _archive(folder, **arguments)
    return path, _release(_pin(path))


def _left(store_folder):
    """What is in a store, but the folder its packs go in."""
    return sorted(path.relative_to(store_folder).as_posix() for path in store_folder.rglob("*")
                  if path != store_folder / "botpack")


def _quiet(line):
    pass


def test_the_pinned_release_has_an_archive_for_linux_and_one_for_windows():
    release = pinned_release()
    assert set(release.archives) == {LINUX, WINDOWS}
    for archives in release.archives.values():
        pack, libraries = archives
        assert pack.url.startswith(
            f"https://github.com/RLBot/botpack/releases/download/{release.tag}/")
        assert libraries.url.startswith("https://github.com/VirxEC/pytorch-archive/releases/")
        for archive in archives:
            assert archive.name and archive.size > 0
            assert len(archive.sha256) == 64 and int(archive.sha256, 16) > 0
    assert release.platform_archives(WINDOWS) is release.archives[WINDOWS]
    with pytest.raises(StoreError, match="not built for macos-arm64: it is built for linux"):
        release.platform_archives("macos-arm64")


def test_the_store_is_the_folder_the_environment_names_else_the_platforms_own(tmp_path,
                                                                                monkeypatch):
    assert store_path() == tmp_path / "bots"                   # The tests' own, conftest.py.
    monkeypatch.delenv(store.STORE_VARIABLE)
    for name in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "data"))
    assert store_path().parts[-2:] == ("soccar-gym", "bots")
    assert tmp_path in store_path().parents


def test_a_downloaded_pack_is_unpacked_as_it_is_laid_out_and_only_once(tmp_path):
    archive, release = _pack(tmp_path)
    store_folder = tmp_path / "store"
    lines = []
    pack = fetch(store_folder, release, platform=LINUX, report=lines.append)
    assert pack == pack_path(store_folder, release) == store_folder / "botpack" / "r-test"
    assert {path.relative_to(pack).as_posix(): path.read_text()
            for path in pack.rglob("*") if path.is_file()} == PACK
    if os.name != "nt":
        assert os.access(pack / "Alpha" / "alpha", os.X_OK)
        assert not os.access(pack / "Alpha" / "bot.toml", os.X_OK)
    assert [entry.name for entry in pack.parent.iterdir()] == ["r-test"]   # No download left.
    assert lines[0].startswith("downloading botpack_x86_64-linux.tar, 0 MB, from file:")
    assert lines[-1] == f"unpacking botpack_x86_64-linux.tar in {pack}"
    (pack / "Alpha" / "alpha").unlink()
    again = []
    assert fetch(store_folder, release, platform=LINUX, report=again.append) == pack
    assert again == [f"RLBot's pack r-test is already in {pack}"]
    assert not (pack / "Alpha" / "alpha").exists()             # Nothing was fetched again.


def test_what_a_killed_fetch_left_is_cleared_by_the_next(tmp_path):
    archive, release = _pack(tmp_path)
    work = tmp_path / "store" / "botpack"
    (work / "r-test.unpacking" / "Half").mkdir(parents=True)
    (work / "r-test.unpacking" / "Half" / "bot.toml").write_text(ALPHA)
    (work / "r-test.download").write_text("half an archive")
    pack = fetch(tmp_path / "store", release, platform=LINUX, report=_quiet)
    assert [entry.name for entry in work.iterdir()] == ["r-test"]
    assert not (pack / "Half").exists() and (pack / "Alpha" / "bot.toml").exists()


def test_a_release_is_its_archives_unpacked_into_one_folder(tmp_path):
    pack_file = _archive(tmp_path)
    libraries_file = _archive(tmp_path, LIBRARIES, name="libraries.tar.xz")
    release = _release(_pin(pack_file), _pin(libraries_file))
    lines = []
    pack = fetch(tmp_path / "store", release, platform=LINUX, report=lines.append)
    assert {path.relative_to(pack).as_posix(): path.read_text()
            for path in pack.rglob("*") if path.is_file()} == {**PACK, **LIBRARIES}
    assert [line.split(",")[0] for line in lines if line.startswith("downloading")] == [
        "downloading botpack_x86_64-linux.tar", "downloading libraries.tar"]
    assert [entry.name for entry in pack.parent.iterdir()] == ["r-test"]


def test_an_archive_is_taken_from_a_copy_of_it_which_is_kept_and_the_others_downloaded(
        tmp_path):
    pack_file = _archive(tmp_path)
    libraries_file = _archive(tmp_path, LIBRARIES, name="libraries.tar.xz")
    never = "https://example.invalid/never-asked.tar.xz"
    release = _release(_pin(pack_file, url=never), _pin(libraries_file, url=never))
    pack = fetch(tmp_path / "store", release, [libraries_file, pack_file], LINUX, _quiet)
    assert (pack / "Shared" / "hive" / "bin" / "hive.exe").read_text() == "MZ"
    assert (pack / "torch-archive" / "torch" / "lib" / "libtorch_cpu.so").read_text() == "ELF"
    assert pack_file.exists() and libraries_file.exists()
    assert [entry.name for entry in pack.parent.iterdir()] == ["r-test"]
    lines = []
    release = _release(_pin(pack_file, url=never), _pin(libraries_file))
    fetch(tmp_path / "other", release, [pack_file], LINUX, lines.append)
    assert [line.split(",")[0] for line in lines if line.startswith("downloading")] == [
        "downloading libraries.tar"]
    with pytest.raises(StoreError, match="not built for windows-x86_64"):
        fetch(tmp_path / "another", release, [pack_file], WINDOWS, _quiet)


def test_a_file_that_is_none_of_the_releases_archives_is_refused(tmp_path):
    pack_file, release = _pack(tmp_path)
    other = _archive(tmp_path, LIBRARIES, name="other.tar.xz")
    with pytest.raises(StoreError, match="other.tar.xz is none of the pinned archives of r-test"):
        fetch(tmp_path / "store", release, [pack_file, other], LINUX, _quiet)
    with pytest.raises(StoreError, match="cannot be read"):
        fetch(tmp_path / "store", release, [tmp_path / "missing"], LINUX, _quiet)
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("pinned", [{"sha256": "0" * 64}, {"size": 3}])
def test_a_download_that_is_not_the_pinned_archive_is_refused_and_nothing_is_left(tmp_path,
                                                                                 pinned):
    pack_file = _archive(tmp_path)
    libraries_file = _archive(tmp_path, LIBRARIES, name="libraries.tar.xz")
    store_folder = tmp_path / "store"
    for release in (_release(_pin(pack_file, **pinned)),
                    _release(_pin(pack_file), _pin(libraries_file, **pinned))):
        with pytest.raises(StoreError, match="is not the pinned archive of"):
            fetch(store_folder, release, platform=LINUX, report=_quiet)
        assert _left(store_folder) == []


def _link(name, target):
    member = tarfile.TarInfo(name)
    member.type, member.linkname = tarfile.SYMTYPE, target
    return member


def _device(name):
    member = tarfile.TarInfo(name)
    member.type = tarfile.CHRTYPE
    return member


def _file(name):
    member = tarfile.TarInfo(name)
    member.size = 4
    return member


@pytest.mark.parametrize("members", [
    [_file("../outside.txt")],
    [_file("Alpha/../../outside.txt")],
    [_link("Alpha/out", "../../.."), _file("Alpha/out/outside.txt")],
    [_link("Alpha/out", "/")],
    [_device("Alpha/device")],
], ids=["above", "above through a folder", "through a link", "an absolute link", "a device"])
def test_an_archive_member_that_would_land_outside_the_pack_is_refused(tmp_path, members):
    (tmp_path / "given").mkdir()
    archive, release = _pack(tmp_path / "given", members=members)
    store_folder = tmp_path / "store"
    for archive_files in ([], [archive]):
        with pytest.raises(StoreError, match="cannot be unpacked"):
            fetch(store_folder, release, archive_files, LINUX, _quiet)
        assert _left(store_folder) == []
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["given", "store"]


def test_what_is_no_archive_or_cannot_be_downloaded_is_refused_and_nothing_is_left(tmp_path):
    text = tmp_path / "botpack_x86_64-linux.tar.xz"
    text.write_text("not an archive")
    store_folder = tmp_path / "store"
    with pytest.raises(StoreError, match="cannot be unpacked"):
        fetch(store_folder, _release(_pin(text)), platform=LINUX, report=_quiet)
    missing = _release(PackArchive("the pack", (tmp_path / "missing").as_uri(), 1, "0" * 64))
    with pytest.raises(StoreError, match="cannot be downloaded"):
        fetch(store_folder, missing, platform=LINUX, report=_quiet)
    assert _left(store_folder) == []


def test_the_packs_bots_are_listed_with_their_licence_and_the_platforms_command(tmp_path):
    archive, release = _pack(tmp_path)
    pack = fetch(tmp_path / "store", release, [archive], LINUX, _quiet)
    alpha, hive = packed_bots(pack, LINUX)
    assert (alpha.agent_id, alpha.name, alpha.hivemind) == ("ann/alpha", "Alpha", False)
    assert (alpha.root_dir, alpha.config) == (pack / "Alpha", pack / "Alpha" / "bot.toml")
    assert (alpha.run_command, alpha.licence) == ("./alpha --fast", "Alpha/LICENSE.txt")
    assert (hive.agent_id, hive.name, hive.hivemind) == ("bo/hive", "Hive", True)
    assert hive.root_dir == pack / "Shared" / "hive" / "bin"
    assert hive.config == pack / "Shared" / "hive" / "hive.bot.toml"
    assert (hive.run_command, hive.licence) == (None, PACK_DEFAULT_LICENCE)
    assert [bot.run_command for bot in packed_bots(pack, WINDOWS)] == ["alpha.exe", "hive.exe"]
    assert [bot.run_command for bot in packed_bots(pack, "macos-arm64")] == [None, None]
    with pytest.raises(StoreError, match="soccar-bots fetch"):
        packed_bots(tmp_path / "nowhere", LINUX)
    # A bot's environment: its table's strings, then its platform's, each as written.
    assert alpha.environment == {"VARIANT": "standard", "SAVES": "$HOME/alpha"}
    assert packed_bots(pack, WINDOWS)[0].environment == {"VARIANT": "standard",
                                                         "SAVES": "%APPDATA%/alpha"}
    assert packed_bots(pack, "macos-arm64")[0].environment == {"VARIANT": "standard"}
    assert hive.environment == {}


def test_a_packs_bot_is_started_as_its_bot_toml_says_with_pytorchs_libraries_in_reach(
        tmp_path, monkeypatch):
    pack_file = _archive(tmp_path)
    libraries_file = _archive(tmp_path, LIBRARIES, name="libraries.tar.xz")
    release = _release(_pin(pack_file), _pin(libraries_file))
    pack = fetch(tmp_path / "store", release, [pack_file, libraries_file], LINUX, _quiet)
    alpha, hive = packed_bots(pack, LINUX)
    variable = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    monkeypatch.setenv(variable, "this-shell's")
    libraries = str(pack / "torch-archive" / "torch" / "lib")
    searched = os.pathsep.join(["this-shell's"] * (os.name == "nt") + [libraries])
    assert hosted(alpha) == HostedBot(
        "ann/alpha", "Alpha", False, str(pack / "Alpha"), "./alpha --fast",
        {"VARIANT": "standard", "SAVES": "$HOME/alpha", variable: searched})
    renamed = hosted(alpha, ["--skill", "7"], "Alpha[Gold I]")
    assert (renamed.name, renamed.run_command[:17]) == ("Alpha[Gold I]", "./alpha --fast --")
    with pytest.raises(StoreError, match="bo/hive has no run command for this platform"):
        hosted(hive)
    # The bot's own word on where libraries are is kept, and so is a pack without them.
    (pack / "Alpha" / "bot.toml").write_text(
        ALPHA.replace("THREADS = 2", f'{variable} = "/its/own"'))
    own, _ = packed_bots(pack, LINUX)
    assert hosted(own).environment[variable] == "/its/own"
    alone = fetch(tmp_path / "alone", _release(_pin(pack_file)), [pack_file], LINUX, _quiet)
    assert variable not in hosted(packed_bots(alone, LINUX)[0]).environment


def test_kilobyte_is_started_at_a_skill_without_its_window_under_that_skills_name():
    assert kilobyte_launch(7) == (("--skill", "7", "--no-ui"), "Kilobyte[Gold I]")
    assert [kilobyte_launch(skill)[1] for skill in (1, 3, 18, 19, 21, 22)] == [
        "Kilobyte[Bronze I]", "Kilobyte[Bronze III]", "Kilobyte[Champ III]",
        "Kilobyte[Grand Champion I]", "Kilobyte[Grand Champion III]", "Kilobyte"]
    for skill in (0, 23):
        with pytest.raises(StoreError, match=f"Kilobyte's skill is 1 to 22, not {skill}"):
            kilobyte_launch(skill)


def test_soccar_bots_fetches_then_lists(tmp_path, monkeypatch, capsys):
    archive, release = _pack(tmp_path)
    monkeypatch.setattr(store, "pinned_release", lambda: release)
    monkeypatch.setattr(store, "platform_name", lambda: LINUX)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["list"])
    assert stopped.value.code == 2 and "soccar-bots fetch" in capsys.readouterr().err
    cli.main(["fetch", "--from", str(archive)])
    pack = tmp_path / "bots" / "botpack" / "r-test"
    assert capsys.readouterr().out.splitlines()[-1] == f"RLBot's pack r-test is in {pack}: 2 bots"
    cli.main(["list"])
    assert [line.split() for line in capsys.readouterr().out.splitlines()] == [
        ["agent", "id", "name", "hivemind", "licence", "run", "command", "(linux-x86_64)"],
        ["ann/alpha", "Alpha", "no", "Alpha/LICENSE.txt", "./alpha", "--fast"],
        ["bo/hive", "Hive", "yes", "pack", "default", "none"]]
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])
    shown = "".join(capsys.readouterr().out.split())           # The help wraps its lines.
    assert stopped.value.code == 0 and str(tmp_path / "bots") in shown
    for arguments, refusal in ((["check", "cy/gone"], "no bot with the agent id cy/gone"),
                               (["check", "ann/alpha", "--against", "cy/gone"], "cy/gone"),
                               (["check", "ann/alpha", "--skill", "7"],
                                "--skill is for Kilobyte")):
        with pytest.raises(SystemExit) as stopped:
            cli.main(arguments)
        assert stopped.value.code == 2 and refusal in capsys.readouterr().err
