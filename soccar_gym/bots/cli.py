"""``soccar-bots``: the community's bots for soccar-gym, fetched, listed and tried out.

``soccar-bots fetch`` puts the pinned release of RLBot's official pack in this computer's
store, ``soccar-bots list`` lists its bots (:mod:`soccar_gym.bots.store`), and
``soccar-bots check`` has one play a short headless match (:mod:`soccar_gym.bots.check`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import store


def parser() -> argparse.ArgumentParser:
    release = store.pinned_release()
    parser = argparse.ArgumentParser(
        prog="soccar-bots",
        description="The community's bots for soccar-gym: RLBot's official pack "
                    f"(https://github.com/RLBot/botpack), release {release.tag}.",
        epilog=f"The bots are kept in {store.store_path()}; the environment variable "
               f"{store.STORE_VARIABLE} names another folder.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    fetching = commands.add_parser(
        "fetch", help="download the pack and unpack it",
        description=f"Download release {release.tag} of RLBot's pack for this platform, and "
                    "PyTorch's libraries that its C++ bots load, check each archive against "
                    "its pinned SHA-256 and unpack them. This is more than 1 GB of other "
                    "people's prebuilt programs; fetching runs none of them.")
    fetching.add_argument("what", nargs="?", choices=("pack", "kilobyte"), default="pack",
                          help="pack, the default; or kilobyte: only the two weight files, "
                               "17 MB, of Kilobyte, the pack's bot that soccar-gym also runs "
                               "inside the match (the bot kilobyte), on a Mac too. A fetched "
                               "pack holds them already")
    fetching.add_argument("--from", dest="archive_files", type=Path, metavar="ARCHIVE",
                          action="append", default=[],
                          help="a copy of one of the release's archives for this platform, or "
                               "of one of Kilobyte's weight files, to use in place of "
                               "downloading it; give it once for each copy")
    commands.add_parser("list", help="list the fetched pack's bots",
                        description="List the fetched pack's bots: agent id, name, whether "
                                    "one program drives a whole team (hivemind), licence file "
                                    "and the command that starts it on this platform.")
    lowest, highest = store.KILOBYTE_SKILLS
    checking = commands.add_parser(
        "check", help="have a bot of the pack play a short match",
        description="Start a bot of the fetched pack and have it drive orange1 in a headless "
                    "1v1 against the scripted chaser, or against another bot of the pack. "
                    "Report its answers and how long they took, when it touched the ball, "
                    "whether it changed its own folder and whether anything of it still "
                    "runs. This runs other people's prebuilt programs, with your rights: "
                    "each is started with a small environment that holds none of your "
                    "shell's variables, and stopped when the match is over. It needs "
                    "soccar-gym[rlbot], on Linux x86_64 or Windows.")
    checking.add_argument("agent_id", help="the bot's agent id, as soccar-bots list gives it")
    checking.add_argument("--against", metavar="AGENT_ID",
                          help="the bot of the pack that drives blue1, in place of the chaser")
    checking.add_argument("--skill", type=int, metavar="N",
                          help=f"Kilobyte's skill, {lowest} (Bronze I) to {highest} (full "
                               f"strength, which is what it plays at when this is not given)")
    checking.add_argument("--seconds", type=float, default=20.0,
                          help="the match time to play, countdown included (default: 20)")
    checking.add_argument("--whole-match", action="store_true",
                          help="play until the match ends: five minutes on its clock, then "
                               "overtime")
    checking.add_argument("--seed", type=int, default=0,
                          help="what the kickoff spots are drawn from (default: 0)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    commands_parser = parser()
    arguments = commands_parser.parse_args(argv)
    release = store.pinned_release()
    try:
        if arguments.command == "fetch" and arguments.what == "kilobyte":
            folder = store.fetch_kilobyte(store.store_path(), arguments.archive_files)
            print(f"Kilobyte's weights are in {folder}: the bot kilobyte plays, at a skill "
                  f"from 1 to 22 (kilobyte?skill=7)")
        elif arguments.command == "fetch":
            pack = store.fetch(store.store_path(), release, arguments.archive_files)
            print(f"RLBot's pack {release.tag} is in {pack}: "
                  f"{len(store.packed_bots(pack))} bots")
        elif arguments.command == "list":
            _list(store.pack_path(store.store_path(), release))
        else:
            _check(store.pack_path(store.store_path(), release), arguments)
    except store.StoreError as error:
        commands_parser.error(str(error))


def _check(pack: Path, arguments: argparse.Namespace) -> None:
    packed = {bot.agent_id: bot for bot in reversed(store.packed_bots(pack))}
    agent_ids = {"orange1": arguments.agent_id}
    if arguments.against is not None:
        agent_ids["blue1"] = arguments.against
    if arguments.skill is not None and store.KILOBYTE not in agent_ids.values():
        raise store.StoreError(f"--skill is for Kilobyte, {store.KILOBYTE}")
    hosted = {}
    for car_name, agent_id in agent_ids.items():
        if agent_id not in packed:
            raise store.StoreError(f"the pack in {pack} has no bot with the agent id "
                                   f"{agent_id}: soccar-bots list gives its bots")
        launch = ((), None)
        if agent_id == store.KILOBYTE:
            highest = store.KILOBYTE_SKILLS[1]
            launch = store.kilobyte_launch(highest if arguments.skill is None
                                           else arguments.skill)
        hosted[car_name] = store.hosted(packed[agent_id], *launch)
    # The match and the host are imported here: fetching and listing need neither RocketSim
    # nor RLBot's messages.
    from ..match import match_cars
    from ..simulation import load_homemade_arena
    try:
        from .check import check
    except ImportError as error:
        raise store.StoreError(str(error)) from error
    from .rlbot_launch import BotFailure
    load_homemade_arena()
    bots = {car: hosted[car.name] for car in match_cars(1) if car.name in hosted}
    try:
        report = check(bots, None if arguments.whole_match else arguments.seconds,
                       arguments.seed)
    except BotFailure as error:
        raise SystemExit(f"soccar-bots: the check failed: {error}") from error
    print("\n".join(report.lines()))
    if report.failures:
        raise SystemExit("\n".join(["soccar-bots: the check failed:", *report.failures]))


def _list(pack: Path) -> None:
    rows = [("agent id", "name", "hivemind", "licence",
             f"run command ({store.platform_name()})")]
    rows += [(bot.agent_id, bot.name, "yes" if bot.hivemind else "no", bot.licence,
              bot.run_command or "none") for bot in store.packed_bots(pack)]
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
