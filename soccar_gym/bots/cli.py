"""``soccar-bots``: the community's bots for soccar-gym, fetched and listed.

``soccar-bots fetch`` puts the pinned release of RLBot's official pack in this computer's
store, and ``soccar-bots list`` lists its bots. See :mod:`soccar_gym.bots.store`.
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
    fetching.add_argument("--from", dest="archive_files", type=Path, metavar="ARCHIVE",
                          action="append", default=[],
                          help="a copy of one of the release's archives for this platform, to "
                               "use in place of downloading it; give it once for each copy")
    commands.add_parser("list", help="list the fetched pack's bots",
                        description="List the fetched pack's bots: agent id, name, whether "
                                    "one program drives a whole team (hivemind), licence file "
                                    "and the command that starts it on this platform.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    commands_parser = parser()
    arguments = commands_parser.parse_args(argv)
    release = store.pinned_release()
    try:
        if arguments.command == "fetch":
            pack = store.fetch(store.store_path(), release, arguments.archive_files)
            print(f"RLBot's pack {release.tag} is in {pack}: "
                  f"{len(store.packed_bots(pack))} bots")
        else:
            _list(store.pack_path(store.store_path(), release))
    except store.StoreError as error:
        commands_parser.error(str(error))


def _list(pack: Path) -> None:
    rows = [("agent id", "name", "hivemind", "licence",
             f"run command ({store.platform_name()})")]
    rows += [(bot.agent_id, bot.name, "yes" if bot.hivemind else "no", bot.licence,
              bot.run_command or "none") for bot in store.packed_bots(pack)]
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
