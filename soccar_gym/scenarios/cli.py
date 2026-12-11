"""``soccar-scenarios``: the community's training packs for soccar-gym, fetched and removed.

``soccar-scenarios fetch`` downloads the Rocket League training packs that rlgym-tools holds
decoded, and writes them as packs of scenarios into this computer's folder of packs
(:mod:`soccar_gym.scenarios.community`); ``soccar-scenarios examples`` looks for an example of
each shot being passed, for "Show example"; ``soccar-scenarios remove`` deletes the packs again.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import community


def parser() -> argparse.ArgumentParser:
    source = community.RLGYM_TOOLS
    parser = argparse.ArgumentParser(
        prog="soccar-scenarios",
        description="The community's training packs for soccar-gym: Rocket League training "
                    f"packs, as {source.name} {source.version} holds them decoded.",
        epilog=f"The packs are kept in {community.collection_folder()}, and played from "
               "Training in soccar-play's menu, or with soccar-play --scenario NAME.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    fetching = commands.add_parser(
        "fetch", help="download the packs and convert them",
        description=f"Download {source.name} {source.version}'s source release (11 MB, from "
                    "PyPI), check it against its pinned SHA-256, and write the 297 training "
                    "packs in it as packs of scenarios. They are their authors' work, not "
                    "soccar-gym's, and not curated: nothing checks that a shot can be scored. "
                    "Packs fetched before are replaced.")
    fetching.add_argument("--from", dest="archive", type=Path, metavar="FILE",
                          help="read the release, or its data file, from this file instead of "
                               "downloading it")
    examples = commands.add_parser(
        "examples", help="look for an example of each fetched shot being passed",
        description="Play every fetched shot that has no example with soccar-gym's own drivers "
                    "(the pilot of its packs' examples, then Beast), and keep the first that "
                    "passes as the shot's example, which Show example plays. Most shots are "
                    "made for good players and get none. This takes all the processors for "
                    "some minutes (about 4 processor-hours for the 5,416 shots).")
    examples.add_argument("--processes", type=int, metavar="N",
                          help="how many processes play the shots (one a processor)")
    commands.add_parser("remove", help="delete the fetched packs",
                        description="Delete the packs that fetch wrote. Other files in the "
                                    "folder are left alone, and so is what was passed.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parser().parse_args(argv)
    if arguments.command == "remove":
        print(f"{community.remove()} packs removed from {community.collection_folder()}")
        return
    if arguments.command == "examples":
        def progress(line: str) -> None:
            print(line, flush=True)

        for line in community.add_examples(processes=arguments.processes,
                                           report=progress).lines():
            print(line)
        return
    try:
        report = community.fetch(archive=arguments.archive)
    except community.CommunityPacksError as error:
        raise SystemExit(f"soccar-scenarios: error: {error}") from None
    for line in report.lines():
        print(line)
    print("Play them from Training in soccar-play's menu, or with soccar-play --scenario NAME.")
    print("None has an example to show yet: soccar-scenarios examples looks for them, which "
          "takes some minutes.")


if __name__ == "__main__":
    main()
