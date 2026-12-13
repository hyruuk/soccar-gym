"""Which bot a match's word for it stands for, and the bots of a match at their wheels.

A match names the bot of a car with a spec, a string ``[kind:]id[@version][?option=value]``:

- ``chaser``, ``beast``: the bots this package holds (:data:`~soccar_gym.bots.BOT_NAMES`).
- ``kilobyte``, ``kilobyte?skill=7``: Kilobyte run inside the match
  (:mod:`~soccar_gym.bots.policies.kilobyte`), at its full strength or at a skill from 1 to
  22, once its weights are on this computer (``soccar-bots fetch kilobyte``).
- ``rlbot:<agent id>``: a bot of RLBot's pack, which ``soccar-bots fetch`` puts on this
  computer and ``soccar-bots list`` lists, such as ``rlbot:rlgym/nexto``. Its program is
  started for the match and drives its car through a host that is RLBot's server for it
  (:mod:`~soccar_gym.bots.rlbot_host`). Kilobyte takes its skill, 1 to 22, as an option:
  ``rlbot:SubparNova/KilobyteReduced?skill=7``.
- ``file:<path of a bot.toml>``: any other bot written for RLBot version 5, hosted the same.
- ``policy:<folder>``: a policy trained with RLGym, run inside the match
  (:mod:`~soccar_gym.bots.policies.rlgym_policy`), which needs the extra ``rlgym``.

:func:`resolve` reads a spec once, when a match is set up, into a :class:`BotDescription`
that says exactly which bot it is; a spec that names no bot of this computer is refused
there, not in the middle of a match. :class:`MatchBots` are the drivers of one match's bots.
The programs of its hosted bots run from when it is made until it is closed.

A hosted bot is another person's program, run with the user's rights: see
:mod:`~soccar_gym.bots.rlbot_launch` for what it is started with.
"""

from __future__ import annotations

import importlib.metadata
import shutil
import tempfile
import urllib.parse
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..match import Car, CarBody, Team
from . import BOT_NAMES, DEFAULT_BOT, PARKED, Driver, make_driver, store
from .rlbot_launch import BotFailure, BotPrograms, HostedBot

#: The kinds of bots a spec can name; a spec that names none is of the first.
KINDS = ("builtin", "rlbot", "file", "policy")
#: Kilobyte run inside the match (:mod:`soccar_gym.bots.policies.kilobyte`): a bot of this
#: package once its weights are on the computer, with a ``skill`` option.
KILOBYTE = "kilobyte"
_NOT_STATED = "not stated"


@dataclass(frozen=True)
class BotDescription:
    """A bot, as exactly as this computer can say which one it is.

    :ivar spec: the spec that names it in full, with its version and every option.
    :ivar kind: one of :data:`KINDS`.
    :ivar id: its name in this package, its agent id in RLBot's pack, its ``bot.toml``, or
        its policy's folder.
    :ivar version: this package's version, or the release of RLBot's pack; None for a file
        and for a policy.
    :ivar sha256: one SHA-256 for the files of a hosted bot's folder, for Kilobyte's weights
        or for a policy's two files; None for a bot this package holds, which its version
        says.
    :ivar licence: its licence, or its licence file in the pack; ``"pack default"`` when the
        pack gives none for it, and ``"not stated"`` for a file without one.
    :ivar deterministic: whether it gives the same controls for the same match. No hosted
        bot is taken to.
    :ivar options: its options, as the spec gives them.
    :ivar hosted: its program, when it is hosted.
    """

    spec: str
    kind: str
    id: str
    version: str | None
    sha256: str | None
    licence: str
    deterministic: bool
    options: Mapping[str, str] = field(default_factory=dict)
    hosted: HostedBot | None = None

    def record(self) -> dict:
        """What it is, as a match's provenance and a server's log write it."""
        return {"kind": self.kind, "id": self.id, "version": self.version,
                "sha256": self.sha256, "licence": self.licence,
                "deterministic": self.deterministic, "options": dict(self.options)}


def resolve(spec: str | BotDescription) -> BotDescription:
    """The bot that ``spec`` names on this computer.

    :raises ValueError: ``spec`` names no bot this computer has, a version it does not have,
        or an option the bot does not take; or it names a hosted bot where bots cannot be
        hosted. The message says what there is, and how to get RLBot's pack.
    """
    if isinstance(spec, BotDescription):
        return spec
    kind, colon, rest = spec.partition(":")
    if not colon or kind not in KINDS[1:]:
        kind, rest = KINDS[0], spec
    rest, _, query = rest.partition("?")
    try:
        options = dict(urllib.parse.parse_qsl(query, keep_blank_values=True,
                                              strict_parsing=bool(query)))
    except ValueError as error:
        raise ValueError(f"bot {spec!r}: its options are not option=value pairs joined by "
                         f"&") from error
    if kind == "file":
        return _file_bot(spec, rest, options)
    if kind == "policy":
        return _policy_bot(spec, rest, options)
    bot_id, _, version = rest.partition("@")
    if kind == "rlbot":
        return _pack_bot(spec, bot_id, version or None, options)
    this_version = importlib.metadata.version("soccar-gym")
    if bot_id == KILOBYTE and version in ("", this_version):
        return _kilobyte(spec, this_version, options)
    if bot_id not in (*BOT_NAMES, PARKED):
        raise ValueError(
            f"bot {spec!r} is not one of {[*BOT_NAMES, KILOBYTE]}, nor rlbot:<agent id>, a bot of "
            f"RLBot's pack (soccar-bots fetch puts the pack on this computer and soccar-bots "
            f"list gives its agent ids), nor file:<path of a bot.toml>, nor policy:<folder of a "
            f"policy trained with RLGym>")
    if version not in ("", this_version):
        raise ValueError(f"bot {spec!r}: this soccar-gym is version {this_version}, and "
                         f"holds its {bot_id}")
    _no_options(spec, options)
    return BotDescription(bot_id, kind, bot_id, this_version, None, "MIT", True)


#: Kilobyte's skill where it is a car's bot for want of a choice: Gold I.
DEFAULT_KILOBYTE_SKILL = 7


def default_spec() -> str:
    """The bot the play window gives a car that was given none: Kilobyte, run inside the
    match, where this computer has its weights (RLBot's fetched pack holds them); the chaser
    elsewhere. A match made without the window (:class:`~soccar_gym.env.SoccarEnv`) gives
    such a car the chaser on every computer, so that what it plays does not depend on what
    was fetched."""
    if store.find_kilobyte_weights(store.store_path()) is None:
        return DEFAULT_BOT
    return f"{KILOBYTE}?skill={DEFAULT_KILOBYTE_SKILL}"


def _kilobyte(spec: str, version: str, options: Mapping[str, str]) -> BotDescription:
    """Kilobyte run inside the match, at the skill ``options`` name: its full strength unless
    they name one."""
    from .policies import kilobyte
    _no_options(spec, options, ("skill",))
    skill = options.get("skill", str(kilobyte.SKILLS[1]))
    try:
        kilobyte.skill_settings(int(skill), 1)
    except ValueError:
        raise ValueError(f"bot {spec!r}: Kilobyte's skill is a whole number from "
                         f"{kilobyte.SKILLS[0]} to {kilobyte.SKILLS[1]}, not {skill!r}") from None
    folder = store.find_kilobyte_weights(store.store_path())
    if folder is None:
        raise ValueError(
            f"bot {spec!r}: Kilobyte's weights are not on this computer. soccar-bots fetch "
            f"kilobyte downloads them (17 MB); RLBot's pack, which soccar-bots fetch downloads "
            f"where it is built, holds them too")
    try:
        digest = kilobyte.weights_digest(folder)
    except ValueError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error
    return BotDescription(f"{KILOBYTE}?skill={int(skill)}", KINDS[0], KILOBYTE, version, digest,
                          "MIT", True, {"skill": str(int(skill))})


def _no_options(spec: str, options: Mapping[str, str], taken: Sequence[str] = ()) -> None:
    unknown = sorted(set(options) - set(taken))
    if unknown:
        raise ValueError(f"bot {spec!r}: it takes "
                         + (f"the options {list(taken)}" if taken else "no option")
                         + f", not {unknown}")


def _hosting(spec: str) -> None:
    """:raises ValueError: this computer cannot host a bot."""
    try:
        from . import rlbot_host  # noqa: F401
    except ImportError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error


def _pack_bot(spec: str, agent_id: str, version: str | None,
              options: Mapping[str, str]) -> BotDescription:
    _hosting(spec)
    release = store.pinned_release()
    if version not in (None, release.tag):
        raise ValueError(f"bot {spec!r}: this soccar-gym fetches release {release.tag} of "
                         f"RLBot's pack, not {version}")
    pack = store.pack_path(store.store_path(), release)
    try:
        # The first of the bots that share an agent id, in the listing's order.
        packed = {bot.agent_id: bot for bot in reversed(store.packed_bots(pack))}
    except store.StoreError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error
    if agent_id not in packed:
        raise ValueError(f"bot {spec!r}: RLBot's pack in {pack} has no bot with the agent id "
                         f"{agent_id!r}. It has {sorted(packed, key=str.lower)}")
    bot = packed[agent_id]
    arguments, name = (), None
    if agent_id == store.KILOBYTE:
        _no_options(spec, options, ("skill",))
        skill = options.get("skill", str(store.KILOBYTE_SKILLS[1]))
        try:
            arguments, name = store.kilobyte_launch(int(skill))
        except (ValueError, store.StoreError) as error:
            raise ValueError(f"bot {spec!r}: Kilobyte's skill is a whole number from "
                             f"{store.KILOBYTE_SKILLS[0]} to {store.KILOBYTE_SKILLS[1]}, not "
                             f"{skill!r}") from error
        options = {"skill": str(int(skill))}
    else:
        _no_options(spec, options)
    full = f"rlbot:{agent_id}@{release.tag}" + ("?" + urllib.parse.urlencode(options)
                                                if options else "")
    return _hosted_bot(full, "rlbot", agent_id, release.tag, bot, bot.licence, options,
                       arguments, name)


def _file_bot(spec: str, path: str, options: Mapping[str, str]) -> BotDescription:
    _hosting(spec)
    _no_options(spec, options)
    config = Path(path).expanduser().resolve()
    try:
        bot = store.read_bot(config)
    except store.StoreError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error
    licence = _NOT_STATED if bot.licence == store.PACK_DEFAULT_LICENCE else bot.licence
    return _hosted_bot(f"file:{config}", "file", str(config), None, bot, licence, options)


def _policy_bot(spec: str, path: str, options: Mapping[str, str]) -> BotDescription:
    """A policy trained with RLGym, from its folder: read whole, so that what is wrong with
    it is said here and not in the middle of a match."""
    from .policies import rlgym_policy
    _no_options(spec, options)
    try:
        policy = rlgym_policy.read_policy(Path(path))
        rlgym_policy.RLGymPolicyDriver(Car(Team.BLUE, 1), [Car(Team.BLUE, 1)], policy,
                                       np.random.default_rng(0))
        digest = rlgym_policy.policy_digest(policy)
    except ValueError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error
    return BotDescription(f"policy:{policy.folder}", "policy", str(policy.folder), None, digest,
                          policy.licence, True)


def _hosted_bot(spec: str, kind: str, bot_id: str, version: str | None, bot: store.PackedBot,
                licence: str, options: Mapping[str, str], arguments: Sequence[str] = (),
                name: str | None = None) -> BotDescription:
    try:
        hosted = store.hosted(bot, arguments, name)
    except store.StoreError as error:
        raise ValueError(f"bot {spec!r}: {error}") from error
    return BotDescription(spec, kind, bot_id, version, store.folder_digest(bot.root_dir),
                          licence, False, dict(options), hosted)


class MatchBots:
    """The bots of one match, each at the wheel of its car.

    The programs of the hosted ones are started, and waited for until each is ready to play.
    They run until :meth:`close`, which a match's owner calls when the match is over; they
    are stopped too when this object is let go of, or when Python ends.

    :param bots: the bot of each car a bot drives.
    :param cars, car_bodies, pad_spots: the match's cars, the body of each, and the boost
        pads, which a hosted bot is told.
    :param step_wait_seconds: how long a step waits for the hosted bots' answers, for a
        match played at its own speed; None waits for every answer.
    :param rng: the match's generator. A bot that draws at random, Kilobyte or a policy
        trained with RLGym, is given a generator spawned from it, which takes nothing from
        the match's own draws: the match is the same again from its seed, and its kickoffs
        do not depend on its bots.
    :raises BotFailure: the program of a hosted bot did not start or did not come; the
        message ends with what the programs wrote. None is left running.
    :ivar drivers: each car's driver.
    """

    def __init__(self, bots: Mapping[Car, BotDescription], cars: Sequence[Car],
                 car_bodies: Mapping[Car, CarBody],
                 pad_spots: Sequence[tuple[tuple[float, float, float], bool]],
                 step_wait_seconds: float | None = None,
                 rng: np.random.Generator | None = None) -> None:
        kilobytes = [car for car in cars if car in bots and bots[car].id == KILOBYTE
                     and bots[car].kind == KINDS[0]]
        policies = [car for car in cars if car in bots and bots[car].kind == "policy"]
        self.drivers: dict[Car, Driver] = {
            car: make_driver(bot.id, car, cars) for car, bot in bots.items()
            if bot.hosted is None and car not in kilobytes and car not in policies}
        # Kilobyte's cars draw from the first generators spawned, whatever else plays.
        generators = dict(zip(
            kilobytes + policies,
            (np.random.default_rng() if rng is None else rng).spawn(
                len(kilobytes) + len(policies)), strict=True))
        if kilobytes:
            from .policies import kilobyte
            folder = store.find_kilobyte_weights(store.store_path())
            if folder is None:
                raise ValueError("Kilobyte's weights are no longer on this computer")
            policy = kilobyte.network(folder)
            for car in kilobytes:
                self.drivers[car] = kilobyte.KilobyteDriver(
                    car, cars, int(bots[car].options["skill"]), policy, generators[car],
                    pad_spots)
        if policies:
            from .policies import rlgym_policy
            for car in policies:
                self.drivers[car] = rlgym_policy.RLGymPolicyDriver(
                    car, cars, rlgym_policy.read_policy(Path(bots[car].id)), generators[car])
        self._finalizer = None
        self._host = None
        hosted = {car: bot.hosted for car, bot in bots.items() if bot.hosted is not None}
        if not hosted:
            return
        from .rlbot_host import RLBotHost
        host = RLBotHost(cars, car_bodies, pad_spots, hosted,
                         step_wait_seconds=step_wait_seconds)
        folder = Path(tempfile.mkdtemp(prefix="soccar-bots-"))
        programs = None
        try:
            programs = BotPrograms([bot for bot, _ in host.programs], host.port, folder)
            host.connect(programs.raise_if_exited)
        except BaseException as error:
            written = "" if programs is None else programs.quoted_outputs()
            _close(host, programs, folder)
            if isinstance(error, BotFailure) and written:
                raise BotFailure(f"{error}\n{written}") from error
            raise
        self._finalizer = weakref.finalize(self, _close, host, programs, folder)
        self._host = host
        self.drivers.update({car: host.driver(car) for car in hosted})

    def late_cars(self) -> frozenset[Car]:
        """The hosted cars that obeyed controls in the latest step while their bot's answer
        had not come: each kept the controls of its bot's latest answer."""
        return frozenset() if self._host is None else self._host.late

    def close(self) -> None:
        """Tell the hosted programs that the match is over, and stop what still runs."""
        if self._finalizer is not None:
            self._finalizer()


def _close(host, programs: BotPrograms | None, folder: Path) -> None:
    host.close()
    if programs is not None:
        programs.stop()
    shutil.rmtree(folder, ignore_errors=True)
