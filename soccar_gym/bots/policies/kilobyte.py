"""Kilobyte, a bot of the RLBot community, run inside the match.

Kilobyte is SubparNova's bot (https://github.com/SubparN0va/ByteBotpack, MIT licence): a policy
trained by self-play in RocketSim, in C++ with LibTorch, that plays 1v1, 2v2 and 3v3 and is
weakened on purpose down a scale of 22 skills, from "Bronze I" to its full strength. RLBot's
pack holds it as a program (:mod:`soccar_gym.bots.registry`, ``rlbot:SubparNova/KilobyteReduced``),
built for Linux x86_64 and for Windows.

This module is that bot ported to numpy, from the source of the pack's build
(:data:`SOURCE_COMMIT`): it needs no program beside the match and plays on every computer
this package runs on, from the same two weight files. What is ported, and from where:

- what it reads of a match, 233 numbers (``ByteObs.cpp``), from the state its program is sent
  (``RLBotClient.cpp``, ``RLBotBoostPads.h``) as this package's host sends it
  (:mod:`soccar_gym.bots.rlbot_packets`);
- the 90 actions it chooses among, and which of them a car can take (``ByteAction.cpp``);
- its network, two layers shared and four of its own (``RLBotMain.cpp``, ``Models.h``);
- how each skill draws an action (``SkillSettings.cpp``, ``ActionSampling.cpp``), how often it
  decides, and that a decision reaches the car seven ticks later;
- its kickoffs: below skill 7 the nearest car drives straight at the ball, and from skill 7
  on a kickoff is played with less randomness than the rest (``KickoffControl.h``).

Its automatic skill, which follows the score, and its window to choose a skill are not.

The program draws at random where it puts the other cars among the slots of what it reads,
and which action it takes. Here both are drawn from a generator the match gives the driver,
so a match is the same again from its seed.
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ...controls import NO_CONTROLS, Controls
from ...match import Car, Phase, Team
from .. import BotView
from .network import Perceptron, read_layers
from .sampling import Sampling, action_probabilities, draw

SOURCE = "https://github.com/SubparN0va/ByteBotpack"
#: The commit of the source that RLBot's pack r-60 builds, and this port follows.
SOURCE_COMMIT = "c13cf55f3a6e302e05c3b2099fe2b2681165fed8"
#: The weight files, by their path in the source, and the SHA-256 and size of each.
WEIGHT_FILES = {
    "SHARED_HEAD.lt": ("rlbot/kilobyte/SHARED_HEAD.lt", 5179871,
                       "2ad14e59b7986d1bdbe225f8709b20ee8f7808ac52ee1db8abfcfa9861cf309b"),
    "POLICY.lt": ("rlbot/kilobyte/POLICY.lt", 11767945,
                  "fbc969b8870df6529cf568df3e0d101597531455a48575e596d4e10c7eb5fd91"),
}
#: The skills: 1 is "Bronze I", 21 "Grand Champion III", and 22 its full strength.
SKILLS = (1, 22)
#: Below this skill the nearest car's kickoff is scripted.
SCRIPTED_KICKOFF_BELOW = 7
#: The ticks from a decision to the car's obeying it.
ACTION_DELAY = 7
OBSERVATION_SIZE = 233
#: The cars a team has at the most, which fixes the slots of what the policy reads.
MAX_TEAM_SIZE = 3

_POSITION, _VELOCITY, _SPIN = 1 / 5000, 1 / 2300, 1 / 3
_DODGE_SECONDS = 1.25
_SUPERSONIC_SPEED = 2200.0
#: The boost pads in the order the policy reads them (``CommonValues.h``): x, y, and whether
#: the pad is a big one.
_PAD_SPOTS = (
    (0, -4240, 0), (-1792, -4184, 0), (1792, -4184, 0), (-3072, -4096, 1), (3072, -4096, 1),
    (-940, -3308, 0), (940, -3308, 0), (0, -2816, 0), (-3584, -2484, 0), (3584, -2484, 0),
    (-1788, -2300, 0), (1788, -2300, 0), (-2048, -1036, 0), (0, -1024, 0), (2048, -1036, 0),
    (-3584, 0, 1), (-1024, 0, 0), (1024, 0, 0), (3584, 0, 1), (-2048, 1036, 0), (0, 1024, 0),
    (2048, 1036, 0), (-1788, 2300, 0), (1788, 2300, 0), (-3584, 2484, 0), (3584, 2484, 0),
    (0, 2816, 0), (-940, 3310, 0), (940, 3308, 0), (-3072, 4096, 1), (3072, 4096, 1),
    (-1792, 4184, 0), (1792, 4184, 0), (0, 4240, 0))
_BIG_PAD_SECONDS, _SMALL_PAD_SECONDS = 10.0, 4.0

# Each skill's sampling for 1v1, 2v2 and 3v3 (``SkillSettings.cpp``): temperature, top k,
# minimum relative probability, the best action's share, and the ticks between decisions.
_SKILL_ROWS = (
    ((2.5, 13, 0.0124999993, 0.114999995, 40), (2.5, 13, 0.0132082021, 0.11924921, 38),
     (2.5, 13, 0.013680337, 0.122082025, 36), (2.5, 12, 0.0141595751, 0.124957442, 35),
     (2.5, 12, 0.0151690515, 0.130170569, 32), (2.5, 12, 0.0162615087, 0.134986877, 30),
     (2.5, 12, 0.0164062493, 0.135625005, 30), (2.5, 12, 0.0174547061, 0.139818832, 29),
     (2.5, 12, 0.018081829, 0.142327324, 28), (2.47593904, 12, 0.0212365296, 0.16124931, 26),
     (2.45570183, 12, 0.0222765524, 0.170710891, 26),
     (2.41522717, 12, 0.0243565999, 0.189634055, 25),
     (2.25899267, 11, 0.0323857106, 0.262678683, 24),
     (2.14216042, 11, 0.0383898951, 0.317301571, 23),
     (2.0541265, 11, 0.043143101, 0.356408358, 22),
     (1.90480304, 10, 0.0515905581, 0.419291377, 20),
     (1.83549213, 10, 0.056389004, 0.4406178, 18), (1.74000001, 9, 0.063000001, 0.469999999, 16),
     (1.30744743, 6, 0.113324396, 0.672059596, 14), (1.11836004, 3, 0.0615472198, 0.853233576, 11),
     (1.01183605, 2, 0.00615472207, 0.970000029, 9)),
    ((2.5, 12, 0.0101359673, 0.110543787, 38), (2.5, 12, 0.0130681647, 0.122272618, 34),
     (2.5, 12, 0.0140982633, 0.126393035, 33), (2.5, 12, 0.0155727742, 0.132291093, 31),
     (2.5, 12, 0.0160414409, 0.134165764, 30), (2.5, 12, 0.0172215626, 0.138886258, 29),
     (2.5, 12, 0.0180968866, 0.142387554, 28), (2.47557116, 12, 0.0209895559, 0.160357803, 26),
     (2.46900582, 12, 0.0215928257, 0.164490715, 26),
     (2.37223768, 12, 0.0265658945, 0.209733069, 25),
     (2.24006987, 11, 0.0333581865, 0.271525741, 24),
     (2.22426844, 11, 0.0341702513, 0.278913498, 24),
     (2.17696166, 11, 0.0366014168, 0.301030964, 23),
     (2.05439544, 10, 0.0429002643, 0.358334541, 22),
     (1.90176308, 10, 0.0518010147, 0.420226753, 20),
     (1.88736463, 10, 0.0527978279, 0.424657017, 19),
     (1.76831234, 9, 0.0610399172, 0.461288512, 17), (1.49184775, 7, 0.0944104567, 0.581472218, 16),
     (1.29083145, 6, 0.123466969, 0.672034144, 15), (1.15206063, 4, 0.0790714994, 0.811444879, 12),
     (1.07709026, 3, 0.0400869548, 0.904408038, 10)),
    ((2.5, 12, 0.0134084933, 0.120450951, 37), (2.5, 12, 0.0138003873, 0.122802317, 36),
     (2.5, 12, 0.0145551972, 0.127331182, 33), (2.5, 12, 0.0162499994, 0.13499999, 31),
     (2.5, 12, 0.0175190866, 0.140076354, 29), (2.5, 12, 0.0192957371, 0.147182956, 27),
     (2.4951067, 12, 0.020065764, 0.151544973, 26), (2.45846462, 12, 0.0221345648, 0.169419169, 26),
     (2.43771935, 12, 0.0232006907, 0.179118216, 25),
     (2.36794496, 12, 0.026786495, 0.211739972, 25),
     (2.25315976, 11, 0.0326854885, 0.265405893, 24),
     (2.16107702, 11, 0.0374177508, 0.308457524, 23),
     (2.10875082, 10, 0.0401068702, 0.332921743, 22),
     (1.96099997, 10, 0.0476999991, 0.40200001, 21),
     (1.92117572, 10, 0.0504570603, 0.414253622, 20),
     (1.82930064, 10, 0.0568176471, 0.442522854, 18),
     (1.7840817, 9, 0.059948191, 0.456436396, 17), (1.45000005, 7, 0.0960000008, 0.600000024, 16),
     (1.29999995, 6, 0.122000001, 0.667999983, 15), (1.2157526, 5, 0.112191349, 0.732466757, 13),
     (1.10752773, 3, 0.0559144169, 0.866665602, 11)),
)


@dataclass(frozen=True)
class SkillSettings:
    """How Kilobyte plays at a skill.

    :ivar sampling: how it draws an action.
    :ivar decision_ticks: the ticks between two decisions.
    :ivar best_only: whether it takes the best action outright, as at its full strength.
    """

    sampling: Sampling
    decision_ticks: int
    best_only: bool = False


def skill_settings(skill: int, team_size: int) -> SkillSettings:
    """Kilobyte's settings at ``skill`` in a match of ``team_size`` cars a team.

    :raises ValueError: the skill is not one of :data:`SKILLS`, or the team size not 1, 2 or 3.
    """
    if (isinstance(skill, bool) or not isinstance(skill, int)
            or not SKILLS[0] <= skill <= SKILLS[1]):
        raise ValueError(f"Kilobyte's skill {skill!r}: a whole number from {SKILLS[0]} to "
                         f"{SKILLS[1]}")
    if team_size not in (1, 2, 3):
        raise ValueError(f"team size {team_size!r}: 1, 2 or 3")
    if skill == SKILLS[1]:
        return SkillSettings(Sampling(1.0, 1, 0.0, 1.0), 8, True)
    temperature, top_k, minimum, share, ticks = _SKILL_ROWS[team_size - 1][skill - 1]
    return SkillSettings(Sampling(temperature, top_k, minimum, share), ticks)


def kickoff_settings(settings: SkillSettings, skill: int) -> SkillSettings:
    """``settings`` as a kickoff is played with from skill 7 on: quicker, and nearer the best
    action. The three Gold skills are held less tightly than those above."""
    gold = 7 <= skill < 10
    sampling = settings.sampling
    return replace(settings, decision_ticks=10 if gold else 8, sampling=Sampling(
        min(sampling.temperature, 1.3 if gold else 1.2), min(sampling.top_k, 4),
        max(sampling.min_relative_probability, 0.12),
        max(sampling.best_action_probability, 0.6 if gold else 0.7)))


def _action_table() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The actions (throttle, steer, pitch, yaw, roll, jump, boost, handbrake), and for each
    whether a car on its wheels can take it, whether a car in the air can, and whether it
    jumps and boosts."""
    rows = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost and throttle != 1:
                        continue
                    rows.append((throttle, steer, 0, steer, 0, 0, boost, handbrake))
    ground_count = len(rows)
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if (jump and yaw) or (pitch == roll == jump == 0):
                            continue
                        handbrake = int(jump and bool(pitch or yaw or roll))
                        rows.append((boost, yaw, pitch, yaw, roll, jump, boost, handbrake))
    actions = np.array(rows, dtype=np.float32)
    places = np.arange(len(rows))
    jumps, boosts = actions[:, 5] != 0, actions[:, 6] != 0
    on_ground = places < ground_count
    # The first aerial action is left out for a car in the air, as in the policy's training.
    in_air = (places > ground_count) & ~jumps
    in_air |= on_ground & (actions[:, 0] == actions[:, 6]) & ((actions[:, 3] != 0)
                                                              == (actions[:, 7] != 0))
    return actions, on_ground, in_air, jumps, boosts


ACTIONS, _ON_GROUND, _IN_AIR, _JUMPS, _BOOSTS = _action_table()


@dataclass(frozen=True)
class _CarView:
    """A car as Kilobyte's program takes it from the state it is sent."""

    team: Team
    position: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    velocity: np.ndarray
    spin: np.ndarray
    boost: float
    on_ground: bool
    has_flip_or_jump: bool
    demolished: bool
    has_jumped: bool
    supersonic: bool
    turtled: bool


def _vector(vec) -> np.ndarray:
    return np.array((vec.x, vec.y, vec.z), dtype=np.float32)


def _car_view(view: BotView, car: Car) -> _CarView:
    state = view.car_states[car]
    demolished = car in view.match.respawn_ticks_left
    on_ground = bool(state.is_on_ground)
    flipped, double_jumped = bool(state.has_flipped), bool(state.has_double_jumped)
    # The program is not sent how long ago the car jumped: it is sent the time left to dodge
    # while there is some, and takes the rest from the car's other flags.
    if (not on_ground and state.has_jumped and not double_jumped and not flipped
            and state.air_time_since_jump < _DODGE_SECONDS):
        since_jump = state.air_time_since_jump
    elif on_ground or state.is_jumping or not state.has_jumped:
        since_jump = 0.0
    else:
        since_jump = _DODGE_SECONDS
    rot = state.rot_mat
    position, velocity, up = _vector(state.pos), _vector(state.vel), _vector(rot.up)
    return _CarView(
        car.team, position, _vector(rot.forward), _vector(rot.right), up, velocity,
        _vector(state.ang_vel), float(state.boost), on_ground,
        on_ground or (not flipped and not double_jumped and since_jump < _DODGE_SECONDS),
        demolished, bool(state.has_jumped), bool(state.is_supersonic),
        # On its roof on the floor: it may jump to come back on its wheels.
        bool(not demolished and not on_ground and up[2] < -0.9 and 0.0 <= position[2] < 60.0
             and abs(velocity[2]) < 50.0))


def action_mask(car: _CarView) -> np.ndarray:
    """Which of :data:`ACTIONS` ``car`` can take now."""
    mask = (_ON_GROUND if car.on_ground else _IN_AIR).copy()
    if car.boost <= 0.0:
        mask &= ~_BOOSTS
    if car.has_flip_or_jump or car.turtled:
        mask |= _JUMPS
    return mask


def _pad_order(pad_spots: Sequence[tuple[tuple[float, float, float], bool]]) -> list[int] | None:
    """The match's pad for each of the policy's 34, the nearest within 8 uu; None when the
    match's pads are not those, and the policy then reads every pad as picked up."""
    if len(pad_spots) != len(_PAD_SPOTS):
        return None
    order, used = [], set()
    for x, y, _ in _PAD_SPOTS:
        nearest, distance = None, 64.0
        for pad, ((pad_x, pad_y, _), _) in enumerate(pad_spots):
            squared = (pad_x - x) ** 2 + (pad_y - y) ** 2
            if pad not in used and squared < distance:
                nearest, distance = pad, squared
        if nearest is None:
            return None
        used.add(nearest)
        order.append(nearest)
    return order


def _pads(view: BotView, order: list[int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Whether each of the policy's pads is there, and the timer the program holds for each:
    the seconds since it was picked up, as the program is sent them."""
    active = np.zeros(len(_PAD_SPOTS), dtype=bool)
    timers = np.zeros(len(_PAD_SPOTS), dtype=np.float32)
    for place, (_, _, big) in enumerate(_PAD_SPOTS):
        duration = _BIG_PAD_SECONDS if big else _SMALL_PAD_SECONDS
        if order is None:
            timers[place] = duration
            continue
        pad = order[place]
        if view.pads_active[pad]:
            active[place] = True
            continue
        sent = (_BIG_PAD_SECONDS if view.pad_spots[pad][1] else _SMALL_PAD_SECONDS) \
            - view.pad_cooldowns[pad]
        timers[place] = sent if 0.0 < sent <= duration + 0.05 else duration
    return active, timers


def _car_numbers(car: _CarView, flip: np.ndarray, ball_position: np.ndarray,
                 ball_velocity: np.ndarray) -> np.ndarray:
    """The 30 numbers of one car; ``flip`` turns the field round for an orange car, and the
    ball is given turned already."""
    position, velocity, spin = car.position * flip, car.velocity * flip, car.spin * flip
    axes = np.stack((car.forward * flip, car.right * flip, car.up * flip))
    return np.concatenate((
        position * _POSITION, axes[0], axes[2], velocity * _VELOCITY, spin * _SPIN,
        axes @ spin * _SPIN, axes @ (ball_position - position) * _POSITION,
        axes @ (ball_velocity - velocity) * _VELOCITY,
        (car.boost / 100, car.on_ground, car.has_flip_or_jump, car.demolished, car.has_jumped,
         1.0)), dtype=np.float32)


def observation(me: int, cars: Sequence[_CarView], ball_position: np.ndarray,
                ball_velocity: np.ndarray, ball_spin: np.ndarray,
                pads: tuple[np.ndarray, np.ndarray],
                previous_action: np.ndarray, teammate_slots: Sequence[int],
                opponent_slots: Sequence[int]) -> np.ndarray:
    """What the policy reads for the car at place ``me`` of ``cars``.

    :param previous_action: the action the car obeys now, a row of :data:`ACTIONS` or the like.
    :param teammate_slots, opponent_slots: where each of the two teammate slots and of the
        three opponent slots goes, a permutation: the program draws them at random.
    """
    car = cars[me]
    orange = car.team is Team.ORANGE
    flip = np.array((-1, -1, 1) if orange else (1, 1, 1), dtype=np.float32)
    ball_position, ball_velocity = ball_position * flip, ball_velocity * flip
    active, timers = pads
    # The policy was trained with the pads' timers in the opposite order to the pads: kept.
    if orange:
        active = active[::-1]
    else:
        timers = timers[::-1]
    teammates = [other for place, other in enumerate(cars)
                 if place != me and other.team is car.team]
    opponents = [other for other in cars if other.team is not car.team]
    if len(teammates) > MAX_TEAM_SIZE - 1 or len(opponents) > MAX_TEAM_SIZE:
        raise ValueError(f"Kilobyte plays with at most {MAX_TEAM_SIZE} cars a team")
    empty = np.zeros(30, dtype=np.float32)
    slots = []
    for others, count, order in ((teammates, MAX_TEAM_SIZE - 1, teammate_slots),
                                 (opponents, MAX_TEAM_SIZE, opponent_slots)):
        filled = [_car_numbers(other, flip, ball_position, ball_velocity) for other in others]
        filled += [empty] * (count - len(filled))
        slots += [filled[place] for place in order]
    return np.concatenate((
        ball_position * _POSITION, ball_velocity * _VELOCITY, ball_spin * flip * _SPIN,
        previous_action, np.where(active, 1.0, 1.0 / (1.0 + timers)),
        (len(teammates) / 2, len(opponents) / 3),
        _car_numbers(car, flip, ball_position, ball_velocity), *slots), dtype=np.float32)


def _kickoff_drive(car: _CarView, ball_position: np.ndarray) -> np.ndarray:
    """The scripted kickoff's action: straight at the ball, with boost while it helps."""
    target = (ball_position - car.position)[:2]
    angle = math.atan2(float(target @ car.right[:2]), float(target @ car.forward[:2]))
    boost = (car.on_ground and not car.demolished and car.boost > 0.0 and not car.supersonic
             and math.hypot(*car.velocity[:2]) < _SUPERSONIC_SPEED and abs(angle) < 0.35)
    return np.array((1.0, min(max(angle * 3.0, -1.0), 1.0), 0, 0, 0, 0, boost, 0),
                    dtype=np.float32)


def weights_digest(folder: Path) -> str:
    """One SHA-256 for the two weight files in ``folder``.

    :raises ValueError: a file is missing, or is not the one this port was made for.
    """
    return _checked(folder, tuple(
        (name, (folder / name).stat().st_size if (folder / name).is_file() else -1,
         (folder / name).stat().st_mtime_ns if (folder / name).is_file() else -1)
        for name in WEIGHT_FILES))


@functools.lru_cache(maxsize=8)
def _checked(folder: Path, _files: tuple) -> str:
    both = hashlib.sha256()
    for name, (_, size, sha256) in WEIGHT_FILES.items():
        try:
            data = (folder / name).read_bytes()
        except OSError as error:
            raise ValueError(f"Kilobyte's weights: {folder / name} cannot be read "
                             f"({error.strerror or error})") from None
        if (len(data), hashlib.sha256(data).hexdigest()) != (size, sha256):
            raise ValueError(f"Kilobyte's weights: {folder / name} is not the file of "
                             f"{SOURCE} at {SOURCE_COMMIT[:7]}, whose SHA-256 is {sha256}")
        both.update(bytes.fromhex(sha256))
    return both.hexdigest()


@functools.lru_cache(maxsize=2)
def network(folder: Path) -> Perceptron:
    """Kilobyte's network, from the two weight files in ``folder``.

    :raises ValueError: a file is missing, is not the one this port was made for, or does not
        hold the network.
    """
    weights_digest(folder)
    perceptron = Perceptron([layer for name in WEIGHT_FILES
                             for layer in read_layers(folder / name)])
    if (perceptron.inputs, perceptron.outputs) != (OBSERVATION_SIZE, len(ACTIONS)):
        raise ValueError(f"Kilobyte's weights in {folder} make a network of "
                         f"{perceptron.inputs} inputs and {perceptron.outputs} outputs")
    return perceptron


class KilobyteDriver:
    """Kilobyte at the wheel of one car.

    :param car: the car it drives, one of ``cars``, the match's.
    :param skill: one of :data:`SKILLS`.
    :param policy: its network (:func:`network`).
    :param rng: what it draws from: where the other cars go in what it reads, and its action.
    :param pad_spots: the match's boost pads, in the order of a view's.
    :raises ValueError: the skill is none, or the match has more than three cars a team.
    """

    def __init__(self, car: Car, cars: Sequence[Car], skill: int, policy: Perceptron,
                 rng: np.random.Generator,
                 pad_spots: Sequence[tuple[tuple[float, float, float], bool]]) -> None:
        self._car, self._cars = car, tuple(cars)
        self._index = self._cars.index(car)
        self._team_size = max(sum(other.team is team for other in self._cars) for team in Team)
        self._skill = skill
        self._settings = skill_settings(skill, min(self._team_size, 3))
        if self._team_size > MAX_TEAM_SIZE:
            raise ValueError(f"Kilobyte plays with at most {MAX_TEAM_SIZE} cars a team")
        self._policy, self._rng = policy, rng
        self._pad_order = _pad_order(pad_spots)
        zero = np.zeros(8, dtype=np.float32)
        #: The action waiting for its tick, the action the car obeys, and the car's controls.
        self._action, self._obeyed, self._output = zero, zero, NO_CONTROLS
        self._tick: int | None = None
        self._ticks = 0
        self._next_decision, self._apply_at = -1, -1
        self._scripted = False
        # The kickoff the program follows: who takes it, and whether it is done.
        self._seen = self._was_kickoff_phase = self._kickoff_pending = False
        self._kickoff_score = -1
        self._taker, self._kickoff_done = -1, True
        self._touches: dict[Car, tuple[int, float]] = {}
        self._touch_baseline = -1.0

    def set_skill(self, skill: int) -> None:
        """Play at ``skill``, one of :data:`SKILLS`, from the next decision on. The driver is
        the same one: its draws and its timing go on.

        :raises ValueError: the skill is none.
        """
        self._settings = skill_settings(skill, min(self._team_size, 3))
        self._skill = skill

    def controls(self, view: BotView) -> Controls:
        match = view.match
        if match.phase is Phase.GOAL:
            return self._output                         # No ball: the program waits for one.
        if self._tick is not None:
            self._ticks += view.tick - self._tick
        self._tick = view.tick
        now = self._ticks
        ball_position, ball_velocity = _vector(view.ball.pos), _vector(view.ball.vel)
        kickoff = bool(abs(ball_position[0]) < 1.0 and abs(ball_position[1]) < 1.0
                       and 70.0 < ball_position[2] < 120.0
                       and float(np.linalg.norm(ball_velocity)) < 10.0)
        low = self._skill < SCRIPTED_KICKOFF_BELOW
        cars: list[_CarView] | None = None
        scripted = False
        if low:
            cars = [_car_view(view, car) for car in self._cars]
            scripted = (self._kickoff_script(view, cars, ball_position, kickoff)
                        and self._index == self._taker)
        settings = self._settings
        if kickoff and not low:
            settings = kickoff_settings(settings, self._skill)
        if scripted != self._scripted:
            # Into the script, what was decided before is dropped; out of it, the policy
            # decides at once, from the script's controls.
            self._apply_at, self._next_decision = -1, now
        self._scripted = scripted
        if scripted:
            self._action = self._obeyed = _kickoff_drive(cars[self._index], ball_position)
            self._apply_at = -1
        else:
            if 0 <= self._apply_at <= now:
                self._obeyed, self._apply_at = self._action, -1
            if now >= self._next_decision:
                if cars is None:
                    cars = [_car_view(view, car) for car in self._cars]
                self._action = self._decide(view, cars, ball_position, ball_velocity, settings)
                self._next_decision = now + settings.decision_ticks
                self._apply_at = now + ACTION_DELAY
        obeyed = self._obeyed
        self._output = Controls(*(float(value) for value in obeyed[:5]),
                                *(bool(value > 0.5) for value in obeyed[5:]))
        return self._output

    def _decide(self, view: BotView, cars: Sequence[_CarView], ball_position: np.ndarray,
                ball_velocity: np.ndarray, settings: SkillSettings) -> np.ndarray:
        numbers = observation(
            self._index, cars, ball_position, ball_velocity, _vector(view.ball.ang_vel),
            _pads(view, self._pad_order), self._obeyed,
            self._rng.permutation(MAX_TEAM_SIZE - 1), self._rng.permutation(MAX_TEAM_SIZE))
        probabilities = action_probabilities(self._policy(numbers[None])[0],
                                             action_mask(cars[self._index]), settings.sampling)
        chosen = (int(np.argmax(probabilities)) if settings.best_only
                  else draw(probabilities, self._rng))
        return ACTIONS[chosen]

    def _kickoff_script(self, view: BotView, cars: Sequence[_CarView],
                        ball_position: np.ndarray, kickoff: bool) -> bool:
        """Whether the scripted kickoff is on, after this view; it names its taker."""
        phase = view.match.phase
        kickoff_phase = phase in (Phase.COUNTDOWN, Phase.KICKOFF)
        score = sum(view.match.score.values())
        latest_touch = self._latest_touch(view)
        # The taker is named once, when a kickoff is set up: a ball that comes to rest at
        # the centre later in play starts no script.
        if (not self._seen or (kickoff_phase and not self._was_kickoff_phase)
                or score != self._kickoff_score):
            self._kickoff_pending = kickoff_phase or kickoff
        if kickoff and self._kickoff_pending:
            self._taker = self._kickoff_taker(cars, ball_position)
            self._kickoff_done = self._taker < 0
            self._touch_baseline = latest_touch
            self._kickoff_pending = False
        self._kickoff_score, self._seen, self._was_kickoff_phase = score, True, kickoff_phase
        if phase is Phase.COUNTDOWN:
            return not self._kickoff_done               # The cars are held: nothing to end it.
        if not self._kickoff_done:
            taker = cars[self._taker]
            if (latest_touch > self._touch_baseline or not kickoff or taker.demolished
                    or float(np.linalg.norm(taker.position - ball_position)) <= 400.0):
                self._kickoff_done = True
        return not self._kickoff_done

    def _kickoff_taker(self, cars: Sequence[_CarView], ball_position: np.ndarray) -> int:
        """The team's car nearest the ball; of two as near, the one on the team's left."""
        team = self._car.team
        best, distance, left = -1, 0.0, 0.0
        for place, car in enumerate(cars):
            if car.team is not team or car.demolished:
                continue
            its = float(np.linalg.norm(car.position - ball_position))
            its_left = float(car.position[0]) * (1 if team is Team.BLUE else -1)
            if best < 0 or its < distance - 1.0 or (abs(its - distance) <= 1.0
                                                    and its_left > left):
                best, distance, left = place, its, its_left
        return best

    def _latest_touch(self, view: BotView) -> float:
        """When a car last touched the ball (s), as the program is sent it; -1 before any."""
        for car in self._cars:
            hit = view.car_states[car].ball_hit_info
            known = self._touches.get(car)
            if hit.is_valid and (known is None or known[0] != hit.tick_count_when_hit):
                ticks_ago = view.physics_tick - hit.tick_count_when_hit - 1
                self._touches[car] = (hit.tick_count_when_hit,
                                      (view.tick - ticks_ago) / view.ticks_per_second)
        return max((seconds for _, seconds in self._touches.values()), default=-1.0)
