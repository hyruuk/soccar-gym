"""One soccar match on RocketSim, played a step at a time: the cars its clients drive obey the
controls they give, and bots (:mod:`soccar_gym.bot`) drive every other car.

A client is whoever gives a car its controls each step: the agent of
:class:`~soccar_gym.env.SoccarEnv`, or a player over the network. The match follows
:mod:`soccar_gym.match`'s rules; its kickoff and respawn spots are drawn from the random
generator it is given, so the same generator state and the same controls play the same 1v1.
With more than two cars they do not always: RocketSim steps its cars in the order it holds
them in memory, which differs from one process to the next and shows when cars touch.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from .arena_geometry import HOMEMADE_ARENA_FOLDER, MANIFEST_FILE_NAME, read_manifest
from .bots import DEFAULT_BOT, BotView, make_driver
from .controls import NO_CONTROLS, Controls
from .engine import KICKOFF_SPOT_COUNT, RESPAWN_SPOT_COUNT, SoccarArena, load_rocketsim
from .match import (TEAMS, TICKS_PER_SECOND, ArenaChanges, Car, CarBody, Match, Phase, Team,
                    TickEvents)
from .scenarios.model import ScenarioStatus
from .snapshot import BallSnapshot, CarSnapshot, Snapshot


def load_homemade_arena() -> dict[str, str]:
    """Load RocketSim with the homemade arena, which a process does once; return the arena's
    manifest: each mesh file and its SHA-256."""
    manifest = read_manifest(HOMEMADE_ARENA_FOLDER / MANIFEST_FILE_NAME)
    load_rocketsim(HOMEMADE_ARENA_FOLDER, manifest)
    return manifest


def pad_spots() -> tuple[tuple[tuple[float, float, float], bool], ...]:
    """Each boost pad's position (uu) and whether it is big, in RocketSim's order."""
    return SoccarArena().pad_spots()


class MatchSimulation:
    """A soccar match, from its first kickoff's countdown to its end.

    :param team_size: cars a team.
    :param match_ticks: the regulation time, in ticks.
    :param ticks_per_step: physics ticks a step.
    :param client_cars: the cars clients drive; bots drive the others.
    :param rng: where the kickoff and respawn spots are drawn from.
    :param car_bodies: the body of each car that does not keep its default one
        (:func:`~soccar_gym.match.match_car_bodies`).
    :param bots: the bot of each car that the scripted chaser does not drive
        (:data:`~soccar_gym.bots.BOT_NAMES`); a client's car has none.
    :param rules: the rules it follows in place of a match's, such as an attempt's
        (:class:`~soccar_gym.scenarios.rules.ScenarioRules`); ``match_ticks`` then counts for
        nothing.
    :param start: what sets the arena up in place of the first kickoff.
    :param watch: asked once per tick, after the arena stepped or did not, for the tick's
        events as the rules read them (:class:`~soccar_gym.scenarios.watch.Watch`).
    :raises ValueError: a client car, or a car given a body or a bot, is not one of the
        match's; a client's car is given a bot; or a bot is not one this package has.
    :ivar cars: every car, blue's then orange's (:func:`~soccar_gym.match.match_cars`).
    :ivar car_bodies: each car's body.
    :ivar bots: the name of the bot of each car no client drives.
    """

    def __init__(self, team_size: int, match_ticks: int, ticks_per_step: int,
                 client_cars: Iterable[Car], rng: np.random.Generator,
                 car_bodies: Mapping[Car, CarBody] | None = None,
                 bots: Mapping[Car, str] | None = None, rules: Any = None,
                 start: Callable[[SoccarArena], None] | None = None,
                 watch: Callable[..., TickEvents] | None = None) -> None:
        self._team_size = team_size
        self._ticks_per_step = ticks_per_step
        self._rng = rng
        self._arena = SoccarArena(team_size, car_bodies)
        self.cars = self._arena.cars
        self.car_bodies = self._arena.car_bodies
        self._client_cars = frozenset(client_cars)
        if not self._client_cars <= set(self.cars):
            raise ValueError(f"client cars {sorted(car.name for car in self._client_cars)}: "
                             f"cars of this match, {[car.name for car in self.cars]}")
        self._match = Match(match_ticks) if rules is None else rules
        self._watch = watch
        if start is None:
            self._arena.place_for_kickoff(self._kickoff_spots())
        else:
            start(self._arena)
        self._applied = dict.fromkeys(self.cars, NO_CONTROLS)
        bots = dict(bots or {})
        if not set(bots) <= set(self.cars) - self._client_cars:
            raise ValueError(f"bots for {sorted(car.name for car in bots)}: cars of this match "
                             f"that no client drives")
        self.bots = {car: bots.get(car, DEFAULT_BOT) for car in self.cars
                     if car not in self._client_cars}
        self._drivers = {car: make_driver(name, car, self.cars)
                         for car, name in self.bots.items()}
        self._pad_spots = self._arena.pad_spots()
        self._step = 0
        self._clear_step_events()

    @property
    def has_ended(self) -> bool:
        """Whether the match is over."""
        return self._match.phase is Phase.ENDED

    def hand_to_bot(self, car: Car) -> None:
        """Let a bot drive ``car``, a client's until now, from the next step on.

        :raises ValueError: no client drives ``car``.
        """
        if car not in self._client_cars:
            raise ValueError(f"{car.name}: no client drives it")
        self._client_cars -= {car}
        self.bots[car] = DEFAULT_BOT
        self._drivers[car] = make_driver(DEFAULT_BOT, car, self.cars)

    def step(self, client_controls: Mapping[Car, Controls]) -> None:
        """Play one step: its ticks, each car obeying its controls whenever the match lets it.

        :param client_controls: the controls of each car a client drives.
        :raises ValueError: the match has ended, or ``client_controls`` are not for exactly the
            cars clients drive.
        """
        if self.has_ended:
            raise ValueError("the match has ended")
        if set(client_controls) != self._client_cars:
            raise ValueError(f"controls for {sorted(car.name for car in client_controls)}: "
                             f"clients drive {sorted(car.name for car in self._client_cars)}")
        wanted = {**self._bot_controls(), **client_controls}
        self._clear_step_events()
        for _ in range(self._ticks_per_step):
            if self.has_ended:
                break
            events = TickEvents()
            if self._match.physics_runs:
                for car in self.cars:
                    obeys = self._match.takes_controls(car)
                    self._applied[car] = wanted[car] if obeys else NO_CONTROLS
                    self._arena.set_controls(car, self._applied[car])
                events = self._arena.tick()
            else:
                self._applied = dict.fromkeys(self.cars, NO_CONTROLS)
            if self._watch is not None:
                events = self._watch(self._arena, events, wanted, self._match.physics_runs)
            scores = dict(self._match.score)
            self._apply(self._match.tick(events))
            self._record(events, scores)
        self._step += 1

    def snapshot(self) -> Snapshot:
        """The match as it is now, at the end of its latest step."""
        ball = self._arena.ball
        ball_axes = ball.rot_mat
        cars = []
        for car in self.cars:
            state = self._arena.car(car)
            axes, angle = state.rot_mat, state.rot_mat.as_angle()
            cars.append(CarSnapshot(
                car, state.pos.as_numpy(), state.vel.as_numpy(), state.ang_vel.as_numpy(),
                axes.forward.as_numpy(), axes.right.as_numpy(), axes.up.as_numpy(),
                angle.yaw, angle.pitch, angle.roll, state.boost, state.is_on_ground,
                state.has_flip_or_jump(), state.is_supersonic, state.is_demoed,
                self._applied[car], self._step_touches[car], self._step_demolitions[car]))
        return Snapshot(
            self._step, self._match.state(), self._step_goal,
            BallSnapshot(ball.pos.as_numpy(), ball.vel.as_numpy(), ball.ang_vel.as_numpy(),
                         ball_axes.forward.as_numpy(), ball_axes.right.as_numpy(),
                         ball_axes.up.as_numpy()),
            tuple(cars), self._arena.pads_active(), self._scenario_status())

    def _scenario_status(self) -> ScenarioStatus | None:
        """An attempt's status with the latest step's marks, or None in a match."""
        if isinstance(self._match, Match):
            return None
        return dataclasses.replace(self._match.status(), events=tuple(sorted(self._step_marks)))

    def _bot_controls(self) -> dict[Car, Controls]:
        """Each bot's controls for the next step, from the match as it is now."""
        if not self._drivers:
            return {}
        view = BotView(
            self.cars, {car: self._arena.car(car) for car in self.cars}, self._arena.ball,
            self._arena.pads_active(), self._arena.pad_cooldowns(), self._pad_spots,
            self._match.state(), {car: self._match.takes_controls(car) for car in self.cars},
            self._step * self._ticks_per_step, TICKS_PER_SECOND, self._ticks_per_step,
            self._arena.predict_ball)
        return {car: driver.controls(view) for car, driver in self._drivers.items()}

    def _kickoff_spots(self) -> list[int]:
        """A different kickoff spot for each car of a team, drawn at random."""
        spots = self._rng.permutation(KICKOFF_SPOT_COUNT)[:self._team_size]
        return [int(spot) for spot in spots]

    def _apply(self, changes: ArenaChanges) -> None:
        if changes.kickoff:
            self._arena.place_for_kickoff(self._kickoff_spots())
        if changes.remove_ball:
            self._arena.remove_ball()
        if changes.place_ball is not None:
            self._arena.place_ball(*changes.place_ball)
        for team in TEAMS:
            cars = [car for car in changes.respawn if car.team is team]
            if not cars:
                continue
            # A team's cars that come back together come back at different spots.
            spots = self._rng.permutation(RESPAWN_SPOT_COUNT)[:len(cars)]
            for car, spot in zip(cars, spots, strict=True):
                self._arena.respawn(car, int(spot))

    def _clear_step_events(self) -> None:
        self._step_goal: Team | None = None
        self._step_touches = dict.fromkeys(self.cars, False)
        self._step_demolitions = dict.fromkeys(self.cars, False)
        self._step_marks: set[str] = set()

    def _record(self, events: TickEvents, scores_before_tick: dict[Team, int]) -> None:
        for team in TEAMS:
            if self._match.score[team] > scores_before_tick[team]:
                self._step_goal = team
        for car in events.touched:
            self._step_touches[car] = True
        for car in events.demolished:
            self._step_demolitions[car] = True
        self._step_marks |= getattr(self._match, "tick_marks", frozenset())
