"""What one player sees of a match: Rocket League's camera behind their car, on car cam or
ball cam, and the frame it shows with the on-screen display over it, drawn from snapshots
(:mod:`soccar_gym.snapshot`).

The camera moves only when the view is given a new snapshot, as far as the match moved on;
drawing changes nothing. A car that a new snapshot shows demolished bursts where the snapshot
before had it, and the burst plays on as the match moves on. A notice (a LAN match paused, say) takes the place of the match's own
banner, and with no snapshot to show, a frame shows a notice alone.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .arena_geometry import HOMEMADE_ARENA_FOLDER, collision_mesh_files, read_collision_mesh_file
from .camera import CameraSettings, advance_rig, camera_view, start_rig
from .hud import Hud, HudPainter, held_inputs, hud_for, input_words, scenario_hud_for
from .match import Car, CarBody, match_car_bodies
from .renderer import DEMOLITION_SECONDS, CarPose, Demolition, GateRing, Renderer, Scene
from .snapshot import Snapshot


#: How long an example's input stays on screen once it is let go: a press of a few steps,
#: a jump's, can then be read.
INPUT_SHOWN_SECONDS = 0.4


@dataclass(frozen=True)
class Notice:
    """What a frame says in place of the match's own banner: a word, and a line under it."""

    banner: str
    caption: str = ""


class SoccarView:
    """One player's view of a match, behind ``car``.

    :param car: the car the camera follows.
    :param camera_settings: the player's camera settings.
    :param frame_size: the frames' width and height in pixels, or None to draw none.
    :param pad_spots: each boost pad's position and whether it is big, in RocketSim's order;
        needed only to draw.
    :param car_bodies: the body each car is drawn with; a car left out, with its default one
        (:data:`~soccar_gym.match.DEFAULT_CAR_BODIES`).
    :raises RuntimeError: frames are asked for, and no OpenGL 3.3 context opens.
    """

    def __init__(self, car: Car, camera_settings: CameraSettings,
                 frame_size: tuple[int, int] | None = None,
                 pad_spots: Sequence[tuple[tuple[float, float, float], bool]] = (),
                 car_bodies: Mapping[Car, CarBody] | None = None) -> None:
        self.car = car
        self._car_bodies = dict(car_bodies or {})
        self._camera_settings = camera_settings
        self._renderer: Renderer | None = None
        self._snapshot: Snapshot | None = None
        self._notice: Notice | None = None
        self._ball_cam, self._ball_cam_held = True, False
        self._input_names: dict[str, str] = {}
        self._page_keys: tuple[str, str] | None = None
        self._page = 0
        self._shows_outcome = True
        self._example = False
        self._held_ago: dict[str, float] = {}
        self._frame: np.ndarray | None = None
        self._demolitions: tuple[Demolition, ...] = ()
        if frame_size is not None:
            meshes = [read_collision_mesh_file(path)
                      for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
            self._renderer = Renderer(*frame_size, meshes, pad_spots)
            self._hud_painter = HudPainter(*frame_size)

    @property
    def draws_frames(self) -> bool:
        """Whether the view draws frames."""
        return self._renderer is not None

    @property
    def gl_renderer(self) -> str | None:
        """The OpenGL renderer that draws the frames, or None without frames."""
        return None if self._renderer is None else self._renderer.gl_renderer

    @property
    def ball_cam(self) -> bool:
        """Whether the camera is on ball cam."""
        return self._ball_cam

    def start(self, snapshot: Snapshot, notice: Notice | None = None,
              example: bool = False, was_read: bool | None = None) -> None:
        """Settle the camera behind the car at a match's first snapshot: on ball cam, unless
        it is an attempt at a scenario that starts on car cam.

        :param example: whether the frames name what the car is held with, as it plays: an
            example's inputs, for whoever watches it to learn them.
        :param was_read: whether the scenario's explanation opens on its last page, as read
            already, or on its first; None, the default: on its last if the scenario is the
            one this view showed before.
        """
        self._example, self._held_ago = example, {}
        # A scenario that is played again opens on its last page: it was read, and what
        # begins the attempt is one press away.
        again = (self._snapshot is not None and None not in (self._snapshot.scenario,
                                                             snapshot.scenario)
                 and self._snapshot.scenario.scenario == snapshot.scenario.scenario)
        if was_read is not None:
            again = was_read
        self._page = max(_pages(snapshot) - 1, 0) if again else 0
        self._ball_cam = snapshot.scenario is None or snapshot.scenario.scenario.ball_cam
        self._ball_cam_held = False
        car = snapshot.car(self.car)
        self._rig = start_rig(car.position, car.forward, car.up, self._ball_cam)
        self._demolitions = ()
        self._snapshot, self._notice, self._frame = snapshot, notice, None

    def show_notice(self, notice: Notice) -> None:
        """Show ``notice`` alone, with no match to show."""
        self._snapshot, self._notice, self._frame = None, notice, None

    def name_inputs(self, names: Mapping[str, str]) -> None:
        """Say what holds each input for this player, ``{"boost": "X"}``: a scenario's text
        that names an input in braces then shows it by that
        (:func:`~soccar_gym.scenarios.model.worded`)."""
        if dict(names) != self._input_names:
            self._input_names, self._frame = dict(names), None

    def show_pages(self, next_key: str, previous_key: str) -> None:
        """Show a scenario's explanation a paragraph at a time while its attempt waits, and
        under it what turns the pages: ``next_key`` for the next one, which on the last page
        begins the attempt, ``previous_key`` for the one before. For frames a player reads,
        who then turns them with :meth:`turn_page`."""
        if (next_key, previous_key) != self._page_keys:
            self._page_keys, self._frame = (next_key, previous_key), None

    def show_outcome(self, is_shown: bool) -> None:
        """Say, or not, how an attempt or a match ended on the frames after its end: PASSED
        or FAILED and why, or who wins. Said unless this is called with False."""
        if is_shown != self._shows_outcome:
            self._shows_outcome, self._frame = is_shown, None

    def hide_pages(self) -> None:
        """Show a scenario's explanation whole again, in one box, with nothing under it."""
        if self._page_keys is not None:
            self._page_keys, self._frame = None, None

    def turn_page(self, step: int) -> bool:
        """Show the explanation's page ``step`` after this one (before it, below zero);
        False if there is none, as on the last page, or if no attempt waits."""
        status = None if self._snapshot is None else self._snapshot.scenario
        if status is None or not status.waiting or not 0 <= self._page + step < _pages(
                self._snapshot):
            return False
        self._page, self._frame = self._page + step, None
        return True

    def press_ball_cam(self, is_held: bool) -> None:
        """The ball cam button, held or not: a press switches between car cam and ball cam."""
        if is_held and not self._ball_cam_held:
            self._ball_cam = not self._ball_cam
        self._ball_cam_held = is_held

    def advance(self, snapshot: Snapshot, seconds: float, notice: Notice | None = None) -> None:
        """Move the camera on to ``snapshot``, ``seconds`` of the match after the last one; with
        none, the camera stays where it is."""
        if seconds > 0:
            car = snapshot.car(self.car)
            self._rig = advance_rig(self._rig, car.position, car.forward, car.is_on_ground,
                                    _looked_at(snapshot), self._ball_cam, seconds,
                                    self._camera_settings, car.up)
            self._demolitions = tuple(
                dataclasses.replace(demolition, seconds=demolition.seconds + seconds)
                for demolition in self._demolitions
                if demolition.seconds + seconds < DEMOLITION_SECONDS - 1e-9)
        if self._snapshot is not None:
            self._demolitions += self._demolished_since(self._snapshot, snapshot)
        if self._example:
            car = snapshot.car(self.car)
            shown = {name: ago + seconds for name, ago in self._held_ago.items()
                     if ago + seconds <= INPUT_SHOWN_SECONDS}
            self._held_ago = {**shown, **dict.fromkeys(
                held_inputs(car.controls, car.is_on_ground), 0.0)}
        self._snapshot, self._notice, self._frame = snapshot, notice, None

    def contents(self) -> tuple[Scene, Hud] | Notice:
        """What the frame of the latest snapshot or notice shows, before it is drawn: the scene
        and the on-screen display over it, or a notice alone.

        :raises ValueError: the view has nothing to show yet.
        """
        if self._snapshot is not None:
            car = self._snapshot.car(self.car)
            if self._snapshot.scenario is not None:
                hud = scenario_hud_for(self._snapshot.scenario, self._snapshot.match, car.boost,
                                       self._input_names, self._page, self._page_keys,
                                       self._example, self._shows_outcome)
                if self._example and self._snapshot.scenario.outcome is None:
                    # In a fixed order, so that a box does not jump about as others come.
                    order = ("reverse", "throttle", "boost", "powerslide", "jump", "left",
                             "right", "forward", "back")
                    held = [name for name in order if name in self._held_ago]
                    hud = dataclasses.replace(hud, inputs=input_words(held, self._input_names))
            else:
                hud = hud_for(self._snapshot.match, car.boost, self.car, self._shows_outcome)
            if self._notice is not None:
                hud = dataclasses.replace(hud, banner=self._notice.banner, banner_team=None,
                                          caption=self._notice.caption)
            return self._scene(), hud
        if self._notice is not None:
            return self._notice
        raise ValueError("this view has nothing to show yet")

    def frame(self) -> np.ndarray:
        """The frame of the latest snapshot or notice, ``(height, width, 3)`` RGB bytes with the
        on-screen display, read-only; drawn once, however often it is asked for.

        :raises ValueError: the view draws no frames, or has nothing to show yet.
        """
        if self._renderer is None:
            raise ValueError("this view draws no frames")
        if self._frame is not None:
            return self._frame
        contents = self.contents()
        if isinstance(contents, Notice):
            self._frame = self._hud_painter.message(contents.banner, contents.caption)
        else:
            scene, hud = contents
            self._frame = self._hud_painter.paint(self._renderer.draw(scene), hud)
        self._frame.flags.writeable = False
        return self._frame

    def close(self) -> None:
        """Let go of the OpenGL context; the view draws no more frames."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _demolished_since(self, before: Snapshot, after: Snapshot) -> tuple[Demolition, ...]:
        """The demolitions between two snapshots, each of the car as ``before`` has it: the
        last that shows it whole."""
        bodies = match_car_bodies(len(after.cars) // 2, self._car_bodies)
        return tuple(
            Demolition(was.car.team, tuple(was.position.tolist()), tuple(was.forward.tolist()),
                       tuple(was.right.tolist()), tuple(was.up.tolist()),
                       tuple(was.velocity.tolist()), 0.0, bodies[was.car])
            for was, now in zip(before.cars, after.cars, strict=True)
            if now.is_demolished and not was.is_demolished)

    def _scene(self) -> Scene:
        snapshot = self._snapshot
        ball = snapshot.ball_in_play
        bodies = match_car_bodies(len(snapshot.cars) // 2, self._car_bodies)
        cars = tuple(CarPose(car.car.team, tuple(car.position.tolist()),
                             tuple(car.forward.tolist()), tuple(car.right.tolist()),
                             tuple(car.up.tolist()), visible=not car.is_demolished,
                             boosting=car.controls.boost and car.boost > 0,
                             body=bodies[car.car], supersonic=car.is_supersonic)
                     for car in snapshot.cars)
        camera = camera_view(self._rig, snapshot.car(self.car).position, _looked_at(snapshot),
                             self._camera_settings)
        axes = snapshot.ball
        return Scene(camera, None if ball is None else tuple(ball), cars, snapshot.pads_active,
                     (tuple(axes.forward.tolist()), tuple(axes.right.tolist()),
                      tuple(axes.up.tolist())), self._demolitions, _gate_rings(snapshot))


def _pages(snapshot: Snapshot) -> int:
    """How many paragraphs the explanation of ``snapshot``'s scenario has."""
    if snapshot.scenario is None:
        return 0
    return sum(1 for line in snapshot.scenario.scenario.explanation.splitlines() if line.strip())


def _looked_at(snapshot: Snapshot) -> np.ndarray | None:
    """What ball cam looks at: the ball, and nothing else. A scenario without a ball is seen
    on car cam, its gates too: a camera that swings from each gate to the next as the car
    passes them throws the picture about."""
    status = snapshot.scenario
    if status is not None and status.scenario.ball is None:
        return None
    return snapshot.ball_in_play


def _gate_rings(snapshot: Snapshot) -> tuple[GateRing, ...]:
    """The gates of a scenario that are still to pass."""
    status = snapshot.scenario
    if status is None:
        return ()
    return tuple(GateRing(gate.position, gate.radius, gate.normal, place == status.gates_passed)
                 for place, gate in enumerate(status.scenario.gates)
                 if place >= status.gates_passed)
