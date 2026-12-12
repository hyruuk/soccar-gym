"""Frames of a soccar match, drawn offscreen with OpenGL through moderngl.

The arena drawn is the one the physics uses: its collision meshes, plus the floor and the side
walls, which RocketSim adds as planes. One light shades every face, in team colors: blue's half
and goal at negative y, orange's at positive y. The arena's curves are shaded smooth, its
colors run smoothly from one team's to the other's and from the walls into the ceiling, and the
field's markings and the seams of the walls are drawn by the pixel, so they stay sharp at any
distance. The camera does pass behind a wall, above the ceiling or behind a goal: a surface
seen from behind is drawn as glass with a grid on it, clearer near the camera, so that the
field shows through it and a car on it still has a wall to stand on. Nothing is drawn outside
the arena: the floor, the ceiling and the side walls end where the meshes meet them. A
demolished car bursts into its parts (:class:`Demolition`). A frame depends on
its :class:`Scene` alone, and is read back whole, once OpenGL has finished it, before
:meth:`Renderer.draw` returns.
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import moderngl
import numpy as np

from .arena_geometry import SoccarArenaDimensions, TriangleMesh, arena_planes
from .camera import Camera
from .match import CarBody, Team

T = TypeVar("T")

#: Samples per pixel for anti-aliasing.
SAMPLES = 4
NEAR, FAR = 10.0, 30000.0
BACKGROUND = (0.03, 0.04, 0.08)
LIGHT_DIRECTION = (0.25, -0.35, 0.9)

GRASS = ((0.17, 0.40, 0.19), (0.15, 0.36, 0.17))
FIELD_LINE = (0.85, 0.88, 0.85)
WALL = {Team.BLUE: (0.17, 0.27, 0.52), Team.ORANGE: (0.55, 0.31, 0.15)}
GOAL = {Team.BLUE: (0.20, 0.42, 0.95), Team.ORANGE: (1.00, 0.52, 0.14)}
CEILING = (0.21, 0.23, 0.33)
#: What the arena fades toward with distance.
HAZE = (0.07, 0.09, 0.15)
CAR = {Team.BLUE: (0.10, 0.38, 0.95), Team.ORANGE: (1.00, 0.48, 0.08)}
CAR_WINDOWS = (0.05, 0.06, 0.08)
TIRES = (0.04, 0.04, 0.04)
BALL = (0.86, 0.86, 0.83)
BALL_PANEL = (0.55, 0.57, 0.62)
SHADOW = (0.06, 0.15, 0.08)
FLAME = {Team.BLUE: (0.45, 0.78, 1.00), Team.ORANGE: (1.00, 0.58, 0.16)}
FLAME_CORE = (1.00, 0.97, 0.88)
STREAK = (0.80, 0.90, 1.00)
FIREBALL = ((1.00, 0.93, 0.72), (1.00, 0.50, 0.10))
SPARK = ((1.00, 0.90, 0.45), (1.00, 0.55, 0.15))
GOAL_FRAME = {Team.BLUE: (0.55, 0.75, 1.00), Team.ORANGE: (1.00, 0.75, 0.45)}
PAD_BASE = (0.10, 0.22, 0.12)
BOOST = {True: (1.00, 0.74, 0.12), False: (1.00, 0.86, 0.36)}
#: A scenario's gates: the one to pass next, and those after it.
GATE = {True: (1.00, 0.86, 0.22), False: (0.30, 0.52, 0.78)}
#: The radius of a gate's tube, as a share of the gate's own.
_GATE_TUBE = 0.045

_SIDE_WALL_X, _BACK_WALL_Y, _GOAL_BACK_Y, _CEILING_Z = 4096.0, 5120.0, 6000.0, 2048.0
_GOAL_HALF_WIDTH, _GOAL_HEIGHT, _GOAL_FRAME_SIZE = 896.0, 640.0, 60.0
_STRIP = 512.0
_BALL_RADIUS = 91.25
_WALL_TOP = 1536.0
#: The centre circle's radius, and the box in front of each goal: half its width, its depth.
_CENTRE_CIRCLE, _GOAL_BOX_HALF_WIDTH, _GOAL_BOX_DEPTH = 1000.0, 1400.0, 620.0
#: Edges that turn less than this are shaded smooth.
_CREASE_DEGREES = 40.0

#: How long a demolition shows, in seconds.
DEMOLITION_SECONDS = 1.5
_GRAVITY = 650.0
#: How fast a demolished car's parts slow down, per second.
_DRAG = 1.3
#: A part nearer the camera than this (uu) is not drawn.
_PART_TOO_NEAR = 160.0

#: What a shape is drawn as: lit by the light; the arena, lit, with its markings, seams and
#: haze; glowing, in its own color whatever the light; one flat color; a ball of fire, glowing
#: and thinning toward its rim; the arena from behind, see-through.
_LIT, _ARENA, _GLOWING, _FLAT, _FIREBALL, _BEHIND = range(6)
#: How opaque a surface seen from behind is, nearer the camera than the first distance (uu)
#: and further than the second: glass, clearer where the camera is nearest.
_BEHIND_NEAR, _BEHIND_FAR = (400.0, 0.12), (2500.0, 0.45)
#: The grid on that glass: the distance between its lines and half their width (uu), and how
#: opaque they are.
_BEHIND_GRID, _BEHIND_LINES = (128.0, 1.4), 0.4
#: The lines come in between these distances from the camera (uu).
_BEHIND_LINES_FROM = (120.0, 500.0)

_VERTEX_SHADER = """
#version 330
uniform mat4 view_projection;
uniform mat4 model;
in vec3 in_position;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_normal;
out vec3 v_color;
out vec3 v_world;
void main() {
    vec4 world = model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(model) * in_normal;
    v_color = in_color;
    gl_Position = view_projection * world;
}
"""
_FRAGMENT_SHADER = """
#version 330
uniform vec3 light_direction;
uniform vec3 eye;
uniform int kind;
uniform vec4 tint;
in vec3 v_normal;
in vec3 v_color;
in vec3 v_world;
out vec4 f_color;

const int ARENA = 1, GLOWING = 2, FLAT = 3, FIREBALL = 4, BEHIND = 5;
const vec2 BEHIND_NEAR = vec2(%(behind_near)s), BEHIND_FAR = vec2(%(behind_far)s);
const vec2 BEHIND_GRID = vec2(%(behind_grid)s);
const float BEHIND_LINES = %(behind_lines)s;
const vec2 BEHIND_LINES_FROM = vec2(%(behind_lines_from)s);
const float BACK_WALL_Y = %(back_wall_y)s, CEILING_Z = %(ceiling_z)s, WALL_TOP = %(wall_top)s;
const float GOAL_HALF_WIDTH = %(goal_half_width)s, CENTRE_CIRCLE = %(centre_circle)s;
const vec2 GOAL_BOX = vec2(%(goal_box_half_width)s, %(goal_box_depth)s);
const vec3 CEILING = vec3(%(ceiling)s), FIELD_LINE = vec3(%(field_line)s), HAZE = vec3(%(haze)s);

// How much of the pixel a line covers, this far from its middle: never less than a pixel
// wide, so that a line far away thins out instead of breaking up.
float stroke(float away, float half_width) {
    return clamp((half_width - away) / max(fwidth(away), 1e-4) + 0.5, 0.0, 1.0);
}

// Lines every `spacing` of a coordinate; where a pixel spans several, their average.
float lines(float coordinate, float spacing, float half_width) {
    float away = abs(fract(coordinate / spacing + 0.5) - 0.5) * spacing;
    float pixel = max(fwidth(coordinate), 1e-4);
    float sharp = clamp((half_width - away) / pixel + 0.5, 0.0, 1.0);
    return mix(sharp, 2.0 * half_width / spacing, smoothstep(0.15, 0.5, pixel / spacing));
}

// The field's markings: the halfway line, the centre circle, a box in front of each goal and
// the goal lines.
float markings(vec2 point) {
    const float half_width = 9.0;
    vec2 side = abs(point);
    float marked = stroke(side.y, half_width);
    marked = max(marked, stroke(abs(length(point) - CENTRE_CIRCLE), half_width));
    vec2 box = vec2(side.x - GOAL_BOX.x, abs(side.y - (BACK_WALL_Y - 0.5 * GOAL_BOX.y)) - 0.5 * GOAL_BOX.y);
    float outline = abs(length(max(box, 0.0)) + min(max(box.x, box.y), 0.0));
    marked = max(marked, stroke(outline, half_width) * step(side.y, BACK_WALL_Y - 1.0));
    marked = max(marked, stroke(abs(side.y - BACK_WALL_Y), half_width)
                         * step(side.x, GOAL_HALF_WIDTH));
    return marked;
}

void main() {
    vec3 normal = normalize(v_normal);
    vec3 color = v_color * tint.rgb;
    float opacity = tint.a;
    if (kind == FLAT) {
        f_color = tint;
        return;
    }
    if (kind == FIREBALL) {
        float facing = abs(dot(normal, normalize(eye - v_world)));
        f_color = vec4(color, opacity * facing * facing);
        return;
    }
    if (kind == GLOWING) {
        f_color = vec4(color, opacity);
        return;
    }
    // Every derivative is taken outside the branches below, where it is defined.
    float marked = markings(v_world.xy);
    vec3 along = 1.0 - normal * normal;
    float seams = max(lines(v_world.z, 512.0, 2.5) * along.z,
                      max(lines(v_world.x, 1024.0, 2.5) * along.x,
                          lines(v_world.y, 1024.0, 2.5) * along.y));
    float net = max(lines(v_world.z, 80.0, 1.6) * along.z,
                    max(lines(v_world.x, 80.0, 1.6) * along.x,
                        lines(v_world.y, 80.0, 1.6) * along.y));
    bool arena = kind == ARENA || kind == BEHIND;
    float grid = max(lines(v_world.z, BEHIND_GRID.x, BEHIND_GRID.y) * along.z,
                     max(lines(v_world.x, BEHIND_GRID.x, BEHIND_GRID.y) * along.x,
                         lines(v_world.y, BEHIND_GRID.x, BEHIND_GRID.y) * along.y));
    if (arena) {
        bool on_floor = v_world.z < 1.0 && normal.z > 0.9;
        bool in_goal = abs(v_world.y) > BACK_WALL_Y + 0.5;
        if (on_floor) {
            color = mix(color, FIELD_LINE, marked);
        } else if (in_goal) {
            color = mix(color, min(color * 1.25 + 0.05, 1.0), net);
        } else {
            color = mix(color, CEILING, smoothstep(WALL_TOP, CEILING_Z, v_world.z));
            color = mix(color, color * 1.22 + 0.025, seams);
        }
        if (kind == BEHIND) {
            // Seen from behind: glass, lit as from its other side, with a grid on it.
            normal = -normal;
            float away = distance(eye, v_world);
            float glass = mix(BEHIND_NEAR.y, BEHIND_FAR.y,
                              smoothstep(BEHIND_NEAR.x, BEHIND_FAR.x, away));
            // A line right before the camera would be a bar across the frame.
            float lined = max(grid, seams) * smoothstep(BEHIND_LINES_FROM.x,
                                                        BEHIND_LINES_FROM.y, away);
            color = mix(color, min(color * 1.5 + 0.1, 1.0), lined);
            opacity *= glass + (1.0 - glass) * BEHIND_LINES * lined;
        }
    }
    float light = 0.42 + 0.38 * max(dot(normal, light_direction), 0.0) + 0.2 * (0.5 + 0.5 * normal.z);
    color *= light;
    if (arena) {
        color = mix(color, HAZE, 0.55 * (1.0 - exp(-distance(eye, v_world) / 16000.0)));
    }
    f_color = vec4(color, opacity);
}
"""


def _fragment_shader() -> str:
    def numbers(values) -> str:
        return ", ".join(repr(float(value)) for value in values)

    return _FRAGMENT_SHADER % {
        "back_wall_y": _BACK_WALL_Y, "ceiling_z": _CEILING_Z, "wall_top": _WALL_TOP,
        "goal_half_width": _GOAL_HALF_WIDTH, "centre_circle": _CENTRE_CIRCLE,
        "goal_box_half_width": _GOAL_BOX_HALF_WIDTH, "goal_box_depth": _GOAL_BOX_DEPTH,
        "ceiling": numbers(CEILING), "field_line": numbers(FIELD_LINE), "haze": numbers(HAZE),
        "behind_near": numbers(_BEHIND_NEAR), "behind_far": numbers(_BEHIND_FAR),
        "behind_grid": numbers(_BEHIND_GRID), "behind_lines": _BEHIND_LINES,
        "behind_lines_from": numbers(_BEHIND_LINES_FROM)}


@dataclass(frozen=True)
class CarPose:
    """A car where the frame shows it.

    :ivar forward, right, up: its directions, as RocketSim gives them.
    :ivar visible: False while it is demolished.
    :ivar boosting: whether it is boosting, which shows as a flame behind it.
    :ivar supersonic: whether it is supersonic, which shows as streaks behind its back wheels.
    """

    team: Team
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    visible: bool = True
    boosting: bool = False
    body: CarBody = CarBody.OCTANE
    supersonic: bool = False


@dataclass(frozen=True)
class CarShape:
    """A body as it is drawn, in the car's own axes (x forward, y right, z up, the origin where
    RocketSim puts the car's), in uu.

    :ivar hitbox_size: the hitbox's length, width and height.
    :ivar hitbox_offset: the hitbox's centre.
    :ivar rest_z: how high the car's origin is when it rests on its wheels.
    :ivar front_wheels, back_wheels: where the pair is along the car, and a wheel's radius.
    """

    hitbox_size: tuple[float, float, float]
    hitbox_offset: tuple[float, float, float]
    rest_z: float
    front_wheels: tuple[float, float]
    back_wheels: tuple[float, float]


#: Each body's shape: RocketSim's hitbox and wheels, and the height RocketSim rests it at.
CAR_SHAPES = {
    CarBody.OCTANE: CarShape((120.51, 86.70, 38.66), (13.88, 0.0, 20.75), 17.03,
                             (51.25, 12.5), (-33.75, 15.0)),
    CarBody.DOMINUS: CarShape((130.43, 85.78, 33.80), (9.00, 0.0, 15.75), 17.08,
                              (50.30, 12.0), (-34.75, 13.5)),
    CarBody.PLANK: CarShape((131.32, 87.17, 31.89), (9.01, 0.0, 12.09), 18.67,
                            (49.97, 12.5), (-35.43, 17.0)),
    CarBody.BREAKOUT: CarShape((133.99, 83.02, 32.80), (12.50, 0.0, 11.75), 18.36,
                               (51.50, 13.5), (-35.75, 15.0)),
    CarBody.HYBRID: CarShape((129.52, 84.69, 36.66), (13.88, 0.0, 20.75), 17.03,
                             (51.25, 12.5), (-34.00, 15.0)),
    CarBody.MERC: CarShape((123.22, 79.21, 44.16), (11.38, 0.0, 21.50), 18.69,
                           (51.25, 15.0), (-33.75, 15.0)),
}


@dataclass(frozen=True)
class Demolition:
    """A car's demolition, ``seconds`` after it: a ball of fire where the car was, and the
    car's parts (its body in four, its cabin, its wheels, shards and sparks) thrown off it,
    turning, falling and shrinking away. It shows for :data:`DEMOLITION_SECONDS`.

    :ivar position, forward, right, up: the car as it was last seen whole.
    :ivar velocity: the car's velocity then, which its parts keep half of.
    :ivar seconds: how long ago the car was demolished.
    """

    team: Team
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    velocity: tuple[float, float, float]
    seconds: float
    body: CarBody = CarBody.OCTANE


@dataclass(frozen=True)
class GateRing:
    """A gate of a scenario, drawn as a glowing ring.

    :ivar position: its centre.
    :ivar radius: the radius of the disc a car has to pass through.
    :ivar normal: the unit vector the ring faces along.
    :ivar is_next: whether it is the gate to pass next, which is drawn brighter.
    """

    position: tuple[float, float, float]
    radius: float
    normal: tuple[float, float, float]
    is_next: bool = False


@dataclass(frozen=True)
class Scene:
    """Everything a frame shows.

    :ivar ball_position: the ball, or None while it is out of play.
    :ivar pads_active: each boost pad, in the renderer's order: whether it can be picked up.
    :ivar ball_axes: the ball's forward, right and up directions, which turn its panels.
    :ivar demolitions: the demolitions still showing.
    :ivar gates: a scenario's gates still to pass.
    """

    camera: Camera
    ball_position: tuple[float, float, float] | None
    cars: tuple[CarPose, ...]
    pads_active: tuple[bool, ...]
    ball_axes: tuple[tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                                         (0.0, 0.0, 1.0))
    demolitions: tuple[Demolition, ...] = ()
    gates: tuple[GateRing, ...] = ()


class Renderer:
    """Draws frames of one arena, at one size, offscreen.

    :param width: the frame's width, in pixels.
    :param height: the frame's height, in pixels.
    :param arena_meshes: the arena's collision meshes.
    :param pads: each boost pad's position (uu) and whether it is big, in RocketSim's order.
    :raises ValueError: a size is not a positive whole number.
    :raises RuntimeError: no OpenGL 3.3 context opens on this machine.

    Its OpenGL context lives on a thread of its own, where every OpenGL call it makes runs. A
    thread has one current context at a time, so drawing on the caller's thread would take it
    from whatever else draws there: on Linux, the EGL context made current while drawing leaves
    a window's own GLX context (an SDL renderer's, say) no longer current, and the window stops
    showing what it is given.
    """

    def __init__(self, width: int, height: int, arena_meshes: Sequence[TriangleMesh],
                 pads: Sequence[tuple[tuple[float, float, float], bool]]) -> None:
        for name, size in (("width", width), ("height", height)):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"{name} {size!r}: a frame's size is a positive whole number")
        self.width, self.height = width, height
        self._pads = tuple((np.array(position, float), big) for position, big in pads)
        self._gl_thread = ThreadPoolExecutor(1, thread_name_prefix="soccar-gym-opengl")
        try:
            self._on_gl_thread(self._open, arena_meshes)
        except BaseException:
            self._gl_thread.shutdown()
            raise
        # Every shape is drawn once now, so that whatever a driver does on a shape's first draw
        # is over before any frame is asked for.
        pose = ((0.0, 0.0, 17.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        cars = tuple(CarPose(team, *pose, boosting=True) for team in Team)
        self.draw(Scene(Camera((0.0, -1000.0, 300.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 110.0),
                        (0.0, 0.0, 200.0), cars, (True,) * len(self._pads),
                        demolitions=(Demolition(Team.BLUE, *pose, (0.0, 0.0, 0.0), 0.1),)))

    def draw(self, scene: Scene) -> np.ndarray:
        """The frame of ``scene``: ``(height, width, 3)`` RGB bytes, top row first.

        :raises ValueError: the scene's boost pads are not the renderer's.
        """
        if len(scene.pads_active) != len(self._pads):
            raise ValueError(f"the scene has {len(scene.pads_active)} boost pads, the arena "
                             f"{len(self._pads)}")
        return self._on_gl_thread(self._draw, scene)

    def close(self) -> None:
        """Free the OpenGL context and everything in it."""
        self._on_gl_thread(self._context.release)
        self._gl_thread.shutdown()

    def _on_gl_thread(self, function: Callable[..., T], *args: Any) -> T:
        """``function(*args)``, called on the renderer's OpenGL thread."""
        return self._gl_thread.submit(function, *args).result()

    def _open(self, arena_meshes: Sequence[TriangleMesh]) -> None:
        """Open the OpenGL context and load the arena and every shape into it."""
        width, height = self.width, self.height
        try:
            self._context = _standalone_context()
        except Exception as error:
            raise RuntimeError(f"no OpenGL 3.3 context opens to draw frames: {error}") from error
        context = self._context
        with context:
            self._program = context.program(vertex_shader=_VERTEX_SHADER,
                                            fragment_shader=_fragment_shader())
            self._drawn_as: tuple[int, tuple[float, ...]] | None = None
            self._arena = self._vertex_array(_arena_vertices(arena_meshes))
            self._goal_frames = self._vertex_array(_goal_frames())
            self._ball = self._vertex_array(_sphere(_BALL_RADIUS, BALL, 3, BALL_PANEL))
            self._ball_shadow = self._vertex_array(_cylinder(_BALL_RADIUS, 0.0, SHADOW))
            white = (1.0, 1.0, 1.0)
            self._unit_box = self._vertex_array(_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), white))
            self._unit_sphere = self._vertex_array(_sphere(1.0, white, 2))
            self._unit_ring = self._vertex_array(_ring(_GATE_TUBE, white))
            self._parts = {(team, body): _car_parts(CAR[team], CAR_SHAPES[body])
                           for team in Team for body in CarBody}
            self._cars = {(team, body): self._vertex_array(_car(CAR[team], CAR_SHAPES[body]))
                          for team in Team for body in CarBody}
            self._flames = {(team, body): self._vertex_array(_flame(FLAME[team], FLAME_CORE,
                                                                    CAR_SHAPES[body]))
                            for team in Team for body in CarBody}
            self._streaks = {body: self._vertex_array(_streaks(CAR_SHAPES[body]))
                             for body in CarBody}
            self._pad_bases = {big: self._vertex_array(_cylinder(radius, 3.0, PAD_BASE))
                               for big, radius in ((True, 130.0), (False, 75.0))}
            self._pad_boosts = {True: self._vertex_array(_sphere(45.0, BOOST[True], 2)),
                                False: self._vertex_array(_cylinder(42.0, 10.0, BOOST[False]))}
            self._framebuffer = context.framebuffer(
                color_attachments=[context.renderbuffer((width, height), 4, samples=SAMPLES)],
                depth_attachment=context.depth_renderbuffer((width, height), samples=SAMPLES))
            self._resolved = context.framebuffer(
                color_attachments=[context.renderbuffer((width, height), 4)])
            # Read while the context is current: outside it, the name comes back empty.
            self.gl_renderer = context.info["GL_RENDERER"]

    def _draw(self, scene: Scene) -> np.ndarray:
        context = self._context
        with context:
            self._framebuffer.use()
            context.clear(*BACKGROUND, 1.0, depth=1.0)
            context.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            # The view keeps the car's right on the screen's right, which mirrors Rocket
            # League's left-handed world: faces seen from the front wind clockwise.
            context.front_face = "cw"
            view_projection = (_projection(scene.camera, self.width / self.height)
                               @ _view(scene.camera))
            self._program["view_projection"].write(_matrix_bytes(view_projection))
            light = np.array(LIGHT_DIRECTION)
            self._program["light_direction"].value = tuple(light / np.linalg.norm(light))
            self._program["eye"].value = tuple(scene.camera.position)
            self._drawn_as = None
            self._render(self._arena, np.eye(4), _ARENA)
            self._render(self._goal_frames, np.eye(4))
            for (position, big), active in zip(self._pads, scene.pads_active, strict=True):
                self._render(self._pad_bases[big], _translation((position[0], position[1], 0.0)))
                if active:
                    self._render(self._pad_boosts[big], _translation(
                        position if big else (position[0], position[1], 0.0)))
            # Shadows fall straight down, onto the floor: just above it and its markings.
            if scene.ball_position is not None:
                x, y, _ = scene.ball_position
                self._render(self._ball_shadow, _translation((x, y, 1.6)))
                self._render(self._ball, _placement(scene.ball_position, *scene.ball_axes))
            for car in scene.cars:
                if car.visible:
                    model = _placement(car.position, car.forward, car.right, car.up)
                    self._render(self._cars[car.team, car.body], _FLOORED @ model, _FLAT,
                                 (*SHADOW, 1.0))
                    self._render(self._cars[car.team, car.body], model)
                    if car.boosting:
                        self._render(self._flames[car.team, car.body], model, _GLOWING)
            for demolition in scene.demolitions:
                self._draw_parts(demolition, np.array(scene.camera.position))
            for gate in scene.gates:
                model = _ring_placement(gate)
                self._render(self._unit_ring, _FLOORED @ model, _FLAT, (*SHADOW, 1.0))
                self._render(self._unit_ring, model, _GLOWING,
                             (*GATE[gate.is_next], 1.0))
            # The arena's surfaces that the camera is behind, over what shows through them.
            context.enable(moderngl.BLEND)
            context.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self._framebuffer.depth_mask = False
            context.cull_face = "front"
            self._render(self._arena, np.eye(4), _BEHIND)
            context.cull_face = "back"
            # What glows is added to the frame, behind whatever stands in front of it.
            context.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            for car in scene.cars:
                if car.visible and car.supersonic:
                    self._render(self._streaks[car.body], _placement(
                        car.position, car.forward, car.right, car.up), _GLOWING)
            for demolition in scene.demolitions:
                self._draw_fire(demolition)
            self._framebuffer.depth_mask = True
            context.disable(moderngl.BLEND)
            context.copy_framebuffer(self._resolved, self._framebuffer)
            context.finish()
            pixels = self._resolved.read(components=3, alignment=1)
        return np.frombuffer(pixels, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()

    def _draw_parts(self, demolition: Demolition, eye: np.ndarray) -> None:
        """The parts of a demolished car, where they have flown to, as seen from ``eye``."""
        seconds = demolition.seconds
        if not 0.0 <= seconds < DEMOLITION_SECONDS:
            return
        axes = np.column_stack([demolition.forward, demolition.right, demolition.up])
        position, velocity = np.array(demolition.position), np.array(demolition.velocity)
        travelled = (1.0 - math.exp(-_DRAG * seconds)) / _DRAG
        fallen = np.array([0.0, 0.0, -0.5 * _GRAVITY * seconds * seconds])
        for part in self._parts[demolition.team, demolition.body]:
            age = seconds / part.seconds
            if age >= 1.0:
                continue
            size = np.array(part.size) * (1.0 - _smoothstep(0.55, 1.0, age))
            thrown = 0.5 * velocity + axes @ (np.array(part.direction) * part.speed)
            place = position + axes @ np.array(part.offset) + thrown * travelled + fallen
            reach = 0.5 * float(size.min())
            place = np.clip(place, (-_SIDE_WALL_X + reach, -_GOAL_BACK_Y + reach, reach),
                            (_SIDE_WALL_X - reach, _GOAL_BACK_Y - reach, _CEILING_Z - reach))
            # A part right in front of the camera would fill the frame.
            if np.linalg.norm(place - eye) < _PART_TOO_NEAR:
                continue
            model = np.eye(4)
            model[:3, :3] = axes @ _turn(part.spin_axis, part.spin_rate * seconds) * size
            model[:3, 3] = place
            self._render(self._unit_box, model, _GLOWING if part.glows else _LIT,
                         (*part.color, 1.0))

    def _draw_fire(self, demolition: Demolition) -> None:
        """The ball of fire of a demolition: a bright core that goes out first, in a wider
        fire, both growing fast and then thinning away."""
        seconds = demolition.seconds
        centre = (np.array(demolition.position)
                  + 0.25 * np.array(demolition.velocity) * min(seconds, 0.3))
        for color, radius, grows, lasts in ((FIREBALL[1], 330.0, 0.30, 0.50),
                                            (FIREBALL[0], 210.0, 0.16, 0.30)):
            if not 0.0 <= seconds < lasts:
                continue
            grown = 1.0 - (1.0 - min(seconds / grows, 1.0)) ** 3
            model = _translation(centre)
            model[:3, :3] *= 45.0 + (radius - 45.0) * grown
            self._render(self._unit_sphere, model, _FIREBALL,
                         (*color, (1.0 - seconds / lasts) ** 1.5))

    def _vertex_array(self, vertices: np.ndarray) -> moderngl.VertexArray:
        buffer = self._context.buffer(vertices.astype("f4").tobytes())
        return self._context.vertex_array(
            self._program, [(buffer, "3f 3f 3f", "in_position", "in_normal", "in_color")])

    def _render(self, vertex_array: moderngl.VertexArray, model: np.ndarray, kind: int = _LIT,
                tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)) -> None:
        """Draw a shape placed by ``model``, as ``kind`` (:data:`_LIT` and the others); its
        colors are multiplied by ``tint``, whose last number is how opaque it is."""
        if self._drawn_as != (kind, tint):
            self._program["kind"].value = kind
            self._program["tint"].value = tint
            self._drawn_as = (kind, tint)
        self._program["model"].write(_matrix_bytes(model))
        vertex_array.render(moderngl.TRIANGLES)


def _standalone_context() -> moderngl.Context:
    """An OpenGL context without a window: EGL on Linux, which needs no display."""
    if sys.platform.startswith("linux"):
        return moderngl.create_standalone_context(require=330, backend="egl")
    return moderngl.create_standalone_context(require=330)


def _matrix_bytes(matrix: np.ndarray) -> bytes:
    """``matrix`` as OpenGL reads a ``mat4``: column by column."""
    return np.asarray(matrix, "f4").T.tobytes()


def _translation(position) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = position
    return matrix


def _placement(position, forward, right, up) -> np.ndarray:
    """From a body's own axes (x forward, y right, z up) to the world."""
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = forward, right, up
    matrix[:3, 3] = position
    return matrix


#: Flat on the floor, straight under where it was: what a shadow is drawn with.
_FLOORED = np.diag([1.0, 1.0, 0.0, 1.0])
_FLOORED[2, 3] = 1.7


def _turn(axis, angle: float) -> np.ndarray:
    """The rotation by ``angle`` (radians) about the unit vector ``axis``."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def _smoothstep(start: float, end: float, value: float) -> float:
    t = min(max((value - start) / (end - start), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _view(camera: Camera) -> np.ndarray:
    forward, up = np.array(camera.forward), np.array(camera.up)
    right = np.cross(up, forward)
    position = np.array(camera.position)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
    view[:3, 3] = -view[:3, :3] @ position
    return view


def _projection(camera: Camera, aspect: float) -> np.ndarray:
    """A perspective of ``camera``'s horizontal field of view."""
    half_width = math.tan(math.radians(camera.field_of_view) / 2)
    projection = np.zeros((4, 4))
    projection[0, 0] = 1 / half_width
    projection[1, 1] = aspect / half_width
    projection[2, 2] = (FAR + NEAR) / (NEAR - FAR)
    projection[2, 3] = 2 * FAR * NEAR / (NEAR - FAR)
    projection[3, 2] = -1.0
    return projection


def _flat(corners: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Triangles ``corners`` (n, 3, 3) as vertices of position, face normal and color;
    ``colors`` is one color, a color for each triangle, or one for each of its corners."""
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return np.concatenate([corners, np.repeat(normals[:, None], 3, axis=1),
                           _corner_colors(corners, colors)], axis=2).reshape(-1, 9)


def _smooth(corners: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """As :func:`_flat`, with normals that run smoothly over a curve: a corner's normal is the
    mean, weighted by area, of the faces around its point that turn less than
    :data:`_CREASE_DEGREES` from its own face, so that a sharp edge stays sharp."""
    areas = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facing = areas / np.linalg.norm(areas, axis=1, keepdims=True)
    count = 3 * len(corners)
    _, point = np.unique(np.round(corners.reshape(-1, 3), 3), axis=0, return_inverse=True)
    point = point.reshape(-1)
    order = np.argsort(point, kind="stable")
    _, starts, sizes = np.unique(point[order], return_index=True, return_counts=True)
    # Every pair of corners at the same point: each corner, with each corner around its point.
    around = sizes[point]
    first = np.repeat(np.arange(count), around)
    nth = np.arange(len(first)) - np.repeat(np.cumsum(around) - around, around)
    second = order[starts[point[first]] + nth]
    kept = (np.einsum("ij,ij->i", facing[first // 3], facing[second // 3])
            > math.cos(math.radians(_CREASE_DEGREES)))
    normals = np.zeros((count, 3))
    np.add.at(normals, first[kept], areas[second[kept] // 3])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return np.concatenate([corners.reshape(-1, 3), normals,
                           _corner_colors(corners, colors).reshape(-1, 3)], axis=1)


def _corner_colors(corners: np.ndarray, colors) -> np.ndarray:
    colors = np.asarray(colors, float)
    if colors.ndim == 2:
        colors = colors[:, None]
    return np.broadcast_to(colors, corners.shape)


def _quad_corners(corner, edge_a, edge_b) -> np.ndarray:
    """A parallelogram's two triangles, facing ``edge_a`` x ``edge_b``."""
    corner, edge_a, edge_b = (np.asarray(v, float) for v in (corner, edge_a, edge_b))
    return np.array([[corner, corner + edge_a, corner + edge_a + edge_b],
                     [corner, corner + edge_a + edge_b, corner + edge_b]])


def _quad(corner, edge_a, edge_b, color) -> np.ndarray:
    """A parallelogram, facing ``edge_a`` x ``edge_b``."""
    return _flat(_quad_corners(corner, edge_a, edge_b), color)


def _side_of(y: np.ndarray) -> np.ndarray:
    """How far toward orange's half: 0 at blue's end, 1 at orange's, smooth across the middle."""
    t = np.clip((np.asarray(y) + 1500.0) / 3000.0, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _wall_colors(corners: np.ndarray) -> np.ndarray:
    """A color for each corner of the walls' triangles ``corners`` (n, 3, 3): from blue's to
    orange's along the field, point by point, and a whole triangle inside a goal in the
    goal's. The ceiling's color comes with height, by the pixel."""
    side = _side_of(corners[..., 1])[..., None]
    colors = np.array(WALL[Team.BLUE]) * (1 - side) + np.array(WALL[Team.ORANGE]) * side
    middle_y = corners[..., 1].mean(axis=1)
    in_goal = np.abs(middle_y) > _BACK_WALL_Y + 1.0
    colors[in_goal] = np.where(middle_y[in_goal, None, None] > 0, GOAL[Team.ORANGE],
                               GOAL[Team.BLUE])
    return colors


def _arena_vertices(meshes: Sequence[TriangleMesh]) -> np.ndarray:
    """The arena: its meshes, and the flat surfaces they leave to RocketSim's planes, each cut
    to where the meshes meet it (:func:`~soccar_gym.arena_geometry.arena_planes`). The grass
    is mown in strips across the field."""
    curved = np.concatenate([mesh.vertices[mesh.triangles] for mesh in meshes])
    parts = [_smooth(curved, _wall_colors(curved))]
    flat = arena_planes()
    half_length, (low, high) = flat.side_wall_half_length, flat.side_wall_heights
    goal_end = _BACK_WALL_Y + flat.goal_floor_depth
    goal_floors = [np.array([(-flat.goal_floor_half_width, side * near),
                             (flat.goal_floor_half_width, side * near),
                             (flat.goal_floor_half_width, side * far),
                             (-flat.goal_floor_half_width, side * far)])
                   for side, (near, far) in ((1.0, (_BACK_WALL_Y, goal_end)),
                                             (-1.0, (goal_end, _BACK_WALL_Y)))]
    planes = []
    strips = np.arange(-12 * _STRIP, 12 * _STRIP, _STRIP)
    for index, y in enumerate(strips):
        for outline in (flat.floor, *goal_floors):
            mown = _fan(_between(outline, y, y + _STRIP), 0.0)
            if len(mown):
                parts.append(_flat(mown, GRASS[index % 2]))
        planes.append(_fan(_between(flat.ceiling, y, y + _STRIP), _CEILING_Z)[:, ::-1])
        start, end = max(y, -half_length), min(y + _STRIP, half_length)
        if start < end:
            for x, edges in ((_SIDE_WALL_X, ((0.0, 0.0, high - low), (0.0, end - start, 0.0))),
                             (-_SIDE_WALL_X, ((0.0, end - start, 0.0), (0.0, 0.0, high - low)))):
                planes.append(_quad_corners((x, start, low), *edges))
    planes = np.concatenate(planes)
    parts.append(_flat(planes, _wall_colors(planes)))
    return np.concatenate(parts)


def _between(outline: np.ndarray, low: float, high: float) -> np.ndarray:
    """The part of a convex ``outline`` (n, 2) whose y is from ``low`` to ``high``: an outline
    again, turning the same way, or no point at all."""
    for sign, limit in ((1.0, low), (-1.0, high)):
        kept = []
        for point, following in zip(outline, np.roll(outline, -1, axis=0), strict=True):
            here, there = sign * (point[1] - limit), sign * (following[1] - limit)
            if here >= 0:
                kept.append(point)
            if (here < 0) != (there < 0):
                kept.append(point + (following - point) * here / (here - there))
        outline = np.array(kept).reshape(-1, 2)
    return outline


def _fan(outline: np.ndarray, z: float) -> np.ndarray:
    """A convex ``outline`` (n, 2) at height ``z`` as triangles (n - 2, 3, 3), turning as it
    does; those with no area are left out."""
    if len(outline) < 3:
        return np.zeros((0, 3, 3))
    points = np.column_stack([outline, np.full(len(outline), z)])
    triangles = np.array([[points[0], points[k], points[k + 1]]
                          for k in range(1, len(points) - 1)])
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    return triangles[areas > 1e-6]


def _goal_frames() -> np.ndarray:
    """Each goal's posts and crossbar, painted on the back wall around the goal's mouth: a
    band on the wall's face, where the wall is, since nothing stands out of the wall there
    for a ball or a car to hit. The band follows the mouth's round top corners."""
    arena = SoccarArenaDimensions()
    post, top, band = arena.goal_mouth_half_width, arena.goal_mouth_height, _GOAL_FRAME_SIZE
    radius = arena.goal_rounding_radius + arena.goal_edge_bevel
    turn = np.linspace(0.0, math.pi / 2, 9)
    # In the wall's plane, as (x, z), for the post on the right: the band's quads, corner and
    # two edges, and the wall between the round corner and the band's inner corner.
    quads = [((post, 0.0), (band, 0.0), (0.0, top + band)),
             ((-post, top), (2 * post, 0.0), (0.0, band))]
    arc = np.stack([post - radius + radius * np.cos(turn), top - radius + radius * np.sin(turn)],
                   1)
    fans = [((post, top), tuple(arc[step]), tuple(arc[step + 1])) for step in range(len(turn) - 1)]
    parts = []
    for team, side in ((Team.BLUE, -1.0), (Team.ORANGE, 1.0)):
        y = side * (_BACK_WALL_Y - 2.0)             # Just off the wall's face, toward the field.

        def on_the_wall(point, mirror, y=y):
            return np.array([mirror * point[0], y, point[1]])

        def facing_the_field(triangle, side=side):
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            return triangle if normal[1] * side < 0 else triangle[::-1]

        triangles = []
        for mirror in (1.0, -1.0):
            for corner, edge_a, edge_b in quads[:1] if mirror < 0 else quads:
                corner, edge_a, edge_b = (np.array(v) for v in (corner, edge_a, edge_b))
                points = [corner, corner + edge_a, corner + edge_a + edge_b, corner + edge_b]
                points = [on_the_wall(point, mirror) for point in points]
                triangles += [np.array(points[:3]), np.array([points[0], points[2], points[3]])]
            triangles += [np.array([on_the_wall(point, mirror) for point in fan])
                          for fan in fans]
        parts.append(_flat(np.array([facing_the_field(triangle) for triangle in triangles]),
                           GOAL_FRAME[team]))
    return np.concatenate(parts)


def _box(center, size, color) -> np.ndarray:
    """A box, its faces outward."""
    center, half = np.asarray(center, float), np.asarray(size, float) / 2
    parts = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[axis] = sign
            a, b = np.zeros(3), np.zeros(3)
            a[(axis + 1) % 3], b[(axis + 2) % 3] = 2 * half[(axis + 1) % 3], 2 * half[(axis + 2) % 3]
            if sign < 0:
                a, b = b, a
            corner = center + normal * half - a / 2 - b / 2
            parts.append(_quad(corner, a, b, color))
    return np.concatenate(parts)


def _car_boxes(color, shape: CarShape, body_pieces: int = 1) -> list[tuple]:
    """A car of ``shape`` in its own axes, as boxes of centre, size and color. The body is the
    hitbox, reaching down over the wheels, which stand on the ground when the car rests; the
    cabin sits on its back half. The body comes whole, or in ``body_pieces`` along and across."""
    (length, width, height), (offset_x, _, offset_z) = shape.hitbox_size, shape.hitbox_offset
    top = offset_z + height / 2
    bottom = max(offset_z - height / 2 - 9.4, 4.0 - shape.rest_z)
    steps = (np.arange(body_pieces) + 0.5) / body_pieces - 0.5
    boxes = [((offset_x + along * length, across * width, (top + bottom) / 2),
              (length / body_pieces, width / body_pieces, top - bottom), color)
             for along in steps for across in steps]
    boxes.append(((offset_x - 0.18 * length, 0.0, top + 6.0),
                  (0.46 * length, width - 20.0, 12.0), CAR_WINDOWS))
    boxes += [((x, side * (width / 2 - 7.0), radius - shape.rest_z),
               (2 * radius, 16.0, 2 * radius), TIRES)
              for x, radius in (shape.front_wheels, shape.back_wheels) for side in (-1.0, 1.0)]
    return boxes


def _car(color, shape: CarShape) -> np.ndarray:
    """A car of ``shape`` in its own axes (:func:`_car_boxes`)."""
    return np.concatenate([_box(*box) for box in _car_boxes(color, shape)])


@dataclass(frozen=True)
class _Part:
    """A part a demolished car bursts into, in the car's own axes: a box of ``size`` that
    starts at ``offset``, is thrown along ``direction`` at ``speed`` (uu/s), turns about
    ``spin_axis`` at ``spin_rate`` (radians a second) and is gone after ``seconds``."""

    offset: tuple[float, float, float]
    size: tuple[float, float, float]
    color: tuple[float, float, float]
    glows: bool
    direction: tuple[float, float, float]
    speed: float
    spin_axis: tuple[float, float, float]
    spin_rate: float
    seconds: float


def _car_parts(color, shape: CarShape) -> tuple[_Part, ...]:
    """What a car of ``shape`` bursts into: the boxes it is drawn with, its body in four, each
    thrown away from the car's middle and up off its wheels; shards of its color; and sparks.
    How each flies is drawn from numbers that are the same on every machine."""
    raw = b"".join(hashlib.sha256(str(index).encode()).digest() for index in range(64))
    numbers = iter(np.frombuffer(raw, "<u4") / 2.0 ** 32)

    def between(low: float, high: float) -> float:
        return low + (high - low) * float(next(numbers))

    def unit(vector) -> tuple[float, float, float]:
        vector = np.asarray(vector, float)
        return tuple((vector / np.linalg.norm(vector)).tolist())

    def scattered(lift: float) -> tuple[float, float, float]:
        return unit([between(-1.0, 1.0), between(-1.0, 1.0), between(-1.0, 1.0) + lift])

    def spin() -> tuple[float, float, float]:
        return unit([between(-1.0, 1.0), between(-1.0, 1.0), between(-1.0, 1.0) + 1e-3])

    boxes = _car_boxes(color, shape, body_pieces=2)
    middle = np.array((shape.hitbox_offset[0], 0.0, shape.hitbox_offset[2]))
    half = np.array(shape.hitbox_size) / 2
    parts = []
    for centre, size, box_color in boxes:
        away = np.array(centre) - middle
        direction = unit(away / np.linalg.norm(away) + (0.0, 0.0, 0.9)
                         + np.array(scattered(0.0)) * 0.3)
        parts.append(_Part(centre, size, box_color, False, direction, between(380.0, 620.0),
                           spin(), between(5.0, 11.0), between(1.1, DEMOLITION_SECONDS)))
    darker = tuple(0.6 * channel for channel in color)
    for index in range(10):
        offset = tuple((middle + half * (between(-1, 1), between(-1, 1), between(-1, 1))).tolist())
        size = (between(9.0, 18.0), between(9.0, 18.0), between(5.0, 12.0))
        parts.append(_Part(offset, size, color if index % 2 else darker, False, scattered(0.8),
                           between(500.0, 950.0), spin(), between(8.0, 16.0),
                           between(0.8, 1.3)))
    for index in range(14):
        size = (between(5.0, 9.0),) * 3
        parts.append(_Part(tuple(middle.tolist()), size, SPARK[index % 2], True, scattered(0.5),
                           between(700.0, 1500.0), spin(), between(8.0, 16.0),
                           between(0.35, 0.8)))
    return tuple(parts)


def _flame(color, core, shape: CarShape, segments: int = 16) -> np.ndarray:
    """A boost flame in a car's own axes: a cone out of the back of the body, pointing back,
    of ``core``'s color at the car and ``color`` at its tip."""
    angles = np.linspace(0.0, 2 * math.pi, segments + 1)
    radius, length = 14.0, 95.0
    base_x = shape.hitbox_offset[0] - shape.hitbox_size[0] / 2
    centre_z = shape.hitbox_offset[2]
    ring = np.stack([np.full_like(angles, base_x), radius * np.cos(angles),
                     centre_z + radius * np.sin(angles)], 1)
    tip = np.array([base_x - length, 0.0, centre_z])
    corners = np.stack([np.repeat(tip[None], segments, 0), ring[:-1], ring[1:]], 1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) - (corners.mean(axis=1)[:, 0:1] * (1, 0, 0) + (0, 0, centre_z))
    inward = np.einsum("ij,ij->i", normals, outward) < 0
    corners[inward] = corners[inward][:, ::-1]
    colors = np.where(corners[..., 0:1] > base_x - 1.0, core, color)
    return _flat(corners, colors)


def _streaks(shape: CarShape) -> np.ndarray:
    """A supersonic car's streaks in the car's own axes: from each back wheel a long thin
    spike pointing back, bright at the wheel and fading to nothing at its tip (it is added to
    the frame, so black adds nothing)."""
    x, radius = shape.back_wheels
    z = radius - shape.rest_z
    half, length = 0.45 * radius, 340.0
    parts = []
    for y in (-(shape.hitbox_size[1] / 2 - 8.0), shape.hitbox_size[1] / 2 - 8.0):
        base = np.array([[x, y - half, z - half], [x, y + half, z - half],
                         [x, y + half, z + half], [x, y - half, z + half]])
        tip = np.array([x - length, y, z])
        corners = np.array([[tip, base[side], base[(side + 1) % 4]] for side in range(4)])
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        outward = corners.mean(axis=1) - (0.0, y, z)
        outward[:, 0] = 0.0
        inward = np.einsum("ij,ij->i", normals, outward) < 0
        corners[inward] = corners[inward][:, ::-1]
        colors = np.where(corners[..., 0:1] > x - 1.0, STREAK, (0.0, 0.0, 0.0))
        parts.append(_flat(corners, colors))
    return np.concatenate(parts)


def _ring(tube: float, color, segments: int = 48, sides: int = 8) -> np.ndarray:
    """A ring of radius 1 about the y axis, centred on the origin: a torus whose tube has the
    radius ``tube``."""
    around = np.linspace(0.0, 2 * math.pi, segments + 1)
    across = np.linspace(0.0, 2 * math.pi, sides + 1)
    reach = np.broadcast_to(1.0 + tube * np.cos(across), (len(around), len(across)))
    points = np.stack([reach * np.cos(around)[:, None],
                       np.broadcast_to(tube * np.sin(across), reach.shape),
                       reach * np.sin(around)[:, None]], axis=2)
    here, over = points[:-1, :-1], points[:-1, 1:]
    along, both = points[1:, :-1], points[1:, 1:]
    corners = np.concatenate([np.stack([here, over, both], 2).reshape(-1, 3, 3),
                              np.stack([here, both, along], 2).reshape(-1, 3, 3)])
    return _flat(corners, color)


def _ring_placement(gate: GateRing) -> np.ndarray:
    """From the unit ring to ``gate``: its size, facing and place."""
    normal = np.array(gate.normal, float)
    side = np.cross(normal, (0.0, 0.0, 1.0) if abs(normal[2]) < 0.99 else (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = side, normal, np.cross(side, normal)
    matrix[:3, :3] *= gate.radius
    matrix[:3, 3] = gate.position
    return matrix


def _cylinder(radius: float, height: float, color, segments: int = 24) -> np.ndarray:
    """An upright cylinder standing on the origin, with its top; of no height, a disc."""
    angles = np.linspace(0.0, 2 * math.pi, segments + 1)
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros_like(angles)], 1)
    top = ring + (0.0, 0.0, height)
    sides = [_quad(ring[i], ring[i + 1] - ring[i], top[i] - ring[i], color)
             for i in range(segments) if height > 0]
    centre = np.array([0.0, 0.0, height])
    caps = _flat(np.stack([np.repeat(centre[None], segments, 0), top[:-1], top[1:]], 1), color)
    return np.concatenate([*sides, caps])


def _sphere(radius: float, color, subdivisions: int, panel_color=None) -> np.ndarray:
    """A sphere centred on the origin, an icosahedron subdivided, its normals smooth; with
    ``panel_color``, every other face of the icosahedron takes that color."""
    t = (1 + 5 ** 0.5) / 2
    points = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
              (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    triangles = np.array([[points[i] for i in face] for face in faces], float)
    triangles /= np.linalg.norm(triangles, axis=2, keepdims=True)
    for _ in range(subdivisions):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        ab, bc, ca = (_unit(a + b), _unit(b + c), _unit(c + a))
        triangles = np.concatenate([np.stack(face, 1) for face in
                                    ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    normals = triangles.reshape(-1, 3)
    colors = np.tile(np.asarray(color, float), (len(triangles), 1))
    if panel_color is not None:
        # Each subdivision lists its triangles' children a whole round apart, so a
        # triangle's index modulo 20 is the icosahedron face it came from.
        colors[np.arange(len(triangles)) % 20 % 2 == 1] = panel_color
    colors = np.repeat(colors, 3, axis=0)
    return np.concatenate([normals * radius, normals, colors], axis=1)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
