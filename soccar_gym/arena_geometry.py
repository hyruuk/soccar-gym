"""The homemade soccar arena as one triangle mesh, and RocketSim's collision-mesh files.

RocketSim adds a soccar arena's floor, ceiling and two side walls itself, as planes. This mesh
is the rest: the curves from the floor up the walls and from the walls into the ceiling, the
corner and back walls with their goal mouths, and the two goals, round at the back. It holds
nothing from the game: it is built here from the arena's dimensions
(:class:`SoccarArenaDimensions`), which are Rocket League's published ones and, for the curves
and the goals, lengths measured on the community's reference meshes. Lengths here are Unreal
units (UU); a collision-mesh file holds Bullet units.

``python -m soccar_gym.arena_geometry FOLDER`` writes the homemade arena into ``FOLDER``:
its mesh file under ``soccar/``, and a manifest of the file's SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

#: Unreal units per Bullet unit: a collision-mesh file's lengths are UU divided by this.
UNREAL_UNITS_PER_BULLET_UNIT = 50.0
#: RocketSim refuses a file with more triangles or vertices than this.
MAXIMUM_TRIANGLES_OR_VERTICES = 1_000_000
#: The subfolder of a collision-mesh folder that RocketSim reads the soccar meshes from.
SOCCAR_FOLDER_NAME = "soccar"
#: The file in a collision-mesh folder that lists the SHA-256 of each of its mesh files.
MANIFEST_FILE_NAME = "manifest.json"
#: The homemade arena's one mesh file, under its soccar folder.
HOMEMADE_ARENA_FILE_NAME = "arena.cmf"
#: The collision-mesh folder of the homemade arena, shipped with this package.
HOMEMADE_ARENA_FOLDER = Path(__file__).resolve().parent / "collision_meshes" / "homemade"
#: Coordinates are rounded to this many decimals of a UU, so that equal points weld.
_WELD_DECIMALS = 6
#: How close (UU) two lengths must be to count as the same.
_TOLERANCE = 1e-6


@dataclass(frozen=True)
class SoccarArenaDimensions:
    """The shape of a soccar arena, in UU. The defaults are the homemade arena.

    :ivar corner_wall_line: ``|x| + |y|`` along the four corner walls.
    :ivar side_floor_curve_radius: the curve from the floor up a side wall or a corner wall.
    :ivar back_floor_curve_radius: the curve from the floor up a back wall, away from the goal.
    :ivar back_floor_curve_narrows_from_x: nearer the goal than this ``|x|``, the back wall's
        floor curve narrows...
    :ivar back_floor_curve_narrows_to_x: ...down to the goal's own rounding at this ``|x|``.
    :ivar wall_joint_radius: the radius, seen from above, that rounds off where two walls meet.
    :ivar goal_half_width: from the middle of a goal to the inside of a post.
    :ivar goal_height: from the floor to the underside of the crossbar.
    :ivar goal_edge_bevel: how much of the posts' and the crossbar's edge is cut off, along
        the back wall and into the goal, by one flat face.
    :ivar goal_rounding_radius: the rounding inside a goal, where its sides meet its floor, its
        roof and its back, and of the top corners of its mouth.
    :ivar goal_back_radius: the back of a goal is a curve of this radius from its floor to its
        roof, deepest at ``goal_back_y``...
    :ivar goal_back_center_z: ...around a line this high.
    :ivar goal_floor_flat_depth: a goal's floor is flat this far in, then rises to its back.
    :ivar goal_roof_flat_depth: a goal's roof is flat this far in, then slopes down to its back.
    :ivar longest_edge: no piece of a flat wall or of a goal is much longer than this.
    """

    side_wall_x: float = 4096.0
    back_wall_y: float = 5120.0
    corner_wall_line: float = 8064.0
    ceiling_z: float = 2048.0
    side_floor_curve_radius: float = 256.0
    back_floor_curve_radius: float = 160.0
    back_floor_curve_narrows_from_x: float = 1344.0
    back_floor_curve_narrows_to_x: float = 960.0
    ceiling_curve_radius: float = 512.0
    wall_joint_radius: float = 866.0
    goal_half_width: float = 896.0
    goal_height: float = 640.0
    goal_back_y: float = 6000.0
    goal_edge_bevel: float = 8.0
    goal_rounding_radius: float = 96.0
    goal_back_radius: float = 240.0
    goal_back_center_z: float = 256.0
    goal_floor_flat_depth: float = 234.7
    goal_roof_flat_depth: float = 224.0
    segments_per_quarter_circle: int = 16
    longest_edge: float = 256.0

    @property
    def goal_mouth_half_width(self) -> float:
        """From the middle of a goal to the outside of a post's bevel, on the back wall."""
        return self.goal_half_width + self.goal_edge_bevel

    @property
    def goal_mouth_height(self) -> float:
        """From the floor to the top of the crossbar's bevel, on the back wall."""
        return self.goal_height + self.goal_edge_bevel

    @property
    def goal_flat_half_width(self) -> float:
        """From the middle of a goal to where its floor and roof start to curve into a side."""
        return self.goal_half_width - self.goal_rounding_radius

    @property
    def goal_side_top(self) -> float:
        """How high a goal's side and its post stand upright, under the roof's rounding."""
        return self.goal_height - self.goal_rounding_radius

    @property
    def wall_top(self) -> float:
        """How high the walls stand upright, under the ceiling curve."""
        return self.ceiling_z - self.ceiling_curve_radius


@dataclass(frozen=True)
class TriangleMesh:
    """Vertices in UU, ``(n, 3)`` float64, and triangles as vertex indices, ``(m, 3)`` int32.

    A triangle is wound counter-clockwise seen from the side it faces.
    """

    vertices: np.ndarray
    triangles: np.ndarray


class _Span(Enum):
    """What lies between two neighbouring points of the footprint."""

    SIDE_WALL = "side wall"
    CORNER_WALL = "corner wall"
    BACK_WALL = "back wall"
    JOINT = "rounded joint of two walls"


class _Band(Enum):
    """What lies between two neighbouring points of a wall's cross-section."""

    FLOOR_CURVE = "floor curve"
    WALL = "wall"
    CEILING_CURVE = "ceiling curve"


@dataclass(frozen=True)
class _Footprint:
    """Points around the foot of the walls, counter-clockwise seen from above.

    :ivar points: ``(n, 2)`` positions on the floor.
    :ivar inward: ``(n, 2)`` unit normals pointing into the field.
    :ivar floor_curve_radii: ``(n,)`` the radius of the floor curve at each point.
    :ivar spans: what lies between point ``i`` and point ``i + 1``.
    """

    points: np.ndarray
    inward: np.ndarray
    floor_curve_radii: np.ndarray
    spans: tuple[_Span, ...]


@dataclass(frozen=True)
class _ProfilePoint:
    """A point of a wall's cross-section: how far in from the foot of the wall, how high, and
    the band from it to the next point (``None`` for the last point)."""

    inset: float
    height: float
    band: _Band | None


class _MeshBuilder:
    """Triangles added one at a time, their vertices welded, each wound to face a given way."""

    def __init__(self) -> None:
        self._index_of_vertex: dict[tuple[float, float, float], int] = {}
        self._vertices: list[tuple[float, float, float]] = []
        self._triangles: list[tuple[int, int, int]] = []

    def _vertex(self, point) -> int:
        key = tuple(float(c) for c in np.round(np.asarray(point, dtype=np.float64),
                                                _WELD_DECIMALS))
        index = self._index_of_vertex.get(key)
        if index is None:
            index = len(self._vertices)
            self._index_of_vertex[key] = index
            self._vertices.append(key)
        return index

    def add_triangle(self, a, b, c, facing) -> None:
        """Add the triangle ``a b c``, wound so that its normal points along ``facing``."""
        a, b, c = (np.asarray(p, dtype=np.float64) for p in (a, b, c))
        if np.dot(np.cross(b - a, c - a), facing) < 0:
            b, c = c, b
        self._triangles.append((self._vertex(a), self._vertex(b), self._vertex(c)))

    def add_quad(self, a, b, c, d, facing) -> None:
        """Add the quad ``a b c d`` (corners in order around it) as two triangles."""
        self.add_triangle(a, b, c, facing)
        self.add_triangle(a, c, d, facing)

    def add_grid(self, points: np.ndarray, facing: np.ndarray) -> None:
        """Add the surface through ``points``, ``(rows, columns, 3)``, a quad between each four
        neighbours, each facing its own ``facing``, ``(rows - 1, columns - 1, 3)``."""
        for i in range(points.shape[0] - 1):
            for j in range(points.shape[1] - 1):
                self.add_quad(points[i, j], points[i + 1, j], points[i + 1, j + 1],
                              points[i, j + 1], facing[i, j])

    def add_strip(self, lower: np.ndarray, upper: np.ndarray, facing) -> None:
        """Add the surface between two rows of points that run the same way, ``(n, 3)`` and
        ``(m, 3)``, as triangles; ``facing(middle)`` is the way the one around ``middle``
        faces."""
        i = j = 0
        while i < len(lower) - 1 or j < len(upper) - 1:
            steps_lower = j == len(upper) - 1 or (
                i < len(lower) - 1
                and (i + 1) * (len(upper) - 1) <= (j + 1) * (len(lower) - 1))
            if steps_lower:
                corners = (lower[i], lower[i + 1], upper[j])
                i += 1
            else:
                corners = (lower[i], upper[j + 1], upper[j])
                j += 1
            self.add_triangle(*corners, facing(np.mean(corners, axis=0)))

    def mesh(self) -> TriangleMesh:
        return TriangleMesh(np.array(self._vertices, dtype=np.float64),
                            np.array(self._triangles, dtype=np.int32))


def build_homemade_soccar_arena(
        dimensions: SoccarArenaDimensions = SoccarArenaDimensions()) -> TriangleMesh:
    """The homemade soccar arena: everything RocketSim's own planes leave out.

    :param dimensions: the arena's shape.
    :return: one mesh, every triangle facing the playable volume.
    :raises ValueError: the dimensions do not fit together.
    """
    _check(dimensions)
    footprint = _footprint(dimensions)
    builder = _MeshBuilder()
    _add_walls_and_curves(builder, footprint, dimensions)
    for side in (1.0, -1.0):
        _add_goal(builder, footprint, dimensions, side)
    return builder.mesh()


@dataclass(frozen=True)
class ArenaPlanes:
    """The flat surfaces the arena's mesh leaves to RocketSim's own planes, each cut to where
    the mesh meets it: nothing of them lies outside the arena.

    :ivar floor: ``(n, 2)`` the foot of the walls, counter-clockwise seen from above.
    :ivar ceiling: ``(n, 2)`` where the ceiling curves end, counter-clockwise seen from above.
    :ivar side_wall_half_length: a side wall is flat this far, along y, from the halfway line.
    :ivar side_wall_heights: a side wall is flat from the top of its floor curve to the foot
        of its ceiling curve.
    :ivar goal_floor_half_width: a goal's floor is flat this far from the goal's middle...
    :ivar goal_floor_depth: ...and this far behind the back wall's face.
    """

    floor: np.ndarray
    ceiling: np.ndarray
    side_wall_half_length: float
    side_wall_heights: tuple[float, float]
    goal_floor_half_width: float
    goal_floor_depth: float


def arena_planes(dimensions: SoccarArenaDimensions = SoccarArenaDimensions()) -> ArenaPlanes:
    """The flat surfaces that :func:`build_homemade_soccar_arena` leaves out, for whoever
    draws the arena."""
    _check(dimensions)
    footprint = _footprint(dimensions)
    joint = dimensions.wall_joint_radius * math.tan(math.pi / 8)
    return ArenaPlanes(
        floor=footprint.points.copy(),
        ceiling=footprint.points + dimensions.ceiling_curve_radius * footprint.inward,
        side_wall_half_length=dimensions.corner_wall_line - dimensions.side_wall_x - joint,
        side_wall_heights=(dimensions.side_floor_curve_radius, dimensions.wall_top),
        goal_floor_half_width=dimensions.goal_flat_half_width,
        goal_floor_depth=dimensions.goal_floor_flat_depth)


def _check(dimensions: SoccarArenaDimensions) -> None:
    d = dimensions
    if not (0 < d.goal_edge_bevel and 0 < d.goal_rounding_radius < d.goal_back_radius
            and d.goal_rounding_radius < min(d.goal_half_width, d.goal_height / 2)):
        raise ValueError("the goal's roundings must fit inside it")
    if not (d.goal_back_center_z - d.goal_back_radius >= 0
            and d.goal_back_center_z + d.goal_back_radius < d.goal_height
            and d.goal_edge_bevel < min(d.goal_floor_flat_depth, d.goal_roof_flat_depth)
            and max(d.goal_floor_flat_depth, d.goal_roof_flat_depth)
            < d.goal_back_y - d.back_wall_y - d.goal_back_radius):
        raise ValueError("the curve at the back of the goal must fit between its floor and roof")
    if not (d.goal_mouth_half_width <= d.back_floor_curve_narrows_to_x
            < d.back_floor_curve_narrows_from_x
            < d.corner_wall_line - d.back_wall_y - d.wall_joint_radius):
        raise ValueError("the back wall's floor curve must narrow between the goal and the "
                         "corner")
    if not (d.goal_rounding_radius <= d.back_floor_curve_radius <= d.side_floor_curve_radius
            < d.goal_side_top and d.goal_mouth_height < d.wall_top):
        raise ValueError("the goal's mouth must be on the upright part of the back wall")


def _subdivided(breakpoints: list[float], longest: float) -> list[float]:
    """``breakpoints`` (in order, either way) with points added so no piece exceeds ``longest``."""
    values = [breakpoints[0]]
    for a, b in zip(breakpoints, breakpoints[1:]):
        pieces = max(1, math.ceil(abs(b - a) / longest - _TOLERANCE))
        values += [a + (b - a) * i / pieces for i in range(1, pieces)] + [b]
    return values


def _quarter_angles(dimensions: SoccarArenaDimensions) -> np.ndarray:
    """The angles (radians) of a quarter circle's points, from 0 to a right angle."""
    return np.linspace(0.0, math.pi / 2, dimensions.segments_per_quarter_circle + 1)


def _left_normal(direction: np.ndarray) -> np.ndarray:
    """The unit normal on the left of ``direction``: inward, going counter-clockwise."""
    return np.array([-direction[1], direction[0]])


def _turn(incoming: np.ndarray, outgoing: np.ndarray) -> float:
    """The angle (radians) the walls turn through at a corner."""
    return math.acos(float(np.clip(np.dot(incoming, outgoing), -1.0, 1.0)))


def _back_floor_curve_radius(x: float, dimensions: SoccarArenaDimensions) -> float:
    """The radius of a back wall's floor curve at ``x``: the goal's rounding beside the goal,
    widening smoothly to the back wall's own away from it."""
    near, far = dimensions.back_floor_curve_narrows_to_x, dimensions.back_floor_curve_narrows_from_x
    t = float(np.clip((abs(x) - near) / (far - near), 0.0, 1.0))
    return (dimensions.goal_rounding_radius + (dimensions.back_floor_curve_radius
                                               - dimensions.goal_rounding_radius)
            * t * t * (3 - 2 * t))


def _footprint(dimensions: SoccarArenaDimensions) -> _Footprint:
    """The foot of the walls: an octagon with its eight joints rounded off."""
    x_side, y_back = dimensions.side_wall_x, dimensions.back_wall_y
    y_side_end = dimensions.corner_wall_line - x_side
    x_back_end = dimensions.corner_wall_line - y_back
    corners = np.array([(x_side, -y_side_end), (x_side, y_side_end), (x_back_end, y_back),
                        (-x_back_end, y_back), (-x_side, y_side_end), (-x_side, -y_side_end),
                        (-x_back_end, -y_back), (x_back_end, -y_back)])
    walls = (_Span.SIDE_WALL, _Span.CORNER_WALL, _Span.BACK_WALL, _Span.CORNER_WALL) * 2
    floor_radius = {_Span.SIDE_WALL: dimensions.side_floor_curve_radius,
                    _Span.CORNER_WALL: dimensions.side_floor_curve_radius,
                    _Span.BACK_WALL: dimensions.back_floor_curve_radius}
    directions = np.roll(corners, -1, axis=0) - corners
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radius = dimensions.wall_joint_radius
    tangents = [radius * math.tan(_turn(directions[k - 1], directions[k]) / 2) for k in range(8)]
    points, inward, radii, spans = [], [], [], []
    for k, wall in enumerate(walls):
        joint_points, joint_inward = _rounded_joint(
            corners[k], directions[k - 1], directions[k], tangents[k], dimensions)
        points += joint_points
        inward += joint_inward
        # Through a joint, the floor curve goes from one wall's radius to the next wall's.
        radii += np.linspace(floor_radius[walls[k - 1]], floor_radius[wall],
                             len(joint_points), endpoint=False).tolist()
        spans += [_Span.JOINT] * len(joint_points)
        run_points = _straight_run(corners[k] + tangents[k] * directions[k],
                                   corners[(k + 1) % 8] - tangents[(k + 1) % 8] * directions[k],
                                   wall, dimensions)
        points += run_points
        inward += [_left_normal(directions[k])] * len(run_points)
        radii += [_back_floor_curve_radius(point[0], dimensions) if wall is _Span.BACK_WALL
                  else floor_radius[wall] for point in run_points]
        spans += [wall] * len(run_points)
    return _Footprint(np.array(points), np.array(inward), np.array(radii), tuple(spans))


def _rounded_joint(corner: np.ndarray, incoming: np.ndarray, outgoing: np.ndarray,
                   tangent: float, dimensions: SoccarArenaDimensions) -> tuple[list, list]:
    """The arc that rounds ``corner`` off, without its last point (the next wall's first)."""
    radius = dimensions.wall_joint_radius
    start = corner - tangent * incoming
    center = start + radius * _left_normal(incoming)
    turn = _turn(incoming, outgoing)
    first_angle = math.atan2(start[1] - center[1], start[0] - center[0])
    segments = max(2, math.ceil(dimensions.segments_per_quarter_circle * turn / (math.pi / 2)))
    points, inward = [start], [_left_normal(incoming)]
    for j in range(1, segments):
        radial = np.array([math.cos(first_angle + turn * j / segments),
                           math.sin(first_angle + turn * j / segments)])
        points.append(center + radius * radial)
        inward.append(-radial)
    return points, inward


def _goal_mouth_xs(dimensions: SoccarArenaDimensions) -> list[float]:
    """The ``x`` of the back wall's points across a goal's mouth, from post to post: the
    outside of each post's bevel, and each end of the crossbar's straight part."""
    post, flat = dimensions.goal_mouth_half_width, dimensions.goal_flat_half_width
    return [-post, *_subdivided([-flat, flat], dimensions.longest_edge), post]


def _straight_run(start: np.ndarray, end: np.ndarray, wall: _Span,
                  dimensions: SoccarArenaDimensions) -> list:
    """Points along a wall from ``start`` towards ``end``, without ``end`` itself.

    A back wall gets the points of its goal's mouth, and closer points where its floor curve
    narrows toward the goal.
    """
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    if wall is not _Span.BACK_WALL:
        distances = _subdivided([0.0, length], dimensions.longest_edge)[:-1]
        return [start + s * direction for s in distances]
    narrowing = _subdivided([dimensions.back_floor_curve_narrows_to_x,
                             dimensions.back_floor_curve_narrows_from_x],
                            dimensions.longest_edge / 4)
    mouth = _goal_mouth_xs(dimensions)
    towards_positive_x = direction[0] > 0
    xs = [-x for x in reversed(narrowing)] + mouth + narrowing
    if not towards_positive_x:
        xs.reverse()
    xs = _subdivided([float(start[0]), xs[0]], dimensions.longest_edge)[:-1] + xs
    xs += _subdivided([xs[-1], float(end[0])], dimensions.longest_edge)[1:-1]
    return [np.array([x, start[1]]) for x in xs]


def _profile(floor_curve_radius: float, dimensions: SoccarArenaDimensions) -> list[_ProfilePoint]:
    """A wall's cross-section from the floor to the ceiling: a floor curve of
    ``floor_curve_radius``, the wall, the ceiling curve. Every wall's has as many points."""
    ceiling_radius, wall_top = dimensions.ceiling_curve_radius, dimensions.wall_top
    angles = _quarter_angles(dimensions)[:-1]
    points = [_ProfilePoint(floor_curve_radius * (1 - math.sin(angle)),
                            floor_curve_radius * (1 - math.cos(angle)), _Band.FLOOR_CURVE)
              for angle in angles]
    heights = _subdivided([dimensions.side_floor_curve_radius, dimensions.goal_side_top,
                           dimensions.goal_mouth_height, wall_top], dimensions.longest_edge)
    points += [_ProfilePoint(0.0, z, _Band.WALL) for z in [floor_curve_radius, *heights[1:-1]]]
    points += [_ProfilePoint(ceiling_radius * (1 - math.cos(angle)),
                             wall_top + ceiling_radius * math.sin(angle), _Band.CEILING_CURVE)
               for angle in angles]
    points.append(_ProfilePoint(ceiling_radius, dimensions.ceiling_z, None))
    return points


def _wall_point(footprint: _Footprint, station: int, point: _ProfilePoint) -> np.ndarray:
    """Where the profile ``point`` is above footprint point ``station``."""
    x, y = footprint.points[station] + point.inset * footprint.inward[station]
    return np.array([x, y, point.height])


def _band_facing(lower: _ProfilePoint, upper: _ProfilePoint, inward: np.ndarray,
                 floor_curve_radius: float, dimensions: SoccarArenaDimensions) -> np.ndarray:
    """Which way a band of the profile faces: into the field, towards its curve's centre."""
    inset, height = (lower.inset + upper.inset) / 2, (lower.height + upper.height) / 2
    if lower.band is _Band.FLOOR_CURVE:
        return np.array([*(inward * (floor_curve_radius - inset)), floor_curve_radius - height])
    if lower.band is _Band.CEILING_CURVE:
        radius = dimensions.ceiling_curve_radius
        return np.array([*(inward * (radius - inset)), dimensions.wall_top - height])
    return np.array([*inward, 0.0])


def _add_walls_and_curves(builder: _MeshBuilder, footprint: _Footprint,
                          dimensions: SoccarArenaDimensions) -> None:
    """Each wall's profile swept around the footprint, less the side walls' planes and the goal
    mouths: under the crossbar, between the posts, and inside the round top corners."""
    count = len(footprint.points)
    post, flat = dimensions.goal_mouth_half_width, dimensions.goal_flat_half_width
    side_top, mouth_top = dimensions.goal_side_top, dimensions.goal_mouth_height
    profiles = [_profile(radius, dimensions) for radius in footprint.floor_curve_radii]
    for station in range(count):
        following = (station + 1) % count
        inward = footprint.inward[station] + footprint.inward[following]
        inward /= np.linalg.norm(inward)
        radius = (footprint.floor_curve_radii[station]
                  + footprint.floor_curve_radii[following]) / 2
        farthest_x = max(abs(footprint.points[station][0]), abs(footprint.points[following][0]))
        is_back_wall = footprint.spans[station] is _Span.BACK_WALL
        is_under_crossbar = is_back_wall and farthest_x <= flat + _TOLERANCE
        is_top_corner = (is_back_wall and not is_under_crossbar
                         and farthest_x <= post + _TOLERANCE)
        bands = zip(profiles[station][:-1], profiles[station][1:],
                    profiles[following][:-1], profiles[following][1:], strict=True)
        for lower, upper, following_lower, following_upper in bands:
            if footprint.spans[station] is _Span.SIDE_WALL and lower.band is _Band.WALL:
                continue
            if is_under_crossbar and upper.height <= mouth_top + _TOLERANCE:
                continue
            if is_top_corner and upper.height <= side_top + _TOLERANCE:
                continue
            if is_top_corner and upper.height <= mouth_top + _TOLERANCE:
                _add_top_corner(builder, footprint.points[station][1],
                                math.copysign(1.0, footprint.points[station][0]),
                                np.array([*inward, 0.0]), dimensions)
                continue
            builder.add_quad(_wall_point(footprint, station, lower),
                             _wall_point(footprint, following, following_lower),
                             _wall_point(footprint, following, following_upper),
                             _wall_point(footprint, station, upper),
                             _band_facing(lower, upper, inward, radius, dimensions))


def _add_top_corner(builder: _MeshBuilder, wall_y: float, x_side: float, facing: np.ndarray,
                    dimensions: SoccarArenaDimensions) -> None:
    """The piece of back wall outside a round top corner of a goal's mouth: between the corner's
    arc, the line up from the post and the line out from the crossbar."""
    radius = dimensions.goal_rounding_radius + dimensions.goal_edge_bevel
    outer = [x_side * dimensions.goal_mouth_half_width, wall_y, dimensions.goal_mouth_height]
    arc = [[x_side * (dimensions.goal_flat_half_width + radius * math.sin(angle)), wall_y,
            dimensions.goal_side_top + radius * math.cos(angle)]
           for angle in _quarter_angles(dimensions)]
    for a, b in zip(arc, arc[1:]):
        builder.add_triangle(outer, a, b, facing)


def _goal_profile(dimensions: SoccarArenaDimensions) -> tuple[np.ndarray, np.ndarray]:
    """A goal's cross-section along its depth, from the foot of its mouth along the floor, up
    the curve at its back and along the roof to the crossbar.

    :return: its points, ``(n, 2)``: how deep behind the back wall's face, and how high; and
        for each point the offset, ``(n, 2)``, that moves it one UU into the goal when the
        whole cross-section shrinks by one UU.
    """
    d = dimensions
    depth = d.goal_back_y - d.back_wall_y
    center = np.array([depth - d.goal_back_radius, d.goal_back_center_z])
    roof_end = np.array([d.goal_roof_flat_depth, d.goal_height])
    # The roof's slope leaves the back's curve where it is tangent to it.
    to_center = center - roof_end
    distance = float(np.linalg.norm(to_center))
    top_angle = (math.atan2(to_center[1], to_center[0])
                 + math.asin(d.goal_back_radius / distance) + math.pi / 2)
    quarter = d.segments_per_quarter_circle
    upper = max(1, math.ceil(quarter * top_angle / (math.pi / 2)))
    angles = [*np.linspace(-math.pi / 2, 0.0, quarter + 1),
              *np.linspace(0.0, top_angle, upper + 1)[1:]]
    arc = [center + d.goal_back_radius * np.array([math.cos(a), math.sin(a)]) for a in angles]

    def run(start, end) -> list[np.ndarray]:
        pieces = max(1, math.ceil(float(np.linalg.norm(end - start)) / d.longest_edge
                                  - _TOLERANCE))
        return [start + (end - start) * i / pieces for i in range(pieces)]

    floor_start = np.array([d.goal_edge_bevel, 0.0])
    floor_rise = np.array([d.goal_floor_flat_depth, 0.0])
    roof_start = np.array([d.goal_edge_bevel, d.goal_height])
    points = np.array([*run(floor_start, floor_rise), *run(floor_rise, arc[0]), *arc[:-1],
                       *run(arc[-1], roof_end), *run(roof_end, roof_start), roof_start])
    directions = np.diff(points, axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    normals = np.stack([-directions[:, 1], directions[:, 0]], axis=1)
    before, after = np.vstack([normals[:1], normals]), np.vstack([normals, normals[-1:]])
    offsets = (before + after) / (1 + np.einsum("ij,ij->i", before, after))[:, None]
    return points, offsets


def _add_goal(builder: _MeshBuilder, footprint: _Footprint, dimensions: SoccarArenaDimensions,
              side: float) -> None:
    """The goal behind the back wall at ``side * back_wall_y``.

    Its floor, back and roof are one cross-section (:func:`_goal_profile`) carried across its
    width; toward each side that cross-section shrinks around a quarter circle into the flat
    side wall, which rounds every inside corner. The posts' and the crossbar's edge is cut off
    by one flat face, and the back wall's floor curve turns around the foot of each post into
    the goal.
    """
    d = dimensions
    rounding, bevel = d.goal_rounding_radius, d.goal_edge_bevel
    flat, half_width = d.goal_flat_half_width, d.goal_half_width
    mouth_y = side * d.back_wall_y
    angles = _quarter_angles(d)
    sines, cosines = np.sin(angles), np.cos(angles)
    profile, offsets = _goal_profile(d)

    def world(x, depth, z) -> np.ndarray:
        """Points ``x`` across, ``depth`` behind the back wall's face and ``z`` high."""
        x, depth, z = np.broadcast_arrays(x, depth, z)
        return np.stack([x, mouth_y + side * depth, z], axis=-1).astype(np.float64)

    def middles(grid: np.ndarray) -> np.ndarray:
        """The middle of each quad of ``grid``."""
        return (grid[:-1, :-1] + grid[1:, :-1] + grid[1:, 1:] + grid[:-1, 1:]) / 4

    inside = world(0.0, (d.goal_back_y - d.back_wall_y) / 2, d.goal_height / 2)

    # Floor, back and roof, across the flat part of the width. The floor's flat part is
    # RocketSim's own floor plane.
    xs = np.array([x for x in _goal_mouth_xs(d) if abs(x) <= flat + _TOLERANCE])
    rises = np.flatnonzero((profile[:-1, 1] > 0) | (profile[1:, 1] > 0))
    middle = world(xs[:, None], profile[None, rises[0]:, 0], profile[None, rises[0]:, 1])
    builder.add_grid(middle, inside - middles(middle))

    for x_side in (1.0, -1.0):
        # The cross-section shrinking around a quarter circle, from the flat part to the side.
        shrunk = profile[:, None, :] + rounding * (1 - cosines)[None, :, None] * offsets[:, None]
        sweep = world(x_side * (flat + rounding * sines)[None, :], shrunk[..., 0], shrunk[..., 1])
        builder.add_grid(sweep, inside - middles(sweep))

        # The flat side wall, inside the shrunk cross-section, from its mouth edge inward.
        post_heights = [p.height for p in _profile(rounding, d)
                        if p.band is _Band.WALL and p.height <= d.goal_side_top + _TOLERANCE]
        mouth_edge = [world(x_side * half_width, bevel, z) for z in reversed(post_heights[1:-1])]
        ring = np.array([*sweep[:, -1], *mouth_edge])
        toward_middle = np.array([-x_side, 0.0, 0.0])
        rings = math.ceil(float(np.ptp(ring, axis=0).max()) / 2 / d.longest_edge)
        center = (ring.min(axis=0) + ring.max(axis=0)) / 2
        outer = ring
        for k in range(1, rings):
            inner = center + (ring - center) * (1 - k / rings)
            for i in range(len(ring)):
                builder.add_quad(outer[i - 1], outer[i], inner[i], inner[i - 1], toward_middle)
            outer = inner
        for i in range(len(ring)):
            builder.add_triangle(center, outer[i - 1], outer[i], toward_middle)

        # The post's bevel, and under it the back wall's floor curve turning around the post's
        # foot: rings around the bevel's inner corner, of fewer pieces as they narrow, since a
        # ball deep in a finely rounded edge is pushed off it sideways.
        axis_x = x_side * d.goal_mouth_half_width
        rings = []
        for point in _profile(rounding, d):
            if point.band is _Band.CEILING_CURVE or point.height > d.goal_side_top + _TOLERANCE:
                break
            reach = bevel + point.inset
            pieces = min(d.segments_per_quarter_circle // 2,
                         2 ** math.ceil(math.log2(reach / bevel) - _TOLERANCE))
            turn = np.linspace(0.0, math.pi / 2, pieces + 1)
            rings.append(world(axis_x - x_side * reach * np.sin(turn),
                               bevel - reach * np.cos(turn), point.height))

        def away_from_post(middle: np.ndarray) -> np.ndarray:
            return middle - world(axis_x, bevel, middle[2]) + np.array([0.0, 0.0, rounding])

        for lower, upper in zip(rings, rings[1:]):
            builder.add_strip(lower, upper, away_from_post)

        # The round top corner of the mouth: the crossbar's bevel, carried around it.
        corner_x = x_side * (flat + rounding * sines)
        corner_z = d.goal_height - rounding * (1 - cosines)
        outward = np.stack([x_side * sines, cosines], axis=1)
        tube = world(corner_x, bevel, corner_z)
        wall = world(corner_x + bevel * outward[:, 0], 0.0, corner_z + bevel * outward[:, 1])
        solid = world(corner_x + bevel * outward[:, 0], bevel, corner_z + bevel * outward[:, 1])
        top_corner = np.stack([tube, wall], axis=1)
        builder.add_grid(top_corner, middles(top_corner)
                         - ((solid[:-1] + solid[1:]) / 2)[:, None, :])

    # The crossbar's bevel, across the flat part of the width.
    crossbar = np.stack([world(xs, bevel, d.goal_height), world(xs, 0.0, d.goal_mouth_height)],
                        axis=1)
    solid = world(xs, bevel, d.goal_mouth_height)
    builder.add_grid(crossbar, middles(crossbar) - ((solid[:-1] + solid[1:]) / 2)[:, None, :])


def write_collision_mesh_file(mesh: TriangleMesh, path: Path) -> None:
    """Write ``mesh`` as RocketSim reads a collision-mesh file.

    The file is the triangle count and the vertex count (int32), every triangle's three vertex
    indices (int32), then every vertex (float32, Bullet units), all little-endian.
    """
    vertices = (mesh.vertices / UNREAL_UNITS_PER_BULLET_UNIT).astype("<f4")
    triangles = mesh.triangles.astype("<i4")
    Path(path).write_bytes(struct.pack("<ii", len(triangles), len(vertices))
                           + triangles.tobytes() + vertices.tobytes())


def read_collision_mesh_file(path: Path) -> TriangleMesh:
    """Read a collision-mesh file, refusing anything RocketSim would refuse or misread.

    :param path: the ``.cmf`` file.
    :return: its mesh, vertices in UU.
    :raises ValueError: the file's counts, length, indices or vertices are not a mesh.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: {len(raw)} bytes is too short for a collision-mesh file")
    triangle_count, vertex_count = struct.unpack_from("<ii", raw)
    if not (0 < triangle_count <= MAXIMUM_TRIANGLES_OR_VERTICES
            and 0 < vertex_count <= MAXIMUM_TRIANGLES_OR_VERTICES):
        raise ValueError(f"{path}: {triangle_count} triangles and {vertex_count} vertices "
                         "is not a collision mesh RocketSim reads")
    expected_length = 8 + 12 * (triangle_count + vertex_count)
    if len(raw) != expected_length:
        raise ValueError(f"{path}: {len(raw)} bytes, but its counts make {expected_length}")
    triangles = np.frombuffer(raw, "<i4", 3 * triangle_count, 8).reshape(-1, 3)
    vertices = np.frombuffer(raw, "<f4", 3 * vertex_count, 8 + 12 * triangle_count).reshape(-1, 3)
    if triangles.min() < 0 or triangles.max() >= vertex_count:
        raise ValueError(f"{path}: a triangle names a vertex the file does not have")
    if not np.isfinite(vertices).all():
        raise ValueError(f"{path}: a vertex is not a finite number")
    return TriangleMesh(vertices.astype(np.float64) * UNREAL_UNITS_PER_BULLET_UNIT,
                        triangles.astype(np.int32))


def rocketsim_mesh_hash(mesh: TriangleMesh) -> int:
    """The hash RocketSim gives a collision mesh, as it computes it on x86-64.

    RocketSim converts each float coordinate to uint32, which wraps negative values on
    x86-64 and clamps them on ARM, so only the x86-64 value matches its list of the meshes
    dumped from Rocket League.
    """
    vertices = (mesh.vertices / UNREAL_UNITS_PER_BULLET_UNIT).astype(np.float32)
    mask = 0xFFFFFFFF
    result = (len(vertices) + len(mesh.triangles) * len(vertices)) & mask
    values = np.trunc(vertices[mesh.triangles].reshape(-1).astype(np.float64))
    values = (values.astype(np.int64) & mask).astype(np.uint64)
    for _ in range(2):
        values = (((values >> np.uint64(16)) ^ values) * np.uint64(0x45D9F3B)) & np.uint64(mask)
    values = ((values >> np.uint64(16)) ^ values) & np.uint64(mask)
    for value in values.tolist():
        result ^= (value + 0x9E3779B9 + ((result << 6) & mask) + (result >> 2)) & mask
    return result


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, in hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collision_mesh_files(folder: Path) -> list[Path]:
    """The soccar mesh files RocketSim would load from ``folder``, in name order."""
    soccar = Path(folder) / SOCCAR_FOLDER_NAME
    return sorted(p for p in soccar.iterdir() if p.suffix == ".cmf") if soccar.is_dir() else []


def collision_mesh_manifest(folder: Path) -> dict[str, str]:
    """The SHA-256 of each soccar mesh file in ``folder``, by its path relative to ``folder``."""
    return {path.relative_to(folder).as_posix(): file_sha256(path)
            for path in collision_mesh_files(folder)}


def write_manifest(folder: Path, manifest: dict[str, str]) -> Path:
    """Write ``manifest`` as ``folder``'s manifest file.

    :return: the manifest file.
    """
    path = Path(folder) / MANIFEST_FILE_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def read_manifest(path: Path) -> dict[str, str]:
    """A manifest file: each mesh file's path, relative to its folder, and its SHA-256.

    :raises ValueError: the file is not an object of strings.
    """
    manifest = json.loads(Path(path).read_text())
    if not (isinstance(manifest, dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in manifest.items())):
        raise ValueError(f"{path}: a manifest maps each mesh file's path to its SHA-256")
    return manifest


def write_homemade_arena(folder: Path,
                         dimensions: SoccarArenaDimensions = SoccarArenaDimensions()) -> Path:
    """Write the homemade arena's mesh file into ``folder/soccar/``, and the folder's manifest.

    :return: the mesh file.
    """
    path = Path(folder) / SOCCAR_FOLDER_NAME / HOMEMADE_ARENA_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    write_collision_mesh_file(build_homemade_soccar_arena(dimensions), path)
    write_manifest(folder, collision_mesh_manifest(folder))
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m soccar_gym.arena_geometry FOLDER")
    print(write_homemade_arena(Path(sys.argv[1])))
