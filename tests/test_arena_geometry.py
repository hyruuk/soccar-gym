"""The homemade arena's mesh, and RocketSim's collision-mesh files: no RocketSim needed."""

from __future__ import annotations

import collections
import struct

import numpy as np
import pytest

from soccar_gym.arena_geometry import (HOMEMADE_ARENA_FILE_NAME, HOMEMADE_ARENA_FOLDER,
                                          MANIFEST_FILE_NAME, SOCCAR_FOLDER_NAME,
                                          SoccarArenaDimensions, TriangleMesh, arena_planes,
                                          build_homemade_soccar_arena, collision_mesh_manifest,
                                          read_collision_mesh_file, read_manifest,
                                          write_collision_mesh_file)

DIMENSIONS = SoccarArenaDimensions()


@pytest.fixture(scope="module")
def arena() -> TriangleMesh:
    return build_homemade_soccar_arena()


def _edge_uses(mesh: TriangleMesh) -> tuple[collections.Counter, collections.Counter]:
    undirected, directed = collections.Counter(), collections.Counter()
    for triangle in mesh.triangles.tolist():
        for a, b in zip(triangle, triangle[1:] + triangle[:1]):
            undirected[tuple(sorted((a, b)))] += 1
            directed[(a, b)] += 1
    return undirected, directed


def test_the_mesh_meets_rocketsims_planes_without_gaps(arena):
    """Every open edge lies on the floor, the ceiling or a side wall, which RocketSim adds as
    planes."""
    undirected, directed = _edge_uses(arena)
    assert max(undirected.values()) == 2
    vertices = arena.vertices
    for a, b in (edge for edge, uses in undirected.items() if uses == 1):
        on_floor = vertices[a][2] == 0 and vertices[b][2] == 0
        on_ceiling = vertices[a][2] == vertices[b][2] == DIMENSIONS.ceiling_z
        on_side_wall = abs(vertices[a][0]) == abs(vertices[b][0]) == DIMENSIONS.side_wall_x
        assert on_floor or on_ceiling or on_side_wall, (vertices[a], vertices[b])
    assert max(directed.values()) == 1, "two neighbouring triangles are wound opposite ways"


def test_every_triangle_faces_the_playable_volume(arena):
    corners = arena.vertices[arena.triangles]
    centroids = corners.mean(axis=1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (np.linalg.norm(normals, axis=1) > 1e-6).all(), "a triangle has no area"
    # A goal's triangles, and those of its posts and crossbar, face the middle of its mouth.
    in_goal = np.abs(centroids[:, 1]) > DIMENSIONS.back_wall_y
    inside = np.where(in_goal[:, None],
                      np.stack([np.zeros(len(centroids)),
                                np.sign(centroids[:, 1]) * DIMENSIONS.back_wall_y,
                                np.full(len(centroids), DIMENSIONS.goal_height / 2)], axis=1),
                      np.array([0.0, 0.0, 1000.0]))
    assert (np.einsum("ij,ij->i", normals, inside - centroids) > 0).all()


def test_the_arena_stays_inside_the_field(arena):
    low, high = arena.vertices.min(axis=0), arena.vertices.max(axis=0)
    assert low.tolist() == [-DIMENSIONS.side_wall_x, -DIMENSIONS.goal_back_y, 0.0]
    assert high.tolist() == [DIMENSIONS.side_wall_x, DIMENSIONS.goal_back_y, DIMENSIONS.ceiling_z]


def test_the_planes_left_to_rocketsim_end_where_the_mesh_meets_them(arena):
    planes = arena_planes()
    vertices = arena.vertices
    # The ceiling's outline is the top of the ceiling curves, point for point.
    on_ceiling = vertices[vertices[:, 2] == DIMENSIONS.ceiling_z][:, :2]
    assert len(on_ceiling) == len(planes.ceiling)
    for point in on_ceiling:
        assert np.abs(planes.ceiling - point).max(axis=1).min() < 1e-6
    # A side wall's flat part is the gap the mesh leaves in it.
    on_side_wall = vertices[vertices[:, 0] == DIMENSIONS.side_wall_x]
    gap = on_side_wall[np.abs(on_side_wall[:, 1]) < planes.side_wall_half_length - 1e-6]
    assert set(gap[:, 2]) == set(planes.side_wall_heights) == {256.0, 1536.0}
    assert np.abs(on_side_wall[:, 1]).max() >= planes.side_wall_half_length
    # The floor's outline is the foot of the walls, inside the octagon they stand on.
    x, y = np.abs(planes.floor).T
    assert x.max() == DIMENSIONS.side_wall_x and y.max() == DIMENSIONS.back_wall_y
    assert (x + y).max() == pytest.approx(DIMENSIONS.corner_wall_line)
    # A goal's floor is flat between the roundings of its sides, as far in as it starts to
    # rise: the mesh's own floor, where it touches the plane, goes round that rectangle.
    depth = np.abs(vertices[:, 1]) - DIMENSIONS.back_wall_y
    on_floor = vertices[(depth > DIMENSIONS.goal_edge_bevel + 1e-6) & (vertices[:, 2] == 0)]
    across = np.abs(on_floor[:, 0])
    assert across.max() == pytest.approx(planes.goal_floor_half_width) == 800.0
    rise = np.abs(on_floor[across < 799, 1]) - DIMENSIONS.back_wall_y
    assert len(rise) and rise == pytest.approx(planes.goal_floor_depth)


def test_the_shipped_arena_is_what_the_builder_makes(arena):
    folder = HOMEMADE_ARENA_FOLDER
    shipped = read_collision_mesh_file(folder / SOCCAR_FOLDER_NAME / HOMEMADE_ARENA_FILE_NAME)
    assert np.array_equal(shipped.triangles, arena.triangles)
    assert np.abs(shipped.vertices - arena.vertices).max() < 1e-3
    assert read_manifest(folder / MANIFEST_FILE_NAME) == collision_mesh_manifest(folder)


def test_a_mesh_file_reads_back_as_written(arena, tmp_path):
    path = tmp_path / "arena.cmf"
    write_collision_mesh_file(arena, path)
    assert np.array_equal(read_collision_mesh_file(path).triangles, arena.triangles)
    assert np.abs(read_collision_mesh_file(path).vertices - arena.vertices).max() < 1e-3


@pytest.mark.parametrize("damage, problem", [
    (lambda raw: raw[:-4], "bytes, but its counts make"),
    (lambda raw: struct.pack("<ii", 0, 3) + raw[8:], "is not a collision mesh"),
    (lambda raw: raw[:8] + struct.pack("<i", 10**6) + raw[12:], "a vertex the file does not"),
    (lambda raw: raw[:3], "too short"),
])
def test_reading_refuses_a_file_rocketsim_would_refuse(arena, tmp_path, damage, problem):
    path = tmp_path / "arena.cmf"
    write_collision_mesh_file(arena, path)
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(ValueError, match=problem):
        read_collision_mesh_file(path)
