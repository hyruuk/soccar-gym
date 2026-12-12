"""The frames: what lands where on the screen, that drawing changes nothing, and that the same
match draws the same pixels in another process."""

import hashlib
import os
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest

from soccar_gym.arena_geometry import (HOMEMADE_ARENA_FOLDER, collision_mesh_files,
                                          read_collision_mesh_file)
from soccar_gym.camera import Camera
from soccar_gym.controls import BUTTON_COUNT
from soccar_gym.engine import SoccarArena
from soccar_gym.env import SoccarEnv
from soccar_gym.match import CarBody, Team
from soccar_gym import renderer as renderer_module
from soccar_gym.renderer import (BACKGROUND, CAR, CAR_SHAPES, DEMOLITION_SECONDS, CarPose,
                                    Demolition, Renderer, Scene, _arena_vertices, _car_boxes,
                                    _car_parts)

WIDTH, HEIGHT = 320, 180
NO_PADS = (False,) * 34  # soccar's boost pads, none up
# A camera at the blue end of the field, looking down it toward +y.
CAMERA = Camera((0.0, -1500.0, 150.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 110.0)


@pytest.fixture(scope="module")
def renderer():
    meshes = [read_collision_mesh_file(path) for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
    try:
        renderer = Renderer(WIDTH, HEIGHT, meshes, SoccarArena().pad_spots())
    except RuntimeError as error:
        pytest.skip(str(error))
    yield renderer
    renderer.close()


def _drawn(renderer, ball=None, cars=()):
    """The pixels the ball and cars change on an empty field, and the frame they are in."""
    empty = renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    frame = renderer.draw(Scene(CAMERA, ball, cars, NO_PADS))
    return (frame != empty).any(axis=2), frame


def _around(changed, row, column, reach=30):
    """``changed`` within ``reach`` pixels of ``(row, column)``. GitHub's macOS runner, a
    virtual machine, also changes a patch of the ceiling or the floor when it draws the ball."""
    around = np.zeros_like(changed)
    around[max(0, row - reach):row + reach + 1, max(0, column - reach):column + reach + 1] = True
    return changed & around


def _ball_coloured(changed, frame):
    """``changed`` where ``frame`` has the ball's light grey: not the green floor, the ball's
    shadow, or the dark ceiling, whatever patch of them a virtual machine redraws."""
    channels = frame.astype(int)
    grey = channels.max(axis=2) - channels.min(axis=2) < 40
    return changed & grey & (channels.min(axis=2) > 70)


def test_a_frame_has_the_size_asked_for(renderer):
    frame = renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8


def test_the_ball_ahead_is_at_the_centre_of_the_screen(renderer):
    changed, frame = _drawn(renderer, ball=(0.0, 0.0, 150.0))
    rows, columns = np.nonzero(_ball_coloured(_around(changed, HEIGHT // 2, WIDTH // 2), frame))
    where = f"{len(columns)} pixels changed, rows {rows.min()}-{rows.max()}, columns {columns.min()}-{columns.max()}"
    assert len(columns) > 50, where
    # The median, which a stray patch of a virtual machine's does not move; it leans a pixel
    # or two toward the ball's lit side, where more of its pixels stand out from what is behind.
    assert abs(np.median(columns) - WIDTH / 2) < 3 and abs(np.median(rows) - HEIGHT / 2) < 3, where


def test_the_screens_right_is_the_cars_right(renderer):
    """Facing +y, a car's right is -x in Rocket League's world: a ball there is on the right
    of the screen."""
    _, columns = np.nonzero(_drawn(renderer, ball=(-600.0, 0.0, 150.0))[0])
    assert columns.mean() > WIDTH * 0.6


def test_cars_are_drawn_in_their_team_color_unless_demolished(renderer):
    def drawn(team, visible=True):
        car = CarPose(team, (0.0, -1100.0, 17.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0),
                      (0.0, 0.0, 1.0), visible)
        return _drawn(renderer, cars=(car,))

    (blue_pixels, blue_frame), (orange_pixels, orange_frame) = drawn(Team.BLUE), drawn(Team.ORANGE)
    blue = blue_frame[blue_pixels].astype(int).mean(axis=0)
    orange = orange_frame[orange_pixels].astype(int).mean(axis=0)
    assert blue_pixels.sum() > 300
    assert blue[2] > blue[0] + 40 and orange[0] > orange[2] + 40
    assert not drawn(Team.BLUE, visible=False)[0].any()


@pytest.mark.parametrize("body", CarBody)
def test_a_bodys_shape_is_rocketsims_hitbox_and_wheels_and_where_it_rests(body):
    import RocketSim as rs

    from soccar_gym.engine import new_soccar_arena
    config, shape = rs.CarConfig(getattr(rs.CarConfig, body.name)), CAR_SHAPES[body]
    assert shape.hitbox_size == pytest.approx(config.hitbox_size.as_tuple(), abs=0.01)
    assert shape.hitbox_offset == pytest.approx(config.hitbox_pos_offset.as_tuple(), abs=0.01)
    for drawn, wheels in ((shape.front_wheels, config.front_wheels),
                          (shape.back_wheels, config.back_wheels)):
        assert drawn == pytest.approx((wheels.connection_point_offset.x, wheels.wheel_radius),
                                      abs=0.01)
    arena = new_soccar_arena()
    car = arena.add_car(rs.Team.BLUE, getattr(rs.CarConfig, body.name))
    car.set_state(rs.CarState(pos=rs.Vec(0, 0, 30)))
    arena.step(480)
    # Where a car settles differs a little between machines: a Merc 0.12 uu lower on arm64.
    assert shape.rest_z == pytest.approx(car.get_state().pos.z, abs=0.2)


def test_each_body_is_drawn_in_its_own_shape(renderer):
    def drawn(body):
        car = CarPose(Team.BLUE, (0.0, -1100.0, 17.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                      (0.0, 0.0, 1.0), body=body)
        return _drawn(renderer, cars=(car,))[1]

    frames = [drawn(body) for body in CarBody]
    for index, frame in enumerate(frames):
        assert all((frame != other).any() for other in frames[index + 1:])


def test_a_scene_with_other_boost_pads_is_refused(renderer):
    with pytest.raises(ValueError, match="boost pads"):
        renderer.draw(Scene(CAMERA, None, (), NO_PADS[:-1]))


def test_the_renderer_names_the_opengl_renderer(renderer):
    assert renderer.gl_renderer


def test_opengl_runs_off_the_callers_thread(renderer, monkeypatch):
    # A window drawn with OpenGL on the caller's thread (soccar-play's, through SDL) stops
    # showing frames on Linux when another context is made current there.
    threads = []
    draw = renderer._draw
    monkeypatch.setattr(renderer, "_draw",
                        lambda scene: threads.append(threading.get_ident()) or draw(scene))
    renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    assert threads and threads[0] != threading.get_ident()


@pytest.mark.parametrize("size", [(0, 180), (320, -1), (320.5, 180), (True, 180)])
def test_a_frame_size_is_a_positive_whole_number(size):
    with pytest.raises(ValueError):
        Renderer(*size, [], [])


def _play(render, steps=400):
    try:
        env = SoccarEnv(render_mode="rgb_array" if render else None, render_width=WIDTH,
                        render_height=HEIGHT)
    except RuntimeError as error:
        pytest.skip(str(error))
    actions = np.random.default_rng(5)
    observations = [env.reset(seed=5)[0]]
    for _ in range(steps):
        observations.append(env.step(actions.integers(0, 2, BUTTON_COUNT, dtype=np.int8))[0])
        if render:
            frame = env.render()
            assert env.render() is frame and not frame.flags.writeable
    env.close()
    return np.array(observations)


def test_drawing_changes_nothing_in_the_match():
    assert np.array_equal(_play(render=True), _play(render=False))


_FRAMES_DIGEST = textwrap.dedent("""
    import hashlib
    import numpy as np
    from soccar_gym.env import SoccarEnv

    env = SoccarEnv(render_mode="rgb_array", render_width=320, render_height=180)
    actions, digest = np.random.default_rng(9), hashlib.sha256()
    env.reset(seed=9)
    for _ in range(400):
        env.step(actions.integers(0, 2, 12, dtype=np.int8))
        digest.update(env.render().tobytes())
    print(digest.hexdigest())
""")


def test_a_match_draws_the_same_pixels_in_another_process():
    _play(render=True, steps=1)  # skips when this machine has no OpenGL 3.3
    digests = [subprocess.run([sys.executable, "-c", _FRAMES_DIGEST], capture_output=True,
                              text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout
               for seed in ("1", "2")]
    assert digests[0] == digests[1] and len(digests[0].strip()) == len(hashlib.sha256().hexdigest())


def test_a_boosting_car_trails_a_flame(renderer):
    def car(boosting):
        return CarPose(Team.BLUE, (0.0, -1100.0, 17.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0),
                       (0.0, 0.0, 1.0), boosting=boosting)

    still = renderer.draw(Scene(CAMERA, None, (car(False),), NO_PADS))
    boosting = renderer.draw(Scene(CAMERA, None, (car(True),), NO_PADS))
    assert (still != boosting).any(axis=2).sum() > 50


def test_a_supersonic_car_trails_streaks_from_its_back_wheels(renderer):
    def car(supersonic):
        return CarPose(Team.BLUE, (0.0, -1100.0, 17.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0),
                       (0.0, 0.0, 1.0), supersonic=supersonic)

    slower = renderer.draw(Scene(CAMERA, None, (car(False),), NO_PADS))
    supersonic = renderer.draw(Scene(CAMERA, None, (car(True),), NO_PADS))
    brighter = (supersonic.astype(int) - slower).sum(axis=2)
    assert (brighter > 60).sum() > 50 and (brighter < 0).sum() == 0     # light is added
    # Two streaks, one each side of the car's middle, behind it: nearer the camera, so lower.
    rows, columns = np.nonzero(brighter > 60)
    assert (columns < WIDTH // 2 - 2).any() and (columns > WIDTH // 2 + 2).any()
    car_rows = np.nonzero((slower != renderer.draw(Scene(CAMERA, None, (), NO_PADS)))
                          .any(axis=2))[0]
    assert rows.max() > car_rows.max()


def test_the_goal_frames_are_painted_on_the_wall_and_stand_out_of_it_nowhere():
    from soccar_gym.arena_geometry import SoccarArenaDimensions
    from soccar_gym.renderer import _goal_frames
    arena = SoccarArenaDimensions()
    positions, normals = _goal_frames()[:, :3], _goal_frames()[:, 3:6]
    # All of it lies on one plane a goal, a hair off the back wall, and faces the field.
    assert set(np.round(np.abs(positions[:, 1]), 3)) == {arena.back_wall_y - 2.0}
    assert (normals[:, 1] * np.sign(positions[:, 1]) == -1.0).all()
    # None of it is in the goal's mouth, where a ball goes through: it is beside the posts,
    # over the crossbar, or in a round top corner.
    x, z = np.abs(positions[:, 0]), positions[:, 2]
    corner = arena.goal_rounding_radius + arena.goal_edge_bevel
    in_the_open_mouth = ((x < arena.goal_mouth_half_width - corner - 0.01)
                         & (z < arena.goal_mouth_height - 0.01)) | (
        (x < arena.goal_mouth_half_width - 0.01) & (z < arena.goal_mouth_height - corner - 0.01))
    assert not in_the_open_mouth.any()


def test_nothing_of_the_arena_is_drawn_outside_it(renderer):
    meshes = [read_collision_mesh_file(path) for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
    x, y, z = np.abs(_arena_vertices(meshes)[:, 0:3]).T
    in_field = y <= 5120 + 1.0
    assert (x[in_field] <= 4096 + 1e-6).all() and (z <= 2048 + 1e-6).all()
    assert ((x + y)[in_field] <= 8064 + 1e-6).all()
    # Behind the back walls there is only what is in the goals.
    assert (x[~in_field] <= 896 + 8 + 1e-6).all() and (y <= 6000 + 1e-6).all()
    # From behind a back wall, beside the goal and looking away, there is nothing to see.
    away = Camera((2500.0, 5300.0, 300.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 110.0)
    frame = renderer.draw(Scene(away, None, (), NO_PADS))
    assert (frame == np.round(np.array(BACKGROUND) * 255)).all()


def test_a_wall_seen_from_behind_is_glass_with_a_grid_on_it(renderer, monkeypatch):
    # From outside a side wall, 900 uu up and 1400 uu behind it, looking into the field.
    behind = Camera((5500.0, 0.0, 900.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 110.0)
    ball = (2500.0, 0.0, 900.0)
    empty = renderer.draw(Scene(behind, None, (), NO_PADS))
    frame = renderer.draw(Scene(behind, ball, (), NO_PADS))
    # The ball in the field shows through the wall, at the centre of the screen.
    shows = _ball_coloured((frame != empty).any(axis=2), frame)
    rows, columns = np.nonzero(shows)
    assert shows.sum() > 15
    assert abs(rows.mean() - HEIGHT / 2) < 4 and abs(columns.mean() - WIDTH / 2) < 4
    # The wall is there: without its glass and its grid, most of the frame is another.
    for name in ("_BEHIND_NEAR", "_BEHIND_FAR"):
        monkeypatch.setattr(renderer_module, name, (getattr(renderer_module, name)[0], 0.0))
    monkeypatch.setattr(renderer_module, "_BEHIND_LINES", 0.0)
    meshes = [read_collision_mesh_file(path) for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
    without = Renderer(WIDTH, HEIGHT, meshes, SoccarArena().pad_spots())
    try:
        bare = without.draw(Scene(behind, None, (), NO_PADS))
    finally:
        without.close()
    veiled = np.abs(empty.astype(int) - bare).max(axis=2)
    assert (veiled > 2).mean() > 0.6
    # Its grid's lines stand out of the glass between them.
    assert (veiled > 3 * np.median(veiled)).mean() > 0.02
    # From inside the field, no surface is seen from behind: the frame is the same.
    assert (renderer.draw(Scene(CAMERA, ball, (), NO_PADS))
            == _plain(CAMERA, ball, meshes)).all()


def _plain(camera, ball, meshes):
    """The frame of a renderer that is made now: with the module's numbers as they are."""
    renderer = Renderer(WIDTH, HEIGHT, meshes, SoccarArena().pad_spots())
    try:
        return renderer.draw(Scene(camera, ball, (), NO_PADS))
    finally:
        renderer.close()


def test_a_ball_in_the_air_casts_a_shadow_on_the_floor(renderer):
    changed, frame = _drawn(renderer, ball=(0.0, -900.0, 600.0))
    empty = renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    darker = changed & (frame.astype(int).sum(axis=2) < empty.astype(int).sum(axis=2) - 30)
    rows = np.nonzero(darker)[0]
    assert len(rows) > 100 and rows.min() > HEIGHT / 2


def test_the_ball_turns_with_its_axes(renderer):
    def ball(axes):
        return renderer.draw(Scene(CAMERA, (0.0, -900.0, 150.0), (), NO_PADS, axes))

    turned = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert not np.array_equal(ball(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))), ball(turned))


def test_a_car_in_the_air_casts_a_shadow_on_the_floor(renderer):
    car = CarPose(Team.BLUE, (0.0, -900.0, 600.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0),
                  (0.0, 0.0, 1.0))
    changed, frame = _drawn(renderer, cars=(car,))
    empty = renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    darker = changed & (frame.astype(int).sum(axis=2) < empty.astype(int).sum(axis=2) - 30)
    rows = np.nonzero(darker[HEIGHT // 2:])[0]
    assert len(rows) > 40


def test_the_field_has_its_halfway_line_and_centre_circle(renderer):
    # From above the centre, looking straight down, blue's end at the bottom of the frame.
    above = Camera((0.0, 0.0, 1500.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 110.0)
    frame = renderer.draw(Scene(above, None, (), NO_PADS)).astype(int)
    white = frame.min(axis=2) > 100  # the grass, its shadows and the pads are all under 60
    middle_row, middle_column = HEIGHT // 2, WIDTH // 2
    # All along the halfway line, but where a boost pad lies on it.
    assert white[middle_row - 1:middle_row + 2].any(axis=0).mean() > 0.85
    # A circle of 1000 uu, 1500 uu below the camera, at 110 degrees across the frame; on its
    # diagonals, clear of the boost pads that lie on it.
    reach = round(1000.0 / (1500.0 * np.tan(np.radians(55.0))) * WIDTH / 2 / np.sqrt(2.0))
    for row in (middle_row - reach, middle_row + reach):
        for column in (middle_column - reach, middle_column + reach):
            assert white[row - 2:row + 3, column - 2:column + 3].any()
    assert not white[middle_row + 20:middle_row + 40, middle_column - 10:middle_column + 10].any()


def test_the_arenas_curves_are_shaded_and_colored_smoothly():
    meshes = [read_collision_mesh_file(path) for path in collision_mesh_files(HOMEMADE_ARENA_FOLDER)]
    curved = sum(len(mesh.triangles) for mesh in meshes) * 3
    vertices = _arena_vertices(meshes)[:curved]
    position, normal, color = vertices[:, 0:3], vertices[:, 3:6], vertices[:, 6:9]
    assert np.linalg.norm(normal, axis=1) == pytest.approx(1.0)
    # Up the curve from the floor to a side wall, in the middle of the field: every corner at a
    # point has the point's one normal, which turns from straight up to straight into the field.
    on_curve = ((np.abs(position[:, 1]) < 300) & (position[:, 0] > 3800)
                & (position[:, 2] < 250) & (position[:, 2] > 1))
    points, index = np.unique(np.round(position[on_curve], 3), axis=0, return_inverse=True)
    assert len(points) > 10
    for point in range(len(points)):
        normals = normal[on_curve][index.reshape(-1) == point]
        assert np.abs(normals - normals[0]).max() < 1e-6
        centre = np.array([4096.0 - 256.0, 256.0])
        outward = (points[point][[0, 2]] - centre) / 256.0
        assert normals[0][[0, 2]] == pytest.approx(-outward, abs=0.02)
    # Along a wall the color runs from blue's to orange's with no step: corners at one point
    # of the field's walls have one color.
    in_field = np.abs(position[:, 1]) < 5000
    _, index, counts = np.unique(np.round(position[in_field], 3), axis=0, return_inverse=True,
                                 return_counts=True)
    order = np.argsort(index.reshape(-1), kind="stable")
    grouped = color[in_field][order]
    first = np.repeat(grouped[np.cumsum(counts) - counts], counts, axis=0)
    assert np.abs(grouped - first).max() < 1e-9


def test_a_demolition_bursts_and_is_gone_in_time(renderer):
    def burst(seconds):
        demolition = Demolition(Team.ORANGE, (0.0, -900.0, 17.0), (0.0, 1.0, 0.0),
                                (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), seconds)
        return renderer.draw(Scene(CAMERA, None, (), NO_PADS, demolitions=(demolition,)))

    empty = renderer.draw(Scene(CAMERA, None, (), NO_PADS))
    changed = [(burst(seconds) != empty).any(axis=2) for seconds in (0.1, 0.4, 0.9)]
    assert changed[0].sum() > 500 and changed[1].sum() > 100 and changed[2].sum() > 10
    # The fire is brighter than anything on the empty field, and it is out before the parts go.
    assert burst(0.1).astype(int).sum(axis=2).max() > empty.astype(int).sum(axis=2).max() + 100
    assert burst(0.9).astype(int).sum(axis=2).max() <= empty.astype(int).sum(axis=2).max() + 100
    # The parts spread from where the car was.
    columns = [np.nonzero(pixels)[1] for pixels in changed[1:]]
    assert all(abs(np.median(found) - WIDTH / 2) < 40 for found in columns)
    assert np.array_equal(burst(DEMOLITION_SECONDS), empty)
    assert np.array_equal(burst(0.4), burst(0.4))


@pytest.mark.parametrize("body", CarBody)
def test_a_demolished_car_bursts_into_the_boxes_it_is_drawn_with(body):
    shape = CAR_SHAPES[body]
    whole, parts = _car_boxes(CAR[Team.BLUE], shape), _car_parts(CAR[Team.BLUE], shape)
    pieces = [part for part in parts if not part.glows][:len(whole) + 3]
    assert sum(np.prod(part.size) for part in pieces) == pytest.approx(
        sum(np.prod(size) for _, size, _ in whole))
    assert {part.offset[2:] + part.size[2:] for part in pieces[:4]} == {
        whole[0][0][2:] + whole[0][1][2:]}
    assert [part.offset for part in pieces[4:]] == [centre for centre, _, _ in whole[1:]]
    assert all(part.direction[2] > 0 for part in pieces)
    assert all(0 < part.seconds <= DEMOLITION_SECONDS for part in parts)
    assert parts == _car_parts(CAR[Team.BLUE], shape)
