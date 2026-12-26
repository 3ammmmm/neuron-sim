"""tactile_taxels: taxel layouts on geom and site faces, and the binning of contact forces into taxels."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OutOfRangeError, ShapeError, UnknownNameError

XML = """
<mujoco>
  <worldbody>
    <body name="hand" pos="0 0 0.5">
      <geom name="pad" type="box" size="0.1 0.05 0.02"/>
      <geom name="knuckle" type="sphere" size="0.01" pos="0 0 0.1"/>
      <site name="skin" type="box" size="0.03 0.04 0.01" pos="0.01 0 0.02"/>
      <site name="tip" type="capsule" size="0.02 0.05"/>
      <site name="ball" type="sphere" size="0.03"/>
    </body>
    <body name="bare" pos="1 0 0">
      <site name="lonely" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

PAD = np.array([0.1, 0.05, 0.02])
SKIN = np.array([0.03, 0.04, 0.01])
FACES = ("+x", "-x", "+y", "-y", "+z", "-z")


@pytest.fixture(scope="module")
def sim():
    return ns.Sim(XML, 1, "cpu", np.float64)


def taxel_readings(*args, **kwargs):
    return ops.reference("tactile_taxels")(*args, **kwargs)


def flat_grid(shape=(2, 4), half=(0.2, 0.1), depth=0.05):
    """A grid on the +z face of a frame, centred at the frame origin: u = x, v = y, n = z."""
    rows, cols = shape
    return ns.sensors.TaxelGrid(name="pad", kind="geom", element=0, body=0, geoms=(0,), shape=shape,
                                center=np.zeros(3), axes=np.eye(3), half=half, depth=depth,
                                area=(2 * half[0] / cols) * (2 * half[1] / rows))


def identity_frames(n):
    return np.zeros((n, 3)), np.broadcast_to(np.eye(3), (n, 3, 3)).copy()


def pressing(points, normal_force=1.0):
    """Contacts at ``points`` (n, k, 3) each pressing ``normal_force`` into a +z pad."""
    points = np.asarray(points, np.float64)
    force = np.zeros_like(points)
    force[..., 2] = -normal_force
    return points, force, np.ones(points.shape[:2], bool)


# --------------------------------------------------------------------------------------------- layout


@pytest.mark.parametrize("face", FACES)
def test_geom_grid_layout_per_face(sim, face):
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=(3, 5), face=face)
    axis, sign = "xyz".index(face[1]), 1.0 if face[0] == "+" else -1.0
    first, second = (axis + 1) % 3, (axis + 2) % 3
    u, v, n = grid.axes
    assert_allclose(n, sign * np.eye(3)[axis])
    assert_allclose(np.cross(u, v), n)
    assert_allclose(grid.axes @ grid.axes.T, np.eye(3))
    assert_allclose(np.abs(u), np.eye(3)[first])
    assert_allclose(np.abs(v), np.eye(3)[second])
    assert grid.half == pytest.approx((PAD[first], PAD[second]))
    assert grid.depth == pytest.approx(PAD[axis])
    assert_allclose(grid.center, sign * PAD[axis] * np.eye(3)[axis])
    assert grid.area == pytest.approx((2 * PAD[first] / 5) * (2 * PAD[second] / 3))
    assert grid.shape == (3, 5)
    assert grid.kind == "geom" and grid.name == "pad"
    assert grid.element == sim.names("geom").index("pad")
    assert grid.body == sim.names("body").index("hand")
    assert grid.geoms == (grid.element,)


def test_geom_grid_plus_z_values(sim):
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=(2, 4))
    assert_allclose(grid.axes, np.eye(3))
    assert_allclose(grid.center, [0, 0, 0.02])
    assert grid.half == pytest.approx((0.1, 0.05))
    assert grid.area == pytest.approx(0.05 * 0.05)
    with pytest.raises(ValueError):
        grid.center[0] = 1.0


def test_geom_grid_minus_x_axes(sim):
    grid = ns.sensors.taxel_grid(sim, geom="pad", face="-x")
    assert_allclose(grid.axes, [[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    assert_allclose(grid.center, [-0.1, 0, 0])
    assert grid.half == pytest.approx((0.05, 0.02))


@pytest.mark.parametrize("face", FACES)
def test_site_grid_layout_per_face(sim, face):
    grid = ns.sensors.taxel_grid(sim, site="skin", shape=(2, 2), face=face)
    axis, sign = "xyz".index(face[1]), 1.0 if face[0] == "+" else -1.0
    first, second = (axis + 1) % 3, (axis + 2) % 3
    assert grid.kind == "site" and grid.name == "skin"
    assert grid.element == sim.names("site").index("skin")
    assert_allclose(grid.axes[2], sign * np.eye(3)[axis])
    assert_allclose(np.cross(grid.axes[0], grid.axes[1]), grid.axes[2])
    assert_allclose(grid.center, sign * SKIN[axis] * np.eye(3)[axis])
    assert grid.half == pytest.approx((SKIN[first], SKIN[second]))
    assert grid.depth == pytest.approx(SKIN[axis])
    names = sim.names("geom")
    assert grid.geoms == (names.index("pad"), names.index("knuckle"))
    assert grid.body == sim.names("body").index("hand")


def test_site_grid_round_types(sim):
    tip = ns.sensors.taxel_grid(sim, site="tip", face="+z")
    assert tip.half == pytest.approx((0.02, 0.02))
    assert tip.depth == pytest.approx(0.07)
    assert_allclose(tip.center, [0, 0, 0.07])
    ball = ns.sensors.taxel_grid(sim, site="ball", face="+y")
    assert ball.half == pytest.approx((0.03, 0.03))
    assert_allclose(ball.center, [0, 0.03, 0])


def test_grid_by_id_and_engine_model(sim):
    pad = sim.names("geom").index("pad")
    by_name = ns.sensors.taxel_grid(sim, geom="pad", shape=(2, 3), face="+y", depth=0.01)
    by_id = ns.sensors.taxel_grid(sim._model, geom=pad, shape=(2, 3), face="+y", depth=0.01)
    assert by_id.element == by_name.element and by_id.geoms == by_name.geoms
    assert_allclose(by_id.center, by_name.center)
    assert_allclose(by_id.axes, by_name.axes)
    assert by_id.depth == by_name.depth == 0.01


def test_grid_errors(sim):
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(sim)
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(sim, geom="pad", site="skin")
    with pytest.raises(UnknownNameError):
        ns.sensors.taxel_grid(sim, geom="padd")
    with pytest.raises(UnknownNameError):
        ns.sensors.taxel_grid(sim, site="")
    with pytest.raises(OutOfRangeError):
        ns.sensors.taxel_grid(sim, geom=99)
    with pytest.raises(InvalidTypeError):
        ns.sensors.taxel_grid(sim, geom=1.5)
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(sim, geom="pad", face="z")
    for shape in ((0, 2), (2,), (2.0, 2), "ab"):
        with pytest.raises(InvalidArgumentError):
            ns.sensors.taxel_grid(sim, geom="pad", shape=shape)
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(sim, geom="pad", depth=-0.1)
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(sim, site="lonely")


# --------------------------------------------------------------------------------------------- readings


def test_binning_to_the_right_taxel():
    grid = flat_grid()                       # 2 rows along y (dv = 0.1), 4 columns along x (du = 0.1)
    points, force, valid = pressing([[[0.15, -0.05, 0.0], [-0.12, 0.07, 0.01], [-0.2, -0.1, 0.0],
                                      [0.2, 0.1, 0.0]]], normal_force=2.0)
    reading = taxel_readings(grid, *identity_frames(1), points, force, valid)
    expected = np.zeros((1, 2, 4))
    expected[0, 0, 3] += 2.0                 # a = 0.15, b = -0.05
    expected[0, 1, 0] += 2.0                 # a = -0.12, b = 0.07
    expected[0, 0, 0] += 2.0                 # near corner
    expected[0, 1, 3] += 2.0                 # far corner: clipped to the last row and column
    assert_allclose(reading.normal, expected)
    assert_allclose(reading.pressure, expected / grid.area)
    assert_allclose(reading.shear, 0.0)
    assert_array_equal(reading.count, [4])
    assert reading.count.dtype == np.int32
    assert_allclose(reading.total, [[0, 0, -8.0]])


@pytest.mark.parametrize("spread", [0.0, 0.03, 0.5])
def test_force_is_conserved(spread):
    rng = np.random.default_rng(3)
    grid = flat_grid(shape=(3, 5))
    n, k = 4, 7
    points = np.column_stack((rng.uniform(-0.2, 0.2, n * k), rng.uniform(-0.1, 0.1, n * k),
                              rng.uniform(-0.01, 0.01, n * k))).reshape(n, k, 3)
    force = rng.normal(size=(n, k, 3))
    force[..., 2] = -rng.uniform(0.1, 3.0, (n, k))
    valid = np.ones((n, k), bool)
    reading = taxel_readings(grid, *identity_frames(n), points, force, valid, spread=spread)
    assert reading.normal.shape == (n, 3, 5) and reading.shear.shape == (n, 3, 5, 2)
    assert_allclose(reading.normal.sum(axis=(1, 2)), -force[..., 2].sum(axis=1), rtol=1e-12)
    assert_allclose(reading.shear.sum(axis=(1, 2)), force[..., :2].sum(axis=1), rtol=1e-12, atol=1e-12)
    assert_allclose(reading.total, force.sum(axis=1), rtol=1e-12)
    assert_array_equal(reading.count, np.full(n, k))
    assert np.all(reading.normal >= 0)


def test_spread_shares_one_contact_and_tends_to_binning():
    grid = flat_grid()
    points, force, valid = pressing([[[0.13, 0.04, 0.0]]], normal_force=1.0)
    frames = identity_frames(1)
    binned = taxel_readings(grid, *frames, points, force, valid)
    narrow = taxel_readings(grid, *frames, points, force, valid, spread=1e-4)
    wide = taxel_readings(grid, *frames, points, force, valid, spread=0.1)
    assert_allclose(narrow.normal, binned.normal, atol=1e-12)
    assert np.count_nonzero(wide.normal > 1e-6) > 1
    assert wide.normal.sum() == pytest.approx(1.0)
    assert np.unravel_index(np.argmax(wide.normal[0]), (2, 4)) == (1, 3)


def test_far_contact_with_tiny_spread_does_not_underflow():
    grid = flat_grid()
    points, force, valid = pressing([[[-0.2, -0.1, 0.0]]])
    reading = taxel_readings(grid, *identity_frames(1), points, force, valid, spread=1e-9)
    assert np.all(np.isfinite(reading.normal))
    assert reading.normal[0, 0, 0] == pytest.approx(1.0)


def test_depth_and_outside_filters():
    grid = flat_grid(depth=0.05)
    points, force, valid = pressing([[[0.0, 0.0, 0.06], [0.0, 0.0, -0.051], [0.21, 0.0, 0.0], [0.0, -0.11, 0.0],
                                      [0.0, 0.0, -0.04], [0.0, 0.0, 0.05]]])
    reading = taxel_readings(grid, *identity_frames(1), points, force, valid)
    assert_array_equal(reading.count, [2])
    assert reading.normal.sum() == pytest.approx(2.0)
    assert_allclose(reading.total, [[0, 0, -2.0]])


def test_contacts_that_pull_or_are_invalid_are_ignored():
    grid = flat_grid()
    points = np.array([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 0.05, 0.0]]])
    force = np.array([[[0.0, 0.0, 1.0], [0.5, 0.0, 0.0], [np.nan, 0.0, -1.0], [0.0, 0.0, -3.0]]])
    valid = np.array([[True, True, False, False]])
    for spread in (0.0, 0.05):
        reading = taxel_readings(grid, *identity_frames(1), points, force, valid, spread=spread)
        assert_array_equal(reading.count, [0])
        for value in (reading.normal, reading.shear, reading.pressure, reading.total):
            assert np.all(value == 0)


def test_shear_axes_and_frame_rotation():
    grid = flat_grid()
    world_force = np.array([[[2.0, -3.0, -5.0]]])
    points = np.zeros((1, 1, 3))
    reading = taxel_readings(grid, *identity_frames(1), points, world_force, np.ones((1, 1), bool))
    assert_allclose(reading.shear.sum(axis=(1, 2)), [[2.0, -3.0]])
    assert reading.normal.sum() == pytest.approx(5.0)

    # The same contact seen through a frame turned 90 degrees about z and moved: u, v turn with it.
    rotation = np.array([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    origin = np.array([[1.0, 2.0, 3.0]])
    local = np.array([0.15, -0.05, 0.0])
    points = (origin + rotation[0] @ local)[:, None]
    reading = taxel_readings(grid, origin, rotation, points, world_force, np.ones((1, 1), bool))
    assert_allclose(reading.shear[0, 0, 3], [-3.0, -2.0])
    assert reading.normal[0, 0, 3] == pytest.approx(5.0)
    assert_allclose(reading.total, [[2.0, -3.0, -5.0]])


def test_grid_on_a_minus_x_face():
    grid = ns.sensors.TaxelGrid(name="side", kind="geom", element=0, body=0, geoms=(0,), shape=(1, 2),
                                center=np.array([-0.1, 0.0, 0.0]), axes=np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]),
                                half=(0.05, 0.02), depth=0.1, area=0.05 * 0.04)
    points = np.array([[[-0.1, 0.03, 0.0], [-0.1, -0.03, 0.0]]])
    force = np.array([[[4.0, 1.0, -2.0], [1.0, 0.0, 0.0]]])       # pressing along +x, into the -x face
    reading = taxel_readings(grid, *identity_frames(1), points, force, np.ones((1, 2), bool))
    assert_allclose(reading.normal, [[[1.0, 4.0]]])
    assert_allclose(reading.shear[0, 0, 1], [1.0, 2.0])
    assert_allclose(reading.shear[0, 0, 0], [0.0, 0.0])


def test_rows_are_independent_environments():
    rng = np.random.default_rng(7)
    grid = flat_grid(shape=(2, 2))
    n, k = 3, 5
    points = np.concatenate((rng.uniform(-0.1, 0.1, (n, k, 2)), np.zeros((n, k, 1))), axis=-1)
    force = np.zeros((n, k, 3))
    force[..., 2] = -rng.uniform(0.5, 1.5, (n, k))
    valid = rng.uniform(size=(n, k)) < 0.7
    frames = identity_frames(n)
    batch = taxel_readings(grid, *frames, points, force, valid, spread=0.02)
    for row in range(n):
        alone = taxel_readings(grid, frames[0][row:row + 1], frames[1][row:row + 1], points[row:row + 1],
                               force[row:row + 1], valid[row:row + 1], spread=0.02)
        for name in ("normal", "shear", "pressure", "total", "count"):
            assert_allclose(getattr(batch, name)[row], getattr(alone, name)[0])
        assert batch.count[row] == valid[row].sum()


def test_dtype_follows_the_inputs():
    grid = flat_grid()
    points, force, valid = pressing([[[0.0, 0.0, 0.0]]])
    pos, mat = identity_frames(1)
    reading = taxel_readings(grid, pos.astype(np.float32), mat.astype(np.float32), points.astype(np.float32),
                             force.astype(np.float32), valid)
    for value in (reading.normal, reading.shear, reading.pressure, reading.total):
        assert value.dtype == np.float32
    assert reading.count.dtype == np.int32


def test_reading_errors():
    grid = flat_grid()
    points, force, valid = pressing([[[0.0, 0.0, 0.0]]])
    pos, mat = identity_frames(1)
    with pytest.raises(ShapeError):
        taxel_readings(grid, pos, mat[:, :2], points, force, valid)
    with pytest.raises(ShapeError):
        taxel_readings(grid, pos, mat, points, force[:, :, :2], valid)
    with pytest.raises(ShapeError):
        taxel_readings(grid, pos, mat, points, force, valid[0])
    with pytest.raises(InvalidArgumentError):
        taxel_readings(grid, pos, mat, points, force, valid, spread=-1.0)
