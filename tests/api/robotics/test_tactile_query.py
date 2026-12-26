"""Taxel grids in a Scene: ns.sensors.taxel_grid and sim.query("tactile_taxels") on a box resting on a pad.

pad_scene and the constants are shared with the chip test of the tactile query; keep their names and behaviour.
"""

import numpy as np
import pytest

import neuron_sim as ns

MASS = 0.5
GRAVITY = 9.81
WEIGHT = MASS * GRAVITY
SHAPE = (4, 4)
SETTLE = 1000                       # 2 s at the default 2 ms step


def pad_scene(nenv=2, device="cpu", dtype=np.float64):
    """A fixed 20 x 20 x 4 cm box pad and a free 8 cm block resting on it, settled and recomputed.

    Returns ``(sim, block)``. The block is placed 1 mm above the pad, stepped until it rests, and
    ``sim.forward()`` makes the last solved frame the resting one.
    """
    scene = ns.Scene(gravity=(0.0, 0.0, -GRAVITY))
    scene.add_box((0.2, 0.2, 0.04), name="pad", pos=(0.0, 0.0, 0.1), fixed=True)
    block = scene.add_box((0.08, 0.08, 0.08), name="block", pos=(0.0, 0.0, 0.161), mass=MASS)
    sim = scene.build(nenv=nenv, device=device, dtype=dtype)
    sim.step(SETTLE)
    sim.forward()
    return sim, block


@pytest.fixture(scope="module")
def resting():
    return pad_scene()


def test_reading_has_the_documented_shapes(resting):
    sim, _ = resting
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE)
    assert isinstance(grid, ns.sensors.TaxelGrid)
    assert grid.shape == SHAPE
    assert grid.kind == "geom"
    assert grid.area == pytest.approx((0.2 / 4) * (0.2 / 4))
    reading = sim.query("tactile_taxels", grid=grid)
    assert isinstance(reading, ns.sensors.TactileReading)
    assert reading.normal.shape == (2, *SHAPE)
    assert reading.shear.shape == (2, *SHAPE, 2)
    assert reading.pressure.shape == (2, *SHAPE)
    assert reading.total.shape == (2, 3)
    assert reading.count.shape == (2,)
    assert reading.count.dtype == np.int32


def test_normal_sum_is_the_weight(resting):
    sim, _ = resting
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE)
    reading = sim.query("tactile_taxels", grid=grid)
    assert np.all(reading.count > 0)
    assert np.all(reading.normal >= 0)
    np.testing.assert_allclose(reading.normal.sum(axis=(1, 2)), WEIGHT, rtol=5e-2)
    np.testing.assert_allclose(reading.pressure, reading.normal / grid.area)
    np.testing.assert_allclose(reading.total, np.tile([0.0, 0.0, -WEIGHT], (2, 1)), atol=5e-2 * WEIGHT)
    np.testing.assert_allclose(reading.shear, 0.0, atol=5e-2 * WEIGHT)


def test_block_presses_on_the_middle_taxels(resting):
    # The block spans (-0.04, 0.04) on a pad of (-0.1, 0.1): columns and rows 1 and 2 of a 4 x 4 grid.
    sim, _ = resting
    reading = sim.query("tactile_taxels", grid=ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE))
    middle = reading.normal[:, 1:3, 1:3]
    np.testing.assert_allclose(middle.sum(axis=(1, 2)), reading.normal.sum(axis=(1, 2)))
    assert np.all(middle > 0)


def test_env_ids_select_rows():
    sim, block = pad_scene(nenv=2)
    block.set_pos([0.5, 0.0, 1.0], env_ids=[0], zero_velocity=True)     # lift the block off the pad in env 0
    sim.forward()
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE)
    full = sim.query("tactile_taxels", grid=grid)
    assert full.count[0] == 0
    np.testing.assert_array_equal(full.normal[0], 0.0)
    assert full.count[1] > 0
    np.testing.assert_allclose(full.normal[1].sum(), WEIGHT, rtol=5e-2)

    one = sim.query("tactile_taxels", grid=grid, env_ids=[1])
    swapped = sim.query("tactile_taxels", grid=grid, env_ids=[1, 0])
    assert one.normal.shape == (1, *SHAPE)
    for name in ("normal", "shear", "pressure", "total", "count"):
        np.testing.assert_allclose(getattr(one, name)[0], getattr(full, name)[1])
        np.testing.assert_allclose(getattr(swapped, name), getattr(full, name)[[1, 0]])
