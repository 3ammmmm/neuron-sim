"""tactile_taxels as a query: a box of known mass resting on a fixed box pad."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

MASS = 0.5
GRAVITY = 9.81
WEIGHT = MASS * GRAVITY

XML = f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <geom name="pad" type="box" size="0.1 0.1 0.02"/>
      <site name="skin" type="box" size="0.1 0.1 0.02"/>
    </body>
    <body name="block" pos="0 0 0.161">
      <freejoint/>
      <geom name="block" type="box" size="0.04 0.04 0.04" mass="{MASS}"/>
      <site name="sole" type="box" size="0.05 0.05 0.04"/>
    </body>
  </worldbody>
</mujoco>
"""


# The same pad and block, plus a floor with a heavy free rock on it away from the pad: contacts of the scene
# that are not the pad's.
FLOOR_XML = XML.replace("<worldbody>", """<worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="rock" pos="0.6 0 0.05">
      <freejoint/>
      <geom name="rock" type="box" size="0.05 0.05 0.05" mass="20"/>
    </body>""")


@pytest.fixture(scope="module")
def resting():
    """Two environments, stepped until the block rests on the pad, then recomputed into one solved frame."""
    sim = ns.Sim(XML, 2, "cpu", np.float64)
    sim.step(1000)
    sim.forward()
    return sim


def test_resting_block_weighs_on_the_pad(resting):
    grid = ns.sensors.taxel_grid(resting, geom="pad", shape=(3, 3))
    reading = resting.query("tactile_taxels", grid=grid)
    assert isinstance(reading, ns.sensors.TactileReading)
    assert reading.normal.shape == (2, 3, 3) and reading.shear.shape == (2, 3, 3, 2)
    assert np.all(reading.count > 0)
    assert_allclose(reading.normal.sum(axis=(1, 2)), WEIGHT, rtol=5e-2)
    assert_allclose(reading.pressure, reading.normal / grid.area)
    assert_allclose(reading.total, np.tile([0.0, 0.0, -WEIGHT], (2, 1)), atol=5e-2 * WEIGHT)
    assert np.all(reading.normal >= 0)
    # The block's corners sit at (+-0.04, +-0.04): on the corner taxels of a 3 x 3 grid over (+-0.1, +-0.1).
    corners = reading.normal[:, [0, 0, 2, 2], [0, 2, 0, 2]]
    assert np.all(corners > 0)
    assert_allclose(corners.sum(axis=1), reading.normal.sum(axis=(1, 2)))


def test_spread_keeps_the_weight(resting):
    grid = ns.sensors.taxel_grid(resting, geom="pad", shape=(3, 3))
    binned = resting.query("tactile_taxels", grid=grid)
    spread = resting.query("tactile_taxels", grid=grid, spread=0.05)
    assert_allclose(spread.normal.sum(axis=(1, 2)), binned.normal.sum(axis=(1, 2)), rtol=1e-9)
    assert_allclose(spread.total, binned.total)
    assert np.all(spread.normal[:, 1, 1] > 0)


def test_env_ids_select_rows(resting):
    grid = ns.sensors.taxel_grid(resting, geom="pad", shape=(3, 3))
    full = resting.query("tactile_taxels", grid=grid)
    one = resting.query("tactile_taxels", grid=grid, env_ids=[1])
    assert one.normal.shape == (1, 3, 3)
    for name in ("normal", "shear", "pressure", "total", "count"):
        assert_allclose(getattr(one, name)[0], getattr(full, name)[1])


def test_site_grid_reads_the_body_geoms(resting):
    geom = resting.query("tactile_taxels", grid=ns.sensors.taxel_grid(resting, geom="pad", shape=(3, 3)))
    site_grid = ns.sensors.taxel_grid(resting, site="skin", shape=(3, 3))
    assert site_grid.geoms == (resting.names("geom").index("pad"),)
    site = resting.query("tactile_taxels", grid=site_grid)
    assert_allclose(site.normal, geom.normal, atol=1e-9)
    assert_allclose(site.total, geom.total, atol=1e-9)
    assert_array_equal(site.count, geom.count)


def test_bottom_face_reads_nothing(resting):
    grid = ns.sensors.taxel_grid(resting, geom="pad", shape=(2, 2), face="-z")
    reading = resting.query("tactile_taxels", grid=grid)
    assert_array_equal(reading.count, [0, 0])
    assert np.all(reading.normal == 0)


def test_block_sole_feels_the_pad(resting):
    # The block is the other geom of each contact: its force is the pad's, negated.
    grid = ns.sensors.taxel_grid(resting, site="sole", shape=(2, 2), face="-z")
    assert grid.geoms == (resting.names("geom").index("block"),)
    reading = resting.query("tactile_taxels", grid=grid)
    assert_allclose(reading.normal.sum(axis=(1, 2)), WEIGHT, rtol=5e-2)
    assert_allclose(reading.total, np.tile([0.0, 0.0, WEIGHT], (2, 1)), atol=5e-2 * WEIGHT)


def test_errors(resting):
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(resting, geom="pad", site="skin")
    with pytest.raises(InvalidArgumentError):
        ns.sensors.taxel_grid(resting)
    with pytest.raises(InvalidTypeError):
        resting.query("tactile_taxels", grid="pad")


def test_capacity_counts_only_the_pad_contacts():
    sim = ns.Sim(FLOOR_XML, 1, "cpu", np.float64)
    sim.step(1000)
    sim.forward()
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=(3, 3))
    full = sim.query("tactile_taxels", grid=grid)
    pads = int(full.count[0])
    assert pads > 0
    assert int(sim.query("contact_report").count[0]) > pads      # the rock on the floor adds other contacts
    capped = sim.query("tactile_taxels", grid=grid, capacity=pads)
    assert_array_equal(capped.count, full.count)
    assert_allclose(capped.normal, full.normal)
    assert_allclose(capped.total, full.total)
    assert_array_equal(sim.query("tactile_taxels", grid=grid, capacity=1).count, [1])
    none = sim.query("tactile_taxels", grid=grid, capacity=0)
    assert_array_equal(none.count, [0])
    assert np.all(none.normal == 0)


def test_capacity_errors(resting):
    grid = ns.sensors.taxel_grid(resting, geom="pad", shape=(3, 3))
    with pytest.raises(InvalidArgumentError):
        resting.query("tactile_taxels", grid=grid, capacity=-1)
    with pytest.raises(InvalidTypeError):
        resting.query("tactile_taxels", grid=grid, capacity=1.5)
