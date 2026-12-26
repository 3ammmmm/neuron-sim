"""Taxel readings on a NeuronCore: the block resting on the pad, against the host simulation."""

import numpy as np
import pytest

import neuron_sim as ns
from tests.api.robotics.test_tactile_query import SHAPE, WEIGHT, pad_scene

pytestmark = pytest.mark.chip

NENV = 128


def test_resting_block_on_trainium_matches_cpu():
    cpu, _ = pad_scene(nenv=1, device="cpu", dtype=np.float64)
    expected = cpu.query("tactile_taxels", grid=ns.sensors.taxel_grid(cpu, geom="pad", shape=SHAPE))

    sim, _ = pad_scene(nenv=NENV, device="trainium", dtype=np.float32)
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE)
    reading = sim.query("tactile_taxels", grid=grid)
    assert reading.normal.shape == (NENV, *SHAPE)
    assert np.all(reading.count > 0)

    sums = reading.normal.sum(axis=(1, 2))
    np.testing.assert_allclose(sums, expected.normal.sum(), rtol=5e-2)
    np.testing.assert_allclose(sums, WEIGHT, rtol=5e-2)
    np.testing.assert_allclose(reading.total, np.broadcast_to(expected.total, (NENV, 3)), atol=5e-2 * WEIGHT)


def test_env_ids_on_trainium():
    sim, _ = pad_scene(nenv=NENV, device="trainium", dtype=np.float32)
    grid = ns.sensors.taxel_grid(sim, geom="pad", shape=SHAPE)
    full = sim.query("tactile_taxels", grid=grid)
    some = sim.query("tactile_taxels", grid=grid, env_ids=[127, 5, 64])
    for name in ("normal", "shear", "pressure", "total", "count"):
        np.testing.assert_allclose(getattr(some, name), getattr(full, name)[[127, 5, 64]])
