"""The last MPM step's grid on a 2:1 finer or coarser level through ``sim.query``."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

SHAPE = np.array([3, 2, 2])


@pytest.mark.parametrize('to_fine', [True, False])
def test_query_matches_operator(to_fine):
    sim, _ = scene_sim()
    sim.step()
    frame = sim.solver('mpm').read()
    result = sim.query('mpm_grid_transfer', to_fine=to_fine)
    target = 2 * SHAPE - 1 if to_fine else (SHAPE - 1) // 2 + 1
    momentum = frame['grid_mass'][..., None] * frame['grid_velocity']
    for row in range(len(frame['grid_mass'])):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(frame['grid_position'], SHAPE, row)
        expected = ops.reference('mpm_grid_transfer')(
            frame['grid_mass'][rows], momentum[rows], np.ones((1, SHAPE.prod()), bool),
            np.ones((1, target.prod()), bool), SHAPE, target, frame['particle_position'][rows],
            frame['particle_valid'][rows], origin, spacing / 2 if to_fine else spacing, to_fine=to_fine)
        for name, actual, value in zip(expected._fields, result, expected, strict=True):
            assert_array_equal(actual[rows], value, err_msg=name)
    moved = result.grid_mass.sum(axis=-1) + result.remaining_mass.sum(axis=-1)
    assert_allclose(moved, frame['grid_mass'].sum(axis=-1), rtol=1e-6)


def test_query_deposit_grid():
    sim, _ = scene_sim()
    sim.step()
    frame = sim.solver('mpm').read()
    result = sim.query('mpm_grid_transfer', to_fine=True, final=False)
    total = result.grid_momentum.sum(axis=1) + result.remaining_momentum.sum(axis=1)
    assert_allclose(total, frame['grid_momentum'].sum(axis=1), rtol=1e-5, atol=1e-6)
