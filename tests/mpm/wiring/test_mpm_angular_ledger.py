"""Angular momentum ledger of the last MPM step through ``sim.query``."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_mpm_domain_transfer import _wide_sim, _wide_values
from tests.mpm.wiring.test_mpm_grid_recenter import GRID as RECENTER_GRID
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

REFERENCE = np.array([.25, .5, 0], np.float32)


def _start(sim):
    return sim.solver('mpm').read('particle_position', 'particle_velocity', 'affine')


def test_query_matches_operator():
    sim, _ = scene_sim()
    start = _start(sim)
    sim.step()
    frame = sim.solver('mpm').read()
    ledger = sim.query('mpm_angular_ledger', reference=REFERENCE, start=start)
    nenv = len(frame['particle_valid'])
    expected = ops.reference('mpm_angular_ledger')(
        start['particle_position'], frame['particle_mass'], start['particle_velocity'], start['affine'],
        frame['particle_valid'], np.zeros(frame['particle_valid'].shape, np.int32), frame['node_index'],
        frame['weight'], frame['neighbor_valid'], frame['grid_position'], frame['grid_momentum'],
        frame['grid_mass'][..., None] * frame['grid_velocity'], REFERENCE, np.zeros((nenv, 3), np.float32))
    for actual, target in zip(ledger.total, expected.total, strict=True):
        assert_array_equal(actual, target)
    for actual, target in zip(ledger.particle, expected.particle, strict=True):
        assert_array_equal(actual, target)


def test_pic_transfer_conserves_angular_momentum():
    """Without an affine field the step's particle-to-grid transfer carries the particles' angular momentum."""
    sim, state = scene_sim()
    sim.solver('mpm').write(affine=np.zeros_like(state['affine']))
    start = _start(sim)
    sim.step()
    total = sim.query('mpm_angular_ledger', reference=REFERENCE, start=start).total
    scale = np.abs(total.grid_before).max()
    assert scale > 0
    assert_allclose(total.transfer_error, 0, atol=64 * np.finfo(np.float32).eps * scale)


def test_start_is_required():
    sim, _ = scene_sim()
    sim.step()
    with pytest.raises(ValueError, match='start'):
        sim.query('mpm_angular_ledger', reference=REFERENCE, start={})


def test_moved_grid_refused():
    # The recentred window needs four nodes on axis 1 for these particles, as in test_mpm_grid_recenter.
    sim = _wide_sim(27, RECENTER_GRID)
    sim.attach(ns.mpm.Options(state=_wide_values(27, RECENTER_GRID), transfer='mpm_grid_recenter'))
    start = _start(sim)
    sim.step()
    with pytest.raises(NotImplementedError, match='mpm_grid_recenter'):
        sim.query('mpm_angular_ledger', reference=REFERENCE, start=start)
