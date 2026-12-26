"""Fiber particle split through ``sim.tool``, against the operator on the same committed frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import reference as mpm_fiber_batch
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim


def _split(nenv):
    parent = np.zeros((nenv, 1), np.int32)
    count = np.full((nenv, 1), 2, np.int32)
    fraction = np.tile(np.array([.25, .75], np.float32), (nenv, 1, 1))
    offset = np.tile(np.array([[0, 0, 0], [.25, 0, 0]], np.float32), (nenv, 1, 1, 1))
    return parent, count, fraction, offset


def test_split_matches_operator_and_steps():
    sim, _ = scene_sim(fiber=True)
    sim.step()
    committed = sim.solver('mpm').read()
    plan = mpm_fiber_batch.build(sim._model, 2, np.float32)
    shape = committed['particle_valid'].shape
    expected = ops.reference('mpm_fiber_remesh')(
        plan, plan.load({name: committed[name] for name in plan.fields}), np.zeros(shape, np.int32),
        np.zeros(shape, np.float32), split=_split(2))
    result = sim.tool('mpm_fiber_remesh', split=_split(2))
    assert_array_equal(result.child_slot, expected.child_slot)
    assert not result.unhandled.any()
    frame = sim.solver('mpm').read()
    for name in plan.fields:
        if name in batch.SCRATCH:
            assert not frame[name].any()
        else:
            assert_array_equal(frame[name], getattr(expected.data, name))
    assert frame['particle_valid'][:, 2].all()
    sim.step()
    assert np.isfinite(sim.solver('mpm').read('particle_position')['particle_position']).all()


def test_needs_fibers():
    sim, _ = scene_sim()
    with pytest.raises(ValueError, match='fibers'):
        sim.tool('mpm_fiber_remesh', split=_split(2))
