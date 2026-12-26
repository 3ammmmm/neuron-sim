"""Checkpoints through sim.tool('cloth_restart'): save matches the unit, restore writes the state back."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.core import cloth_restart
from neuron_sim.cloth.core import cloth_step_state as state
from tests.cloth.wiring.case import attached, panel

FIELDS = state.STATE + state.SCRATCH


def _current(model, sim):
    values = sim.solver('cloth').read(*FIELDS)
    return model.data_class(len(values['env_id']), np.float32, **values)


def test_cloth_restart_tool():
    model, snapshot = panel()
    sim = attached(model, snapshot)
    saved = sim.tool('cloth_restart')
    expected = cloth_restart.save(model, snapshot)
    assert saved.keys() == expected.keys()
    for name, value in expected.items():
        assert_array_equal(saved[name], value, strict=True, err_msg=name)
    sim.step(2)
    moved = _current(model, sim)
    assert not np.array_equal(moved.position, snapshot.position)
    restored = cloth_restart.restore(model, moved, saved, [2, 0], [0, 2])
    assert sim.tool('cloth_restart', saved=saved, env_ids=[2, 0], src_ids=[0, 2]) is None
    after = _current(model, sim)
    for name in FIELDS:
        assert_array_equal(getattr(after, name), getattr(restored, name), strict=True, err_msg=name)


def test_cloth_restart_refuses_extra_fields():
    model, snapshot = panel()
    sim = attached(model, snapshot, terms=(ops.Use('cloth_bend_damping', damping=.5),))
    with pytest.raises(NotImplementedError, match='cloth_applied_force'):
        sim.tool('cloth_restart')
