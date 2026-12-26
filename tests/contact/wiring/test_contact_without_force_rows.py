"""contact_without_force_rows as a query on a stepped box stack, against the contact_force reference."""

import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.contact.wiring import _state
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim


def stack(device, index=0, steps=15):
    """Two environments of the box stack, the second pushed, stepped ``steps`` times.

    The boxes start 1 mm above the floor and 2 mm above each other, so the first contacts appear at step 8 (the
    bottom box on the floor) and the second box lands at step 14; 15 steps of 2 ms give both environments 9
    contacts, as MuJoCo does. Five steps, the old default, leave every box in the air.
    """
    sim = Sim(neuron_sim.asset('boxstack', index), nenv=2, device=device)
    sim.reset(env_ids=[1], keyframe=1)
    sim.step(steps)
    return sim


def solved(sim, *names):
    """A host batch of the state in which ``efc_force`` is zero on inactive rows."""
    data = _state.batch(sim, 'efc_active', 'efc_force', *names)
    data.efc_force = np.where(data.efc_active, data.efc_force, 0).astype(data.efc_force.dtype)
    return data


def test_contact_without_force_rows_needs_a_kernel_device():
    with pytest.raises(ops.DeviceUnavailable):
        stack('reference').query('contact_without_force_rows')


@pytest.mark.simulator
@pytest.mark.parametrize('index', [0, 1], ids=['pyramidal', 'elliptic'])
def test_contact_without_force_rows_query(index):
    from tests.support.mujoco_reference.kernel_compare import metrics

    sim = stack('sim', index)
    actual = sim.query('contact_without_force_rows')
    data = solved(sim, 'contact_cand', 'contact_friction')
    want = ops.reference('contact_force')(sim._model, data)
    codes = data.contact_cand
    address = np.broadcast_to(make_constraint_layout(sim._model).contact_efc_address, codes.shape)
    live = (codes >= 0) & (address >= 0)
    live &= np.take_along_axis(data.efc_active, np.maximum(address, 0), axis=1)
    assert np.any(live)
    np.testing.assert_array_equal(actual['geometry_valid'][..., 0], (codes >= 0).astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual['row_valid'][..., 0], live.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual['row_index'][..., 0][live], address[live])
    np.testing.assert_array_equal(actual['row_index'][~live], -1)
    force = actual['contact_force']
    assert force.dtype == np.float32 and force.shape == want.shape
    np.testing.assert_array_equal(force[~live], 0)
    owned, valid = actual['row_index'], actual['row_valid'] == 1
    rows = np.take_along_axis(data.efc_force, np.maximum(owned, 0).reshape(len(owned), -1), axis=1)
    scale = np.where(valid, np.abs(rows.reshape(owned.shape)), 0).sum(-1) * max(1., data.contact_friction.max())
    error = np.abs(force.astype(np.float64) - want)
    assert np.all(error[live] <= metrics.contact_force_tol('kernel') * scale[live, None])
