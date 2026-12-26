"""The query ``sph_step_budget`` against the operator on the inputs of the current frame."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_heat_transport import CONFIG, _sim


def test_step_budget_query():
    sim = _sim()
    sim.step()
    actual = sim.query('sph_step_budget', max_substeps=2)
    fields = frame(sim)
    nenv, nparticle = fields['mass'].shape
    active = fields['active']
    relative = np.zeros((nenv, nparticle), np.float32)
    for env, slot in zip(*np.nonzero(fields['pair_valid']), strict=True):
        first, second = fields['pair'][env, slot]
        speed = np.linalg.norm(fields['vel'][env, first] - fields['vel'][env, second])
        relative[env, first] = max(relative[env, first], speed)
        relative[env, second] = max(relative[env, second], speed)
    force = np.linalg.norm(fields['total_force'], axis=-1)
    acceleration = np.where(active, force / np.where(active, fields['mass'], 1), 0)
    kinematic = np.where(active, np.float32(CONFIG.viscosity) / np.where(active, fields['density'], 1), 0)
    sound = np.where(active, np.sqrt(fields['material_params'][..., 1]), 0)
    length = np.repeat(fields['support'][:, None], nparticle, axis=1)
    dt = sim.solver('sph').read('dt')['dt']
    expected = ops.reference('sph_step_budget')(length, sound, relative, acceleration.astype(np.float32),
                                                kinematic.astype(np.float32), active, dt, 2)
    assert np.isfinite(expected['dt_limit']).all() and (expected['substeps'] >= 1).all()
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        if value.dtype.kind == 'f':
            assert_allclose(actual[name], value, rtol=1e-6, err_msg=name)
        else:
            assert_array_equal(actual[name], value, err_msg=name)


def test_step_budget_query_without_budget():
    sim = _sim()
    sim.step()
    planned = sim.query('sph_step_budget')
    budgeted = sim.query('sph_step_budget', max_substeps=0)
    assert not planned['over_budget'].any()
    assert budgeted['over_budget'].all()
    for name, value in budgeted.items():
        if name != 'over_budget':
            assert_array_equal(planned[name], value, err_msg=name)
