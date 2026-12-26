"""mpm_rigid_coupling selected as the exchange stage of the mpm-rigid link, against the reference on the same
state."""

from functools import partial

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import _sim
from tests.coupling.wiring.test_cable_rigid_heat import build
from tests.coupling.wiring.test_cloth_rigid_coupling import record


def test_mpm_rigid_coupling(monkeypatch):
    calls, original = record(monkeypatch, 'mpm_rigid_coupling')
    start = partial(_sim, 'reference', 'support', 3)
    plain = build(mpm_rigid_step, ('mpm', 'rigid'), start)
    coupled = build(mpm_rigid_step, ('mpm', 'rigid'), start, variant='mpm_rigid_coupling')
    plain.step()
    coupled.step()
    assert calls
    names = ('grid_velocity', 'impulse', 'reaction', 'body_impulse', 'particle_position', 'particle_velocity',
             'merged_impulse', 'qfrc_coupling')
    actual = coupled.solver('coupling').read(*names, 'grid_origin', 'grid_spacing')
    geometry = np.concatenate((actual['grid_origin'], actual['grid_spacing']), axis=1)
    groups = [np.flatnonzero((geometry == key).all(axis=1)) for key in np.unique(geometry, axis=0)]
    assert len(calls) == len(groups)
    for rows, (args, kwargs) in zip(groups, calls, strict=True):
        expected = original(*args, **kwargs)
        assert_array_equal(actual['grid_velocity'][rows], expected.grid_velocity)
        assert_array_equal(actual['impulse'][rows], expected.grid_impulse)
        assert_array_equal(actual['body_impulse'][rows], expected.body_impulse)
    loads = plain.solver('coupling').read(*names)
    for name in names:
        assert_allclose(actual[name], loads[name], rtol=1e-5, atol=1e-6, err_msg=name)
