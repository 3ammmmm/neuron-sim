"""cloth_rigid_coupling selected as the exchange of the cloth-rigid link, against the reference on the same state."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case, _start
from tests.coupling.wiring.test_cable_rigid_heat import build


def record(monkeypatch, name, function=None):
    """Record every call of one reference function of ``name`` (positional and keyword arguments)."""
    module = ops.locate(name, 'reference')
    function = function or ops.get(name).default_reference
    original = getattr(module, function)
    calls = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, function, spy)
    return calls, original


@pytest.mark.simulator
def test_cloth_rigid_coupling(monkeypatch):
    calls, original = record(monkeypatch, 'cloth_rigid_coupling')
    mesh, frames = _case(3, True)
    start = partial(_start, 'reference', mesh, frames[0])
    plain = build(cloth_rigid_step, ('cloth', 'rigid'), start)
    coupled = build(cloth_rigid_step, ('cloth', 'rigid'), start, variant='cloth_rigid_coupling')
    plain.step()
    coupled.step()
    names = ('exchange_active_id', 'exchange_point_force', 'exchange_target_position', 'exchange_node_force',
             'cloth_position', 'cloth_velocity', 'qfrc_coupling')
    actual = coupled.solver('coupling').read(*names)
    linked = [env for env in range(3) if np.any(actual['exchange_active_id'][env] >= 0)]
    assert linked and len(calls) == len(linked)
    for env, (args, kwargs) in zip(linked, calls, strict=True):
        expected = original(*args, **kwargs)
        rows = np.flatnonzero(actual['exchange_active_id'][env] >= 0)
        assert_array_equal(actual['exchange_point_force'][env, rows], expected.attachment.point_force[0])
        assert_array_equal(actual['exchange_target_position'][env, rows], expected.target_position[0])
        assert_array_equal(actual['exchange_node_force'][env], expected.attachment.node_force[0])
    loads = plain.solver('coupling').read(*names)
    for name in names:
        assert_allclose(actual[name], loads[name], rtol=1e-5, atol=1e-6, err_msg=name)
