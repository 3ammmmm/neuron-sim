"""A fem write that refuses one field stores none: ``acceleration`` stays as it was next to a bad other field."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal


def _attached():
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from tests.fem.core.test_fem_step_state import _case
    from tests.fem.core.test_step_fem_behaviour import XML

    model, data = _case(2)
    sim = Sim(XML, 2, 'reference')
    sim.attach(ns.fem.Options(model, data))
    return sim


@pytest.mark.parametrize('name', ['temperature', 'velocity'])
def test_acceleration_is_kept_when_another_field_is_refused(name):
    sim = _attached()
    solver = sim.solver('fem')
    before = solver.read('acceleration', name)
    with pytest.raises(ValueError, match=f'{name}: expected shape'):
        solver.write(acceleration=np.zeros_like(before['acceleration']), **{name: before[name].astype(np.float64)})
    after = solver.read('acceleration', name)
    assert_array_equal(after['acceleration'], before['acceleration'])
    assert_array_equal(after[name], before[name])
    # the same call with the right dtype stores both
    solver.write(acceleration=np.zeros_like(before['acceleration']), **{name: before[name]})
    assert_array_equal(solver.read('acceleration')['acceleration'], 0)


def test_other_fields_are_kept_when_acceleration_is_refused():
    sim = _attached()
    solver = sim.solver('fem')
    before = solver.read('acceleration', 'velocity')
    with pytest.raises(ValueError, match='acceleration must match'):
        solver.write(acceleration=before['acceleration'].astype(np.float64), velocity=np.zeros_like(before['velocity']))
    assert_array_equal(solver.read('velocity')['velocity'], before['velocity'])
