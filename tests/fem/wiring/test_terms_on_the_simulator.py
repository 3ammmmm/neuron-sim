"""The FEM terms advance on the simulator: the advance runs on the host, the load term launches its kernel."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.fem.solver import OPERATORS
from neuron_sim.runtime import attach, launcher
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_surface_load import boundary

NAME = 'fem_surface_load'


def constants(mesh, data):
    return dict(faces=boundary(mesh, data).faces, pressure=2., traction=np.array([0, .5, 0], np.float32))


def attached(mesh, data, device, terms):
    sim = Sim(XML, data.nenv, device)
    sim.attach(fem.Options(mesh, data, terms=terms))
    return sim


@pytest.mark.simulator
def test_terms_advance_runs_on_the_host():
    mesh, data = _case()
    load = constants(mesh, data)
    term = (ops.Use(NAME, **load),)
    probe = attached(mesh, data, 'sim', term)
    attach.call(probe, 'fem', NAME, OPERATORS[NAME], load)
    force = probe.solver('fem').read('external_force')['external_force']
    assert np.any(force != 0)

    sim = attached(mesh, data, 'sim', term)
    sim.step()
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'step_fem_elastic_terms']
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('step_fem_elastic_terms', 'host'))]
    zero = (ops.Use(NAME, **dict(load, pressure=0., traction=np.zeros(3, np.float32))),)
    numpy_ref = attached(mesh, data, 'reference', zero)
    numpy_ref.solver('fem').write(external_force=force)
    numpy_ref.step()
    actual, expected = sim.solver('fem').read(), numpy_ref.solver('fem').read()
    for field in ('position', 'velocity', 'reaction'):
        assert_array_equal(actual[field], expected[field], err_msg=field)
    assert not np.any(actual['external_force'])
