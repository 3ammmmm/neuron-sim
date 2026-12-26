"""fem_region_pressure as a term: its volume-penalty force enters the next FEM advance as external force."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_region_pressure_before_step(monkeypatch):
    mesh, data = _case()
    region, bulk = np.array([0, 1], np.int32), np.array([5, 3], np.float32)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_region_pressure', region=region, bulk=bulk),)))
    entry = sim.solver('fem').read()
    seen = []
    original = launcher.run_plan

    def run_plan(model, batch, **kwargs):
        seen.append(batch.external_force.copy())
        return original(model, batch, **kwargs)

    monkeypatch.setattr(launcher, 'run_plan', run_plan)
    sim.step()
    expected = ops.reference('fem_region_pressure')(mesh.reference, mesh.tets, entry['position'], region, bulk,
                                                    entry['valid'])
    assert len(seen) == 1
    assert np.abs(expected.nodal_force).max() > 0
    assert_array_equal(seen[0], entry['external_force'] + expected.nodal_force)
    assert not sim.solver('fem').read('external_force')['external_force'].any()
