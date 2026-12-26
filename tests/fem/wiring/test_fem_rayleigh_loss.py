"""fem_rayleigh_loss as a term: its damping force enters the next FEM advance as external force."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_rayleigh_loss_before_step(monkeypatch):
    mesh, data = _case()
    alpha, beta = np.float32(.5), np.float32(.25)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_rayleigh_loss', alpha=alpha, beta=beta),)))
    entry = sim.solver('fem').read()
    seen = []
    original = launcher.run_plan

    def run_plan(model, batch, **kwargs):
        seen.append(batch.external_force.copy())
        return original(model, batch, **kwargs)

    monkeypatch.setattr(launcher, 'run_plan', run_plan)
    sim.step()
    expected = ops.reference('fem_rayleigh_loss')(
        mesh.reference, mesh.tets, entry['velocity'], entry['density'], mesh.lame_lambda[mesh.material_index],
        mesh.lame_mu[mesh.material_index], alpha, beta, entry['valid'], entry['fixed'])
    assert len(seen) == 1
    assert np.abs(expected.nodal_force).max() > 0
    assert_array_equal(seen[0], entry['external_force'] + expected.nodal_force)
    assert not sim.solver('fem').read('external_force')['external_force'].any()
