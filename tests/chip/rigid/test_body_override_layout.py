"""Trainium: the resident mass matrix moves to the full layout when the centre-of-mass pass is declared."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
from neuron_sim.runtime import layout
from tests.rigid.core.test_body_override_com_pos_layout import LONE, _expected_mass, _pose

pytestmark = pytest.mark.chip


def test_resident_mass_matrix_takes_the_full_layout():
    """A simple body's centre of mass moved through the override gives the mass matrix of the compiled model."""
    centre = (.02, -.01, .1)
    sim = ns.Sim(LONE.format(simple='', pos='0 0 0'), 2, 'trainium', np.float32,
                 options=[ns.rigid.Options(body_override=True)])
    assert sim.mjmodel.dof_simplenum.any() and sim._model.nC == 21
    assert sim._data.fields['M'][0] == (21,) and sim._data.fields['qLD'][0] == (21,)
    solver = sim.solver('rigid')
    tables = solver.read(*OVERRIDES)
    tables['body_ipos'][:, 1] = centre
    solver.write(**tables)
    qpos, mass = _pose(sim)
    expected = _expected_mass(centre, qpos)
    for row in mass:
        np.testing.assert_allclose(row, expected, rtol=1e-4, atol=1e-5)
    sim.reset()
    assert layout.table(None)['M'].get(sim._model, sim.read('M')['M']).shape == (2, 6, 6)
