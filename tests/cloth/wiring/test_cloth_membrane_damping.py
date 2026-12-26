"""cloth_membrane_damping as a term: its node force enters the cloth step through cloth_applied_force."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.cloth.wiring import case

USE = ops.Use('cloth_membrane_damping', stretch=.5, shear=.25)


def test_cloth_membrane_damping_term():
    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, uv=case.PANEL_UV, terms=(USE,))
    solver = sim.solver('cloth')
    before = solver.read()
    assert not before['cloth_applied_force'].any()
    expected = np.zeros_like(before['position'])
    for row, count in enumerate(before['count']):
        order = before['face_id'][row]
        expected[row, :count] = ops.reference('cloth_membrane_damping')(
            case.face_uv(case.PANEL_UV, model, order), before['position'][row:row + 1, :count],
            before['velocity'][row:row + 1, :count], before['faces'][row], .5, .25).node_force[0]
    assert expected.any()
    attach.call(sim, 'cloth', 'cloth_membrane_damping', OPERATORS['cloth_membrane_damping'], USE.options())
    assert_array_equal(solver.read('cloth_applied_force')['cloth_applied_force'], expected)

    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, terms=(USE,))
    _, _, plain = case.stepped(model, snapshot)
    assert not after['cloth_applied_force'].any()
    assert_allclose(after['external_force'], plain['external_force'] + expected, rtol=1e-6, atol=1e-7)
    case.check_motion(before, after)
    assert not np.array_equal(after['velocity'], plain['velocity'])


def test_cloth_uv_is_copied_at_attach():
    """Per face corner coordinates in the model dtype are copied at attach: the caller's array stays writable,
    and editing it afterwards changes neither the coordinates the term reads nor those of the step."""
    model, snapshot = case.panel()
    uv = case.PANEL_UV[model.binding.initial.faces].copy()
    sim = case.attached(model, snapshot, uv=uv, terms=(USE,))
    solver = sim.solver('cloth')
    assert uv.flags.writeable
    assert not solver.uv.flags.writeable and solver.uv is not uv
    assert_array_equal(solver.uv, uv)
    attach.call(sim, 'cloth', 'cloth_membrane_damping', OPERATORS['cloth_membrane_damping'], USE.options())
    first = solver.read('cloth_applied_force')['cloth_applied_force']
    assert first.any()
    uv[:] = uv[:, ::-1] * 2
    solver.write(cloth_applied_force=np.zeros_like(first))
    attach.call(sim, 'cloth', 'cloth_membrane_damping', OPERATORS['cloth_membrane_damping'], USE.options())
    assert_array_equal(solver.read('cloth_applied_force')['cloth_applied_force'], first)
    assert_array_equal(solver.uv, case.PANEL_UV[model.binding.initial.faces])
