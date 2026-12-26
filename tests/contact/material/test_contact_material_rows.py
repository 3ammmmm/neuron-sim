"""Soft-row preservation, current-frame speed floors and unchanged default assembly.
"""

import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble import static as constraint_assemble
from neuron_sim.contact.material.material_response_step import reference
from neuron_sim.contact.material.material_response_step import static as contract
from neuron_sim.runtime import loader
from tests.contact.material.test_contact_material_dispatch import LEVELS, compare, equal, execute
from tests.contact.material.test_material_response_step import NEAR, _bind, _frame
from tests.solver.core.test_iterative_step_state import assemble, scene
from tests.support.cases.material_step_reference import material_case


def frame(cone, dim):
    source, _ = material_case(np.float32, cone, (1, 1), condim=dim)
    base = loader.put_model(source)
    heights = [NEAR, NEAR, NEAR, .25, .08, NEAR, NEAR]
    _, soft, _ = _frame(source, base, np.float32, heights, [-2, -1, .5, -2, -.125, -2, -.25])
    table = np.array([[[.25, 0], [.75, 0]]] * 7, np.float32)
    table[5] = 0
    table[6, 1, 1] = .5
    model, batch = _bind(base, soft, table, 'mean')
    return model, batch


@pytest.mark.simulator
@LEVELS
@pytest.mark.parametrize('cone,dim', [('elliptic', 1), ('elliptic', 3), ('elliptic', 4), ('elliptic', 6),
                                      ('pyramidal', 3), ('pyramidal', 4), ('pyramidal', 6)])
def test_soft_response(cone, dim, compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_rows as rows

    assert rows.BINDING is contract.RESPONSE
    model, batch = frame(cone, dim)
    current = reference.run(model, batch)
    current.efc_active[1] = False
    out = execute(rows, model, current, compiled, tmp_path, monkeypatch)
    compare(contract.RESPONSE, out, reference.apply_response(model, current))
    equal(out.efc_aref[1:], batch.efc_aref[1:])
    before, after = batch.efc_aref[0], out.efc_aref[0]
    assert after[0] > before[0]
    if cone == 'pyramidal':
        equal((after[::2] + after[1::2]) * .5, 384)
        assert np.any(before[::2] != before[1::2])
    else:
        equal(after[0], 384)
        equal(after[1:], before[1:])


@pytest.mark.simulator
@LEVELS
def test_noncontact_and_tail(compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch
    from neuron_sim.contact.material import contact_material_rows as rows

    state = assemble(scene(dim=1), [[.21875, .5, .1875]] * 129, np.float32, [[-2, -3, -4]] * 129)
    table = np.array([[[.25, 0], [.75, 0], [.5, 0], [1, 0]]] * 129, np.float32)
    table[-1, 3, 0] = .25
    model, batch = _bind(state.model, state.data, table, 'mean')
    current = execute(dispatch, model, batch, compiled, tmp_path, monkeypatch)
    expected = reference.run(model, batch)
    compare(contract.BINDING, current, expected)
    out = execute(rows, model, current, compiled, tmp_path, monkeypatch)
    compare(contract.RESPONSE, out, reference.apply_response(model, expected))
    equal(out.efc_aref[:, :3], batch.efc_aref[:, :3])
    equal(out.efc_aref[[0, 128], 3:], [[52, 24], [40, 24]])


@pytest.mark.simulator
@LEVELS
def test_single_consumption(compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch
    from neuron_sim.contact.material import contact_material_rows as rows

    model, batch = frame('pyramidal', 3)
    current = execute(dispatch, model, batch, compiled, tmp_path, monkeypatch)
    out = execute(rows, model, current, compiled, tmp_path, monkeypatch)
    expected = reference.assemble(model, batch)
    compare(contract.BINDING, out, expected)
    compare(contract.RESPONSE, out, expected)
    repeated = execute(rows, model, out, compiled, tmp_path / 'again', monkeypatch)
    equal(repeated.efc_aref, out.efc_aref)


@pytest.mark.simulator
def test_nki_assembly():
    from neuron_sim.contact.material import contact_material_rows as rows
    from tests.support import kernel_contract_checks as _testing

    model, batch = frame('pyramidal', 3)
    expected = reference.assemble(model, batch)
    with _testing.simulator_only():
        out = rows.assemble(model, batch.replace(efc_aref=np.zeros_like(batch.efc_aref)))
    compare(contract.BINDING, out, expected)
    compare(contract.RESPONSE, out, expected)


@pytest.mark.simulator
def test_nki_disabled():
    from neuron_sim.contact.material import contact_material_dispatch as dispatch
    from neuron_sim.contact.material import contact_material_rows as rows
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    source, _ = material_case(np.float32)
    model = loader.put_model(source)
    data, _, _ = _frame(source, model, np.float32, [NEAR], [-2])
    assert dispatch.run(model, data) is rows.apply_response(model, data) is data
    with _testing.simulator_only():
        expected, _ = _conv.run_segment(model, data, 'constraint_assemble')
        actual = rows.assemble(model, data)
    for name in constraint_assemble.BINDING.writes:
        equal(getattr(actual, name), getattr(expected, name))
