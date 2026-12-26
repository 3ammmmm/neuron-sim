"""First solved frames and row ownership probes for the contact-frame decoder.
"""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.cases.cases import CASES
from tests.contact.core.test_contact_force_rows import _snapshot
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.core.test_contact_force import _scene


@pytest.fixture
def reference():
    from tests.support.mujoco_reference.kernel_compare import metrics, mjref

    return metrics, mjref


def _frame(recipe, dtype, reference):
    metrics, mjref = reference
    mjm, source, model, data, records = _snapshot(recipe, dtype, metrics)
    contacts = mjref.contacts(mjm, source)
    match = metrics.match_contacts(
        mjm, [contacts], loader.get_data(model, data), 'contact_assemble',
        metrics.Tolerances.load().for_model(recipe.xml.split('/')[0]),
        'float64' if dtype == np.float64 else 'kernel', dtype, params=True, pointwise=dtype == np.float64,
        replay=[metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, contacts)])
    for result in match.results:
        assert result.ok, result.line()
    starts = make_constraint_layout(model).contact_efc_address
    for index, slot, fixed, _ in records.values():
        assert match.slot_to_mj[0].get(slot) == index or (
            dtype == np.float32 and slot in match.loose_slots[0] and index in match.loose_mj[0])
        contact = source.contact[index]
        assert contact.adhesion == 0 and fixed.start == starts[slot]
        np.testing.assert_array_equal(data.contact_friction[0, slot], contact.friction.astype(dtype))
    source.efc_force[:] = source.efc_force.astype(dtype)
    source.contact.friction[:] = source.contact.friction.astype(dtype)
    return mjm, source, model, data, list(records.values())


def _check(metrics, mjm, source, actual, ids, slots, level, numpy_ref=None):
    result = metrics.check_contact_force(mjm, source, actual[list(slots)], level, ids=ids)
    assert result.ok, result.line()
    for index, slot in zip(ids, slots, strict=True):
        want = np.empty(6)
        mujoco.mj_contactForce(mjm, source, index, want)
        reference, scale = metrics.contact_force_terms(mjm, source, index)
        np.testing.assert_array_equal(want, reference)
        if numpy_ref is not None:
            error = metrics.contact_force_error(actual[slot], numpy_ref[slot], scale)
            assert error <= metrics.contact_force_tol('kernel', ref32=True)
    np.testing.assert_array_equal(np.delete(actual, slots, axis=0), 0)


@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
def test_double_frame(recipe, reference):
    mjm, source, model, data, records = _frame(recipe, np.float64, reference)
    ids, slots, _, _ = zip(*records, strict=True)
    _check(reference[0], mjm, source, contact_force(model, data)[0], ids, slots, 'float64')


def _run(kernel, fields, nenv, backend, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.pad(np.arange(nenv), (0, 128 * kernel.G - nenv))
    args = [fields[name][lanes].astype(dtype).reshape(shape)
            for name, dtype, shape in zip(kernel.reads, kernel.dtypes, kernel.shapes, strict=True)]
    if backend == 'trn2':
        actual, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    assert actual.dtype == np.float32 and actual.shape == (128, kernel.G, fields['contact_dim'].shape[1], 6)
    return actual.reshape(len(lanes), -1, 6)[:nenv]


def _fields(model, data):
    from neuron_sim.sensors.contact import first_contact_wrench as device

    fields = {name: getattr(data, name).copy() for name in device.BINDING.reads if name != 'efc_address'}
    starts = make_constraint_layout(model).contact_efc_address
    fields['efc_address'] = np.where(data.efc_active[:, starts], starts, -1)
    return fields


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_first_frame(recipe, backend, nenv, reference, tmp_path):
    from neuron_sim.sensors.contact import first_contact_wrench as device

    metrics, _ = reference
    mjm, source, model, data, records = _frame(recipe, np.float32, reference)
    ids, slots, spans, _ = zip(*records, strict=True)
    target = source.contact[ids[-1]]
    assert spans[-1].stop - spans[-1].start == 4
    if len(ids) > 1:
        assert slots[-1] != spans[-1].start and not np.array_equal(records[0][-1], records[-1][-1])
    fields = {name: np.repeat(value, nenv, axis=0) for name, value in _fields(model, data).items()}
    order = np.arange(fields['contact_dim'].shape[1])
    order[[slots[-1], -1]] = order[[-1, slots[-1]]]
    cases = []
    for probe in range(min(nenv, 7)):
        if probe == 6:
            fields['contact_cand'][probe::7, list(slots[:-1])] = -1
            fields['efc_address'][probe::7, slots[-1]] = -1
            cases.append(None)
            continue
        state = copy.copy(source)
        rows = data.efc_force.copy()
        if 2 <= probe <= 5:
            offset = probe - 2
            state.efc_force[target.efc_address + offset] += 32
            rows[0, spans[-1].start + offset] = state.efc_force[target.efc_address + offset]
            state.efc_force[:] = state.efc_force.astype(np.float32)
        numpy_ref = contact_force(model, data.replace(efc_force=rows))[0]
        _check(metrics, mjm, state, numpy_ref, ids, slots, 'float32')
        fields['efc_force'][probe::7] = rows
        if probe:
            for name, field in fields.items():
                if name != 'efc_force':
                    field[probe::7] = field[probe, order]
            moved = (*slots[:-1], len(order) - 1)
            if len(ids) > 1:
                assert moved[-1] - moved[0] > 1
            cases.append((state, moved, numpy_ref[order]))
        else:
            cases.append((state, slots, numpy_ref))
    kernel = device.build(model, (nenv + 127) // 128)
    actual = _run(kernel, fields, nenv, backend, tmp_path)
    for env, output in enumerate(actual):
        case = cases[env % 7]
        if case is None:
            np.testing.assert_array_equal(output, 0)
        else:
            state, active, numpy_ref = case
            _check(metrics, mjm, state, output, ids, active, 'kernel', numpy_ref)


@pytest.mark.simulator
def test_slot_number_is_not_row_address(reference, tmp_path):
    from neuron_sim.sensors.contact import first_contact_wrench as device

    recipe = next(case for case in CASES if case.xml.startswith('humanoid/') and
                  case.solver == mujoco.mjtSolver.mjSOL_CG)
    mjm, source, model, data, records = _frame(recipe, np.float32, reference)
    ids, slots, _, _ = zip(*records, strict=True)
    assert len(slots) >= 2
    fields = _fields(model, data)
    fields['efc_address'][0, slots[-1]] = slots[-1]
    actual = _run(device.build(model), fields, 1, 'nki', tmp_path)[0]
    for index, slot in zip(ids, slots, strict=True):
        result = reference[0].check_contact_force(mjm, source, actual[[slot]], 'kernel', ids=[index])
        assert result.ok == (slot != slots[-1]), result.line()


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_all_dimensions(cone, backend, reference, tmp_path):
    from neuron_sim.sensors.contact import first_contact_wrench as device

    mjm = _scene(cone)
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    source.efc_force[:] = np.arange(1, source.nefc + 1) ** 2
    data = loader.put_data(mjm, [source], model, np.float32)
    assert set(source.contact.dim) == {1, 3, 4, 6}
    slots = [np.flatnonzero((data.contact_geom[0] == contact.geom).all(axis=1)).item() for contact in source.contact]
    assert len(slots) == data.contact_dim.shape[1]
    actual = _run(device.build(model), _fields(model, data), 1, backend, tmp_path)
    _check(reference[0], mjm, source, actual[0], range(source.ncon), slots, 'kernel', contact_force(model, data)[0])
