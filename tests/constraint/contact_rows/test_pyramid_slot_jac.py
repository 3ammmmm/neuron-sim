"""Fixed-slot rows at both NKI levels, including a per-lane change of owners."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_efc_jac import compile_program
from tests.scenarios.test_contact_slot_row_owner import contact_row_owners
from tests.constraint.contact_rows.test_pyramid_fixed_slot_dof import _compare, _slot_rows
from tests.constraint.contact_rows.test_pyramid_fixed_slot_dof import witness as witness


def references(witness):
    model, data, sources, records = witness
    numpy_ref = np.zeros_like(data.efc_J)
    mujoco_reference = np.zeros_like(numpy_ref, dtype=np.float64)
    family = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    for env, (source, candidates) in enumerate(zip(sources, records, strict=True)):
        owners = contact_row_owners(source, candidates)
        assert [record.slot for record in candidates if record.contact is None] == [env]
        for record in candidates:
            if record.contact is None:
                continue
            rows = list(record.rows)
            mujoco_reference[env, rows] = [owners[record.slot, family, offset] for offset in range(len(rows))]
            numpy_ref[env, rows] = _slot_rows(model, data, env, record.slot, data.contact_geom[env, record.slot])
    _compare(numpy_ref, mujoco_reference, data.dtype)
    return numpy_ref, mujoco_reference


@pytest.mark.parametrize('witness', [np.float64], indirect=True)
def test_double_reference(witness):
    references(witness)


@pytest.mark.simulator
@pytest.mark.parametrize('witness', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_fixed_slots(witness, nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.contact_rows import pyramid_slot_jac as _pyramid_slot_jac
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model, data, sources, records = witness
    numpy_ref, mujoco_reference = references(witness)
    group = (nenv + 127) // 128
    kernel = _pyramid_slot_jac.build(model, group)
    envs = np.arange(128 * group) % nenv % len(sources)
    fields = {name: getattr(data, name)[envs] for name in kernel.reads}
    fields['efc_J'].fill(19)
    holes = fields['contact_cand'] < 0
    fields['contact_geom'][holes] = data.contact_geom[0, 1]
    fields['contact_frame'][holes] = data.contact_frame[0, 1]
    fields['contact_dist'][holes] = -1
    numpy_ref, mujoco_reference = numpy_ref[envs[:nenv]], mujoco_reference[envs[:nenv]]
    if nenv > 1:
        lane = nenv - 1
        assert envs[lane] == 0
        hole, selected, neighbor = records[0]
        pair = np.array([hole.geom[1], neighbor.geom[1]])
        fields['contact_geom'][lane, selected.slot] = pair
        source = copy(sources[0])
        source.contact[selected.contact].geom[:] = pair
        mujoco.mj_makeConstraint(source.model, source)
        rows = list(selected.rows)
        mujoco_reference[lane, rows] = source.efc_J.reshape(-1, model.nv)[list(selected.source_rows)]
        numpy_ref[lane, rows] = _slot_rows(model, data, 0, selected.slot, pair)
        np.testing.assert_array_equal(np.flatnonzero((mujoco_reference[lane] != mujoco_reference[0]).any(axis=1)), rows)

    args = tuple(field.reshape(shape) for field, shape in zip(fields.values(), kernel.shapes, strict=True))
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if compiled:
        result, seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel.function)(*args)
    actual = result.reshape(-1, *data.efc_J.shape[1:])[:nenv]
    _compare(actual, mujoco_reference, data.dtype)
    floor, tol = metrics.Tolerances.load().lookup('constraint_contact_pyramidal', 'efc_J', 'kernel')
    for _label, ref in [('reference', numpy_ref), ('C', mujoco_reference)]:
        report = metrics.check_array('efc_J', actual, ref, floor, tol, np.float32)
        assert report.ok, report.line()
        np.testing.assert_array_equal(np.sign(actual), np.sign(ref))


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_angular_and_inactive(compiled, tmp_path):
    from neuron_sim.constraint.contact_rows import pyramid_slot_jac as _pyramid_slot_jac
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
      <body><freejoint/><geom name="ball" size=".25"/></body>
      <body><joint type="slide" frictionloss="1"/><geom size=".1" contype="0" conaffinity="0"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball" condim="6" margin=".03125" gap=".125"
      friction=".5 .75 .25 .125 .0625"/></contact></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    states = [mujoco.MjData(mjm) for _ in range(3)]
    for state, height in zip(states, (.1875, .28125, 1.), strict=True):
        state.qpos[2] = height
        mujoco.mj_forward(mjm, state)
    data = loader.put_data(mjm, states, model, np.float32)
    own = make_constraint_layout(model).efc_type == ConstraintType.CONTACT_PYRAMIDAL
    assert own.sum() == 10 and (~own).any()
    assert data.contact_cand[:, 0].tolist() == [0, 0, -1]
    assert data.contact_dist[1, 0] == data.contact_includemargin[1, 0]
    expected = np.full(data.efc_J.shape, 19.)
    expected[:, own] = 0
    contact = states[0].contact[0]
    expected[0, own] = states[0].efc_J.reshape(-1, model.nv)[contact.efc_address:contact.efc_address + 10]
    data.efc_J.fill(19)
    kernel = _pyramid_slot_jac.build(model)
    if compiled:
        result, _, _ = compile_program(kernel, next(kernel.batches(data)), tmp_path)
        actual = result.reshape(-1, *expected.shape[1:])[:data.nenv]
    else:
        with _testing.simulator_only():
            actual = kernel.simulate(data).efc_J
    _compare(actual, expected, np.float32)
