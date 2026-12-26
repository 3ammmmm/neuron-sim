"""Actual assembly slots -> fixed-slot pyramid rows, independently at each level."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_assemble import reference as reference_assembly
from tests.runtime.test_boxstack_contact_trace import BOXSTACK_CASES
from tests.support.cases.cases import rebuild
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(scope='module')
def comparison():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        yield metrics, metrics.Tolerances.load().for_model('boxstack')


def entry(recipe, dtype, count):
    mjm, initial = rebuild(recipe)
    states = [initial] * count
    if count > 1:
        moving = copy(initial)
        for _ in range(100):
            mujoco.mj_step(mjm, moving)
            mujoco.mj_fwdPosition(mjm, moving)
            if len(set(map(tuple, moving.contact.geom[moving.contact.efc_address >= 0]))) >= 2:
                break
        else:
            pytest.fail('no two-pair witness on the continuation of the first step')
        assert not moving.warning.number.any()
        states[-1] = moving
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, count, dtype)
    fields = {name: np.stack([getattr(state, name) for state in states]).astype(dtype).reshape(
        getattr(data, name).shape) for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com')}
    return mjm, model, data.replace(**fields)


def c_contacts(mjm, data):
    for name in dir(mjm):
        value = getattr(mjm, name) if name.startswith(('geom_', 'pair_')) else None
        if isinstance(value, np.ndarray) and value.dtype == np.float64:
            value[:] = value.astype(data.dtype)
    contacts = []
    for env in range(data.nenv):
        state = mujoco.MjData(mjm)
        for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com'):
            dest = getattr(state, name)
            dest[:] = getattr(data, name)[env].reshape(dest.shape)
        mujoco.mj_collision(mjm, state)
        records = []
        for contact in state.contact:
            if contact.dist >= contact.includemargin:
                continue
            sides = []
            for body in mjm.geom_bodyid[contact.geom]:
                linear = np.empty((3, mjm.nv))
                mujoco.mj_jac(mjm, state, linear, None, contact.pos, body)
                sides.append(linear)
            normal = contact.frame[:3].copy()
            records.append((tuple(contact.geom), contact.pos.copy(), normal, normal @ (sides[1] - sides[0])))
        contacts.append(records)
    return contacts


def launch(kernel, args, route, folder):
    from tests.support import kernel_contract_checks as _testing

    if route == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    assert route == 'bir'
    result, _, _ = compile_program(kernel, args, folder)
    return result


def jacobian(model, slots, route, folder):
    from neuron_sim.constraint.contact_rows import pyramid_slot_jac as _pyramid_slot_jac

    kernel = _pyramid_slot_jac.build(model)
    chunks = [launch(kernel, args, route, folder / str(index)).reshape(-1, *slots.efc_J.shape[1:])
              for index, args in enumerate(kernel.batches(slots))]
    return np.concatenate(chunks)[:slots.nenv]


def run(model, data, route, folder):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    if route == 'double':
        slots = reference_assembly.run(model, data)
        rows = constraint_contact_pyramidal.run(model, slots).efc_J
    else:
        calls = []

        def assemble(leaf, *args):
            result = launch(leaf, args, route, folder / f'assembly-{len(calls)}')
            calls.append(leaf.segment)
            return result

        plan = contact_assemble.build(model)
        slots = plan.run(data, assemble)
        assert calls and calls == [leaf.segment for leaf in plan.steps] * ((data.nenv + 127) // 128)
        rows = jacobian(model, slots, route, folder / 'jac')
    return slots, rows


def match(slots, env, records, comparison, level):
    metrics, tolerances = comparison
    active = np.flatnonzero(slots.contact_cand[env] >= 0)
    assert len(active) == len(records) == slots.ncon[env] and len(active)
    np.testing.assert_array_equal(slots.contact_cand[env, active], active)
    available = set(range(len(records)))
    matched = {}
    for slot in active:
        pair = tuple(slots.contact_geom[env, slot])
        point = slots.contact_pos[env, slot]
        candidates = [index for index in available if records[index][0] == pair]
        assert candidates, f'no unmatched C contact for slot {slot}, pair {pair}'
        index = min(candidates, key=lambda idx: np.linalg.norm(point - records[idx][1]))
        _, position, normal, _ = records[index]
        for field, actual, wanted in [('contact_pos', point, position),
                                      ('contact_frame', slots.contact_frame[env, slot, 0], normal)]:
            report = metrics.check_array(field, actual, wanted, *tolerances.lookup('contact_assemble', field, level),
                                         slots.dtype)
            assert report.ok, report.line()
        matched[slot] = index
        available.remove(index)
    return matched


def normal_rows(edges):
    """The mean of each independently emitted +/- edge pair is its normal row."""
    return (edges[::2] + edges[1::2]) * .5


def check_row(normals, row, comparison, level):
    metrics, tolerances = comparison
    floor, tol = tolerances.lookup('constraint_contact_pyramidal', 'efc_J', level)
    wanted = np.broadcast_to(row, normals.shape)
    report = metrics.check_array('efc_J', normals, wanted, floor, tol, normals.dtype)
    assert report.ok, report.line()
    significant = np.abs(row) > tol * (floor + np.abs(row))
    assert significant.any()
    np.testing.assert_array_equal(np.sign(normals[:, significant]), np.sign(wanted[:, significant]))
    np.testing.assert_array_equal(normals[:, row == 0], 0)
    return report.err


@pytest.mark.simulator
@pytest.mark.parametrize('recipe', BOXSTACK_CASES, ids=lambda case: case.solver.name)
@pytest.mark.parametrize('route', ['double', pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_normal_handoff(recipe, route, comparison, tmp_path, record_property):
    count = 1 if recipe == BOXSTACK_CASES[0] else 129
    dtype = np.float64 if route == 'double' else np.float32
    mjm, model, data = entry(recipe, dtype, count)
    slots, rows = run(model, data, route, tmp_path)
    reference = c_contacts(mjm, data)
    layout = make_constraint_layout(model)
    level = 'float64' if route == 'double' else 'kernel'
    if route != 'double':
        reference_slots = reference_assembly.run(model, data)
        reference_rows = constraint_contact_pyramidal.run(model, reference_slots).efc_J
    worst = 0.
    reference_worst = 0.
    for env, records in enumerate(reference):
        matched = match(slots, env, records, comparison, level)
        if route != 'double':
            reference_matches = match(reference_slots, env, records, comparison, 'float32')
            reference_indices = {index: slot for slot, index in reference_matches.items()}
        for slot, index in matched.items():
            row = records[index][-1]
            address = layout.contact_efc_address[slot]
            width = 2 * (slots.contact_dim[env, slot] - 1)
            normals = normal_rows(rows[env, address:address + width])
            worst = max(worst, check_row(normals, row, comparison, level))
            if route != 'double':
                start = layout.contact_efc_address[reference_indices[index]]
                numpy_ref = normal_rows(reference_rows[env, start:start + width])
                check_row(numpy_ref, row, comparison, 'float32')
                metrics, tolerances = comparison
                report = metrics.check_array('efc_J', normals, numpy_ref, *tolerances.lookup(
                    'constraint_contact_pyramidal', 'efc_J', 'kernel'), dtype)
                assert report.ok, report.line()
                reference_worst = max(reference_worst, report.err)
        if env == slots.nenv - 1 and slots.nenv > 1:
            assert len({tuple(records[index][-1]) for index in matched.values()}) >= 2
    record_property('max_scaled_error', worst)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('bir', marks=pytest.mark.compiled)])
def test_swapped_slot_owners(backend, comparison, tmp_path):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    mjm, model, data = entry(BOXSTACK_CASES[-1], np.float32, 2)
    plan = contact_assemble.build(model)
    slots = plan.run(data, lambda leaf, *args: launch(leaf, args, backend, tmp_path / leaf.segment))
    records = c_contacts(mjm, data)[1]
    matched = match(slots, 1, records, comparison, 'kernel')
    first, second = next((left, right) for left in matched for right in matched
                         if not np.array_equal(slots.contact_geom[1, left], slots.contact_geom[1, right]))
    changed = slots.contact_geom.copy()
    changed[1, [first, second]] = changed[1, [second, first]]
    rows = jacobian(model, slots.replace(contact_geom=changed), backend, tmp_path / 'swapped')
    for slot in (first, second):
        address = make_constraint_layout(model).contact_efc_address[slot]
        actual = normal_rows(rows[1, address:address + 2])
        assert np.isfinite(actual).all()
        with pytest.raises(AssertionError, match='efc_J'):
            check_row(actual, records[matched[slot]][-1], comparison, 'kernel')
