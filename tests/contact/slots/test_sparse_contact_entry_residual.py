"""Sparse solver entry in fixed slots, checked against a separate dense C frame."""

import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts
from tests.contact.slots.test_sparse_contact_rows import _scene


def sparse_entry_residual(source, qacc):
    """Return C-order Jaref for a trial vector using only the stored sparse entries."""
    assert mujoco.mj_isSparse(source.model) and qacc.shape == (source.model.nv,)
    result = np.empty(source.nefc, dtype=qacc.dtype)
    for row in range(source.nefc):
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        assert 0 <= start <= stop <= source.nJ
        columns = source.efc_J_colind[start:stop]
        assert np.all((0 <= columns) & (columns < qacc.size)) and np.all(np.diff(columns) > 0)
        values = source.efc_J[start:stop].astype(qacc.dtype)
        result[row] = values @ qacc[columns] - qacc.dtype.type(source.efc_aref[row])
    return result


def _prepare_entry(model, data):
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    mujoco.mj_fwdActuation(model, data)
    mujoco.mj_fwdAcceleration(model, data)


def _dense_frame(model, source):
    dense = mujoco.MjData(model)
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(model, state))
    mujoco.mj_getState(source.model, source, values, state)
    mujoco.mj_setState(model, dense, values, state)
    _prepare_entry(model, dense)
    assert not mujoco.mj_isSparse(model)
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(getattr(dense, name), getattr(source, name))
    np.testing.assert_array_equal(dense.contact.geom, source.contact.geom)
    np.testing.assert_array_equal(dense.contact.efc_address, source.contact.efc_address)
    return dense


def _fixed_rows(source, dense, slots, address, starts, data, env):
    ids = contact_row_id_exchange(source.efc_type[None], source.efc_id[None], slots[None])[0]
    friction = source.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    assert source.nf > 0
    np.testing.assert_array_equal(np.flatnonzero(friction), np.arange(source.nf))
    np.testing.assert_array_equal(ids[friction], source.efc_id[friction])
    rows = np.arange(source.nefc)
    jacobian = dense.efc_J.reshape(dense.nefc, dense.model.nv)
    for row in range(source.nefc):
        if friction[row]:
            expected = [source.efc_id[row]]
        else:
            record = source.efc_id[row]
            slot = slots[record]
            assert ids[row] == slot >= 0
            assert 0 <= address[slot] == source.contact.efc_address[record] <= row
            rows[row] = starts[slot] + row - address[slot]
            body = source.model.geom_bodyid[source.contact.geom[record, 1]]
            expected = np.flatnonzero(source.model.dof_bodyid == body)
        start = source.efc_J_rowadr[row]
        span = slice(start, start + source.efc_J_rownnz[row])
        np.testing.assert_array_equal(source.efc_J_colind[span], expected)
        np.testing.assert_array_equal(source.efc_J[span], jacobian[row, expected])
        np.testing.assert_array_equal(np.flatnonzero(jacobian[row]), np.asarray(expected)[source.efc_J[span] != 0])
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(data.efc_active[env]))
    np.testing.assert_array_equal(data.efc_type[env, rows], source.efc_type)
    np.testing.assert_array_equal(data.efc_id[env, rows], ids)
    testing.assert_fields({'efc_J': data.efc_J[env, rows], 'efc_aref': data.efc_aref[env, rows]},
                          {'efc_J': jacobian, 'efc_aref': dense.efc_aref}, 'constraint_assemble', dtype=data.dtype)
    return rows


def _check_trial(model, data, sources, references, destinations, trial):
    ctx = _solver.init_context(model, data, trial)
    residual = np.zeros_like(ctx.Jaref)
    for env, (source, rows) in enumerate(zip(sources, destinations, strict=True)):
        residual[env, rows] = sparse_entry_residual(source, trial[env])
    updated = _solver.update_constraint(model, data, replace(ctx, Jaref=residual))
    for env, (dense, rows) in enumerate(zip(references, destinations, strict=True)):
        jacobian = dense.efc_J.reshape(dense.nefc, dense.model.nv)
        expected = jacobian @ trial[env].astype(np.float64) - dense.efc_aref
        mujoco.mj_constraintUpdate(dense.model, dense, expected, None)
        for result in (ctx, updated):
            testing.assert_fields({'Jaref': result.Jaref[env, rows], 'efc_force': result.efc_force[env, rows],
                                   'qfrc_constraint': result.qfrc_constraint[env]},
                                  {'Jaref': expected, 'efc_force': dense.efc_force,
                                   'qfrc_constraint': dense.qfrc_constraint},
                                  'solve_newton@training', dtype=trial.dtype)
            np.testing.assert_array_equal(result.efc_force[env, ~data.efc_active[env]], 0)
    return residual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('dim', [3, 6])
@pytest.mark.parametrize('slides,frames', [
    ((), [('1011',)]),
    ((1,), [('1100', '0011', '0101')]),
    ((2,), [('1111',), ('1001',), ('0000',)]),
    ((0, 1), [('0111',)]),
], ids=['hole', 'different-sources', 'separation', 'friction-prefix'])
def test_sparse_entry(monkeypatch, dtype, dim, slides, frames):
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, slides, dtype)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    dense_model = copy.copy(mjm)
    dense_model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    starts = make_constraint_layout(model).contact_efc_address
    height = mjm.jnt_qposadr + 2 * (mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    sources = [mujoco.MjData(mjm) for _ in frames[0]]
    data = None
    for masks in frames:
        active = np.array([list(mask) for mask in masks]) == '1'
        for env, source in enumerate(sources):
            source.qpos[height] = np.where(active[env], [.231, .237, .241, .245], .5).astype(dtype)
            source.qvel[:] = (np.arange(mjm.nv) + env + 1).astype(dtype) / 256
            source.qfrc_applied[:] = (np.arange(mjm.nv) + env + 1).astype(dtype) / 16
            _prepare_entry(mjm, source)
        references = [_dense_frame(dense_model, source) for source in sources]
        records = [mjref.contacts(mjm, source) for source in sources]
        loaded = loader.put_data(mjm, sources, model, dtype)
        candidates = {name: getattr(loaded, 'cand_' + name) for name in ('pos', 'frame', 'dist')}
        candidates['active'] = candidates['dist'] < 0
        to_slot, to_record = mixed_width_slot_map(layout, dim, candidates, records)
        data = loaded if data is None else data.replace(
            qpos=loaded.qpos, qvel=loaded.qvel, cdof=loaded.cdof, subtree_com=loaded.subtree_com,
            qacc_smooth=loaded.qacc_smooth, qfrc_smooth=loaded.qfrc_smooth)
        data, address = uncapped_contact_import(data, layout, dim, candidates, records)
        exported = fixed_contact_to_dense_record(data, address, to_record, to_slot)
        data = constraint_assemble.run(model, data)
        np.testing.assert_array_equal(data.contact_cand >= 0, active)
        np.testing.assert_array_equal(address[~active], -1)
        destinations = []
        for env, source in enumerate(sources):
            slots = to_slot[env, :source.ncon]
            np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(active[env]))
            np.testing.assert_array_equal(layout.pair_geom[slots], source.contact.geom)
            exported[env]['contact_solreffriction'] = data.contact_solreffriction[env, slots]
            _contacts(mjm, source, records[env], exported[env], dtype)
            destinations.append(_fixed_rows(source, references[env], slots, address[env], starts, data, env))

        trial = np.stack([source.qacc_smooth for source in sources]).astype(dtype)
        original = _check_trial(model, data, sources, references, destinations, trial)
        for env, dense in enumerate(references):
            if not dense.ncon:
                continue
            jacobian = dense.efc_J.reshape(dense.nefc, mjm.nv)
            column = np.flatnonzero(jacobian[dense.contact.efc_address[-1]])[-1]
            changed = trial.copy()
            changed[env, column] += dtype(32)
            delta = _check_trial(model, data, sources, references, destinations, changed) - original
            direction = np.zeros_like(delta)
            direction[env, destinations[env]] = jacobian[:, column]
            assert np.any(direction)
            np.testing.assert_array_equal(np.sign(delta), np.sign(direction))
