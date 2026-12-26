"""Check fixed-slot finish inputs against current-frame MuJoCo sparse rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_constraint_finish_replay import OUTPUTS
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts, _forward, _scene


def _sparse_reference(source):
    jacobian = np.zeros((source.nefc, source.model.nv))
    velocity = np.empty(source.nefc)
    for row in range(source.nefc):
        start = source.efc_J_rowadr[row]
        span = slice(start, start + source.efc_J_rownnz[row])
        columns = source.efc_J_colind[span]
        values = source.efc_J[span]
        jacobian[row, columns] = values
        velocity[row] = values @ source.qvel[columns]
    testing.assert_fields({'efc_vel': velocity}, {'efc_vel': source.efc_vel}, 'constraint_assemble', '*')
    return jacobian, velocity


def _fixed_rows(source, slots, spans, layout, kind, jacobian):
    friction = np.flatnonzero(source.efc_type == ConstraintType.FRICTION_DOF)
    assert friction.size == layout.nf > 0
    fixed = np.full(source.nefc, -1, dtype=np.intp)
    fixed[friction] = [layout.starts[ConstraintType.FRICTION_DOF, obj] for obj in source.efc_id[friction]]
    for record, slot in enumerate(slots):
        rows = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        start, stop = spans[slot]
        np.testing.assert_array_equal(rows, np.arange(start, stop))
        fixed[rows] = layout.contact_efc_address[slot] + np.arange(rows.size)
        body = source.model.geom_bodyid[source.contact.geom[record, 1]]
        first = source.model.body_dofadr[body]
        columns = np.flatnonzero(jacobian[rows].any(axis=0))
        assert first <= columns.min() < first + 3 <= columns.max() < first + 6
        assert np.unique(jacobian[rows], axis=0).shape[0] == rows.size > 1
    assert np.all(fixed >= 0)
    return fixed


def _check_velocity(jacobian, qvel, expected):
    testing.assert_fields({'efc_vel': jacobian @ qvel}, {'efc_vel': expected},
                          'constraint_assemble', '*', qvel.dtype)


def _frame(mjm, model, sources, dim, writer, kind, dtype):
    from tests.support.mujoco_reference import mjref

    contacts = make_contact_layout(model)
    layout = make_constraint_layout(model)
    current = loader.put_data(mjm, sources, model, dtype)
    data = loader.make_data(model, len(sources), dtype).replace(
        cdof=current.cdof, subtree_com=current.subtree_com, qvel=current.qvel,
        efc_type=current.efc_type, efc_id=current.efc_id)
    records = [mjref.contacts(mjm, source) for source in sources]
    candidates = dict(active=current.cand_dist < 0, dist=current.cand_dist, pos=current.cand_pos,
                      frame=current.cand_frame)
    to_slot, to_record = mixed_width_slot_map(contacts, dim, candidates, records)
    data, address = uncapped_contact_import(data, contacts, dim, candidates, records)
    exported = fixed_contact_to_dense_record(data, address, to_record, to_slot)
    valid = data.contact_cand >= 0
    np.testing.assert_array_equal(address[~valid], -1)
    spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
    rows = writer.run(model, constraint_friction.run(model, data))
    packed = contact_row_id_exchange(rows.efc_type, rows.efc_id, to_record)
    result = constraint_assemble.finish(model, rows)
    for env, source in enumerate(sources):
        slots = to_slot[env, :source.ncon]
        np.testing.assert_array_equal(to_slot[env, source.ncon:], -1)
        np.testing.assert_array_equal(to_record[env, slots], np.arange(source.ncon))
        np.testing.assert_array_equal(to_record[env, ~valid[env]], -1)
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(valid[env]))
        np.testing.assert_array_equal(contacts.pair_geom[slots], source.contact.geom)
        exported[env]['contact_solreffriction'] = data.contact_solreffriction[env, slots]
        _contacts(mjm, source, records[env], exported[env], dtype)
        jacobian, velocity = _sparse_reference(source)
        fixed = _fixed_rows(source, slots, spans[env], layout, kind, jacobian)
        expected_ids = source.efc_id.copy()
        contact = source.efc_type == kind
        expected_ids[contact] = slots[source.efc_id[contact]]
        np.testing.assert_array_equal(packed[env, fixed], source.efc_id)
        np.testing.assert_array_equal(np.flatnonzero(rows.efc_active[env]), np.sort(fixed))
        np.testing.assert_array_equal(rows.efc_type[env, fixed], source.efc_type)
        np.testing.assert_array_equal(rows.efc_id[env, fixed], expected_ids)
        testing.assert_fields({'efc_J': rows.efc_J[env, fixed]}, {'efc_J': jacobian},
                              'constraint_assemble', dtype=dtype)
        _check_velocity(rows.efc_J[env, fixed], rows.qvel[env], velocity)
        testing.assert_fields({name: getattr(result, name)[env, fixed] for name in OUTPUTS},
                              {name: getattr(source, name) for name in OUTPUTS}, 'constraint_assemble', dtype=dtype)
    return rows, result


@pytest.mark.parametrize('masks,targets', [
    (('1001',), (0,)),
    (('1011', '0101', '1111', '0000'), (2, 1, 3, 2)),
], ids=['single', 'batch'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('cone,writer,kind', [
    (mujoco.mjtCone.mjCONE_PYRAMIDAL, constraint_contact_pyramidal, ConstraintType.CONTACT_PYRAMIDAL),
    (mujoco.mjtCone.mjCONE_ELLIPTIC, constraint_contact_elliptic, ConstraintType.CONTACT_ELLIPTIC),
], ids=['pyramid', 'ellipse'])
def test_sparse_finish(monkeypatch, masks, targets, dtype, dim, cone, writer, kind):
    mjm = _scene(dim, dtype)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjm.opt.cone = cone
    model = loader.put_model(mjm).cast(dtype)
    sources = [_forward(mjm, mask, dtype) for mask in masks]
    for env, source in enumerate(sources):
        if source.ncon:
            source.qvel[:] = np.linspace(-.79, .93 + env, mjm.nv).astype(dtype)
    initial = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity')
    previous, before = _frame(mjm, model, initial, dim, writer, kind, dtype)
    for source, slot in zip(sources, targets, strict=True):
        source.qvel.reshape(-1, 6)[slot] = np.array([.0131, -.0087, .0056, -.023, .017, -.009], dtype=dtype)
    changed = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity')
    rows, after = _frame(mjm, model, changed, dim, writer, kind, dtype)
    for env, (source, slot, mask) in enumerate(zip(changed, targets, masks, strict=True)):
        np.testing.assert_array_equal(source.qpos, initial[env].qpos)
        contact = rows.efc_active[env] & (rows.efc_type[env] == kind)
        np.testing.assert_array_equal(np.unique(rows.efc_id[env, contact]), np.flatnonzero(np.array(list(mask)) == '1'))
        other = contact & (rows.efc_id[env] != slot)
        np.testing.assert_array_equal(rows.efc_J[env, other] @ rows.qvel[env],
                                      previous.efc_J[env, other] @ previous.qvel[env])
        np.testing.assert_array_equal(after.efc_aref[env, other], before.efc_aref[env, other])
        if not source.ncon:
            continue
        target = contact & ~other
        assert np.count_nonzero(after.efc_aref[env, target] != before.efc_aref[env, target]) > 1
        record, = np.flatnonzero(source.contact.geom[:, 1] == mjm.geom(f'ball{slot}').id)
        expected = source.efc_vel[(source.efc_type == kind) & (source.efc_id == record)]
        wrong = rows.qvel[env].copy().reshape(-1, 6)
        neighbor = rows.efc_id[env, other][0]
        wrong[[slot, neighbor]] = wrong[[neighbor, slot]]
        for bad in (previous.qvel[env], wrong.ravel()):
            with pytest.raises(AssertionError, match='^efc_vel: '):
                _check_velocity(rows.efc_J[env, target], bad, expected)
