"""Compare fixed-slot reference accelerations with both capsule/box contacts in C."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.types import ConstraintType
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.constraint.contact_rows.test_frictionless_pair_normal_rows import _assemble as assemble_normals
from tests.constraint.contact_rows.test_pyramid_same_pair_distinct_lever_arms import _match, _source


def _rows(model, data, layout, kind):
    if kind == ConstraintType.CONTACT_FRICTIONLESS:
        assemble_normals(model, data, layout)
        env, rows = np.nonzero(data.efc_active)
        slots = data.efc_id[env, rows]
        bodies = model.geom_bodyid[data.contact_geom[env, slots]]
        data.efc_invweight[env, rows] = model.body_invweight0[bodies, 0].sum(axis=1)
        data.efc_pos_imp[env, rows] = data.efc_pos[env, rows] - data.efc_margin[env, rows]
        return data, frictionless_slot_finish
    writer = constraint_contact_elliptic if kind == ConstraintType.CONTACT_ELLIPTIC else constraint_contact_pyramidal
    return writer.run(model, data), constraint_assemble.finish


def _check_aref(actual, expected):
    testing.assert_fields({'efc_aref': actual}, {'efc_aref': expected}, 'constraint_assemble', dtype=actual.dtype)


def _frame(witness, model, dtype, kind, width, dof, speed):
    from tests.support.mujoco_reference import mjref

    source = _source(witness, dtype, 'double')
    source.qvel[dof] = dtype(speed)
    mujoco.mj_referenceConstraint(witness.mjm, source)
    assert source.nefc == 2 * width and not np.array_equal(*source.contact.pos)
    layout = make_constraint_layout(model)
    data = loader.make_data(model, 1, dtype)
    data.efc_type[:], data.efc_id[:] = layout.efc_type, layout.efc_id
    for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com', 'qvel'):
        field = getattr(data, name)
        field[:] = getattr(source, name).reshape(field.shape)
    contacts = contact_assemble.run(model, data)
    mapping = _match(witness.mjm, model, contacts, [source])[0]
    assert sorted(mapping.values()) == [0, 1]
    slots = np.array(sorted(mapping, key=mapping.get))
    np.testing.assert_array_equal(contacts.contact_cand[0], witness.candidate_at_slot)
    if dtype == np.float64:
        np.testing.assert_array_equal(witness.row_at_slot[slots], [0, 1])

    rows, finish = _rows(model, contacts, layout, kind)
    offsets = np.arange(width)
    fixed = layout.contact_efc_address[slots, None] + offsets
    compact = source.contact.efc_address[:, None] + offsets
    np.testing.assert_array_equal(np.sort(fixed.ravel()), np.flatnonzero(rows.efc_active[0]))
    np.testing.assert_array_equal(np.sort(compact.ravel()), np.arange(source.nefc))
    np.testing.assert_array_equal(rows.efc_id[0, fixed], np.broadcast_to(slots[:, None], fixed.shape))
    np.testing.assert_array_equal(source.efc_id[compact], np.broadcast_to([[0], [1]], compact.shape))
    assert np.all(rows.efc_type[0, fixed] == kind) and np.all(source.efc_type[compact] == kind)
    jacobian = rows.efc_J[0, fixed]
    velocity = jacobian @ rows.qvel[0]
    testing.assert_fields(
        dict(efc_J=jacobian, efc_vel=velocity, efc_pos=rows.efc_pos[0, fixed], efc_margin=rows.efc_margin[0, fixed]),
        dict(efc_J=mjref.efc_J_dense(witness.mjm, source)[compact], efc_vel=source.efc_vel[compact],
             efc_pos=source.efc_pos[compact], efc_margin=source.efc_margin[compact]),
        'constraint_assemble', dtype=dtype)
    result = finish(model, rows)
    assert result.efc_aref.dtype == dtype
    np.testing.assert_array_equal(result.efc_aref[~rows.efc_active], 0)
    expected = source.efc_aref[compact]
    actual = result.efc_aref[0, fixed]
    _check_aref(actual, expected)

    wrong = rows.efc_J.copy()
    wrong[0, fixed[1]] = jacobian[0]
    reused = finish(model, rows.replace(efc_J=wrong))
    with pytest.raises(AssertionError, match='^efc_aref: '):
        _check_aref(reused.efc_aref[0, fixed[1]], expected[1])
    return velocity[1] - velocity[0], actual[1] - actual[0]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('kind,width', [
    (ConstraintType.CONTACT_FRICTIONLESS, 1),
    (ConstraintType.CONTACT_PYRAMIDAL, 4),
    (ConstraintType.CONTACT_ELLIPTIC, 3),
], ids=['normal', 'pyramid', 'elliptic'])
@pytest.mark.parametrize('geom,axis', [('capsule0', 0), ('box0', 1)])
def test_two_point_aref(monkeypatch, dtype, kind, width, geom, axis):
    witness = build_witness(dtype)
    mjm = witness.mjm
    if kind == ConstraintType.CONTACT_FRICTIONLESS:
        mjm.geom_condim[:] = 1
    elif kind == ConstraintType.CONTACT_ELLIPTIC:
        mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model = loader.put_model(mjm).cast(dtype)
    body = mjm.geom_bodyid[mjm.geom(geom).id]
    dof = mjm.body_dofadr[body] + 3 + axis
    before = _frame(witness, model, dtype, kind, width, dof, 1.37)
    after = _frame(witness, model, dtype, kind, width, dof, -2.19)
    for previous, current in zip(before, after, strict=True):
        assert np.any(previous * current < 0)
