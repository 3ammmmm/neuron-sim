"""Compare two capsule/box contact blocks to mj_jac and sparse mj_mulJacVec."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.constraint.contact_rows.test_frictionless_pair_normal_rows import _assemble as frictionless_rows
from tests.constraint.contact_rows.test_pyramid_same_pair_distinct_lever_arms import _match, _source


def _motions(mjm, pair, dtype):
    capsule, box = mjm.body_dofadr[mjm.geom_bodyid[pair]]
    translation = np.zeros(mjm.nv, dtype=dtype)
    translation[capsule:capsule + 3] = (.31, -.24, .72)
    translation[box:box + 3] = (-.12, .15, -.17)
    spin = np.zeros_like(translation)
    spin[capsule + 3] = 3.7
    mixed = translation + spin
    mixed[box + 3:box + 6] = (.43, -.85, 1.21)
    box_spin = np.zeros_like(translation)
    box_spin[box + 4] = 2.3
    return [mixed, translation, spin, -spin, np.zeros_like(spin), box_spin, -box_spin]


def _point_rows(mjm, source, contact, cone):
    jacp = np.empty((2, 3, mjm.nv))
    for side, body in enumerate(mjm.geom_bodyid[contact.geom]):
        mujoco.mj_jac(mjm, source, jacp[side], None, contact.pos, body)
    velocity = jacp @ source.qvel
    frame = contact.frame.reshape(3, 3)
    axes = frame @ (jacp[1] - jacp[0])
    relative = frame @ (velocity[1] - velocity[0])
    if cone == 'frictionless':
        return axes[:1], relative[:1]
    if cone == 'elliptic':
        return axes, relative
    edges = np.repeat(np.eye(3)[1:], 2, axis=0)
    edges *= np.repeat(contact.friction[:2], 2)[:, None]
    edges[1::2] *= -1
    edges[:, 0] = 1
    return edges @ axes, edges @ relative


def _compare(jacobian, velocity, expected_j, expected_v):
    testing.assert_fields(dict(efc_J=jacobian, efc_vel=velocity), dict(efc_J=expected_j, efc_vel=expected_v),
                          'constraint_assemble', 'primitives', dtype=velocity.dtype)


def _check_frame(mjm, source, data, env, mapping, layout, cone):
    assert sorted(mapping.values()) == [0, 1]
    assert sorted(mapping) == np.flatnonzero(data.contact_cand[env] >= 0).tolist()
    assert source.contact.pos[0, 0] < source.contact.pos[1, 0]
    product = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, product, source.qvel)
    testing.assert_fields({'efc_vel': product}, {'efc_vel': source.efc_vel}, 'constraint_assemble', 'primitives')
    normals = np.empty(2, dtype=data.dtype)
    active = np.zeros(layout.nefc_max, dtype=bool)
    fixed_by_row = np.full(source.nefc, -1, dtype=np.intp)
    for slot, record in mapping.items():
        contact = source.contact[record]
        assert contact.dim == (1 if cone == 'frictionless' else 3)
        point_j, point_v = _point_rows(mjm, source, contact, cone)
        offsets = np.arange(len(point_v))
        rows = contact.efc_address + offsets
        fixed = layout.contact_efc_address[slot] + offsets
        np.testing.assert_array_equal(rows, np.flatnonzero(source.efc_id == record))
        np.testing.assert_array_equal(layout.efc_id[fixed], slot)
        np.testing.assert_array_equal(layout.efc_type[fixed], source.efc_type[rows])
        fixed_by_row[rows] = fixed
        active[fixed] = True
        actual = data.efc_J[env, fixed]
        sparse_j = np.zeros_like(point_j)
        sparse_v = np.empty_like(point_v)
        actual_v = np.empty(len(rows), dtype=data.dtype)
        for local, row in enumerate(rows):
            start = source.efc_J_rowadr[row]
            span = slice(start, start + source.efc_J_rownnz[row])
            columns = source.efc_J_colind[span]
            values = source.efc_J[span]
            sparse_j[local, columns] = values
            sparse_v[local] = values @ source.qvel[columns]
            actual_v[local] = actual[local, columns] @ data.qvel[env, columns]
        _compare(sparse_j, sparse_v, point_j, point_v)
        _compare(point_j, point_v, sparse_j, source.efc_vel[rows])
        _compare(actual, actual_v, sparse_j, source.efc_vel[rows])
        normals[record] = actual_v[:2].mean() if cone == 'pyramidal' else actual_v[0]
    np.testing.assert_array_equal(data.efc_active[env], active)
    assert np.all(fixed_by_row >= 0)
    velocity = data.efc_J[env, fixed_by_row] @ data.qvel[env]
    testing.assert_fields({'efc_vel': velocity}, {'efc_vel': source.efc_vel},
                          'constraint_assemble', 'primitives', dtype=data.dtype)
    return normals


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['frictionless', 'pyramidal', 'elliptic'])
@pytest.mark.parametrize('nenv', [1, 5, 7])
def test_two_point_velocity(monkeypatch, dtype, cone, nenv):
    witness = build_witness(dtype)
    mjm = witness.mjm
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if cone == 'elliptic' else mujoco.mjtCone.mjCONE_PYRAMIDAL
    if cone == 'frictionless':
        mjm.geom_condim[:] = 1
    model = loader.put_model(mjm).cast(dtype)
    layout = make_constraint_layout(model)
    motions = _motions(mjm, witness.source.contact.geom[0], dtype)
    sources = []
    for qvel in motions[:nenv]:
        source = _source(witness, dtype, 'double')
        source.qvel[:] = qvel
        mujoco.mj_referenceConstraint(mjm, source)
        sources.append(source)
    data = loader.make_data(model, nenv, dtype)
    for field in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com', 'qvel'):
        target = getattr(data, field)
        target[:] = np.stack([getattr(source, field) for source in sources]).reshape(target.shape)
    data = contact_assemble.run(model, data)
    mappings = _match(mjm, model, data, sources)
    if cone == 'frictionless':
        frictionless_rows(model, data, layout)
    else:
        writer = constraint_contact_elliptic if cone == 'elliptic' else constraint_contact_pyramidal
        data = writer.run(model, data)
    normals = []
    for env, source in enumerate(sources):
        np.testing.assert_array_equal(source.contact.pos, sources[0].contact.pos)
        if dtype == np.float64:
            assert all(witness.row_at_slot[slot] == record for slot, record in mappings[env].items())
        normals.append(_check_frame(mjm, source, data, env, mappings[env], layout, cone))
    if nenv > 1:
        mixed, translation, forward, reverse, rest = normals[:5]
        assert mixed[0] != mixed[1]
        assert translation[0] == translation[1] != 0
        assert forward[0] > 0 > forward[1] and reverse[0] < 0 < reverse[1]
        np.testing.assert_array_equal(reverse, -forward)
        np.testing.assert_array_equal(rest, 0)
    if nenv == 7:
        box_forward, box_reverse = normals[5:]
        assert box_forward[0] < 0 < box_forward[1] and box_reverse[0] > 0 > box_reverse[1]
        np.testing.assert_array_equal(box_reverse, -box_forward)
