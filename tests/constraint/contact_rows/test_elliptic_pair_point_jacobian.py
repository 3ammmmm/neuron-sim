"""Compare uncapped capsule/box point rows with the same frame's dense C constraints."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import reference as narrowphase_capsule_convex
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows
from neuron_sim.primitives.support.reference import jac
from tests.contact.convex_ccd.test_multipoint_candidate_identity import SEGMENT, build_witness


def _frame(mjm, initial, capsule, pose, dtype):
    source = mujoco.MjData(mjm)
    source.qpos[:] = initial
    start = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[capsule]]]
    if pose == 'single':
        source.qpos[start:start + 7] = [.03, -.02, 2.175, 1, 0, 0, 0]
    elif pose == 'shifted':
        source.qpos[start:start + 3] = [.055, .025, 2.095]
    elif pose == 'empty':
        source.qpos[start + 2] = 2.3
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_kinematics(mjm, source)
    mujoco.mj_comPos(mjm, source)
    for field in (source.geom_xpos, source.geom_xmat, source.subtree_com, source.cdof):
        field[:] = field.astype(dtype)
    mujoco.mj_collision(mjm, source)
    assert source.ncon == {'double': 2, 'shifted': 2, 'single': 1, 'empty': 0, 'tie': 2}[pose]
    for contact in source.contact:
        contact.pos[:] = contact.pos.astype(dtype)
        contact.frame[:] = contact.frame.astype(dtype)
    mujoco.mj_makeConstraint(mjm, source)
    assert source.nefc == 3 * source.ncon
    if source.ncon == 2:
        assert np.array_equal(*source.contact.pos) == (pose == 'tie')
    return source


def _match(mjm, sources, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = [mjref.contacts(mjm, source) for source in sources]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)]
    got = {name: getattr(data, name) for name in ('contact_geom', 'contact_dist', 'contact_pos',
                                                 'contact_frame', 'contact_includemargin')}
    match = metrics.match_contacts(mjm, records, got, SEGMENT, metrics.Tolerances.load(),
                                   np.dtype(data.dtype).name, data.dtype, replay=replay)
    assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
    return match.slot_to_mj


def _check(actual, reference):
    testing.assert_fields({'efc_J': actual}, {'efc_J': reference}, 'constraint_contact_elliptic', dtype=actual.dtype)


def _point_rows(model, data, slots, bodies, addresses, points):
    first, second = [jac(model, data, points, np.full(len(slots), body)) for body in bodies]
    initial = np.full_like(data.efc_J, np.nan)
    return elliptic_slot_rows(initial, data.contact_frame[:, slots], data.contact_dim[:, slots],
                              addresses, addresses >= 0, *first, *second)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('poses', [('double',), ('shifted',), ('single',), ('empty',), ('tie',),
                                   ('single', 'double', 'empty', 'shifted')],
                         ids=['double', 'shifted', 'single', 'empty', 'tie', 'batch'])
def test_pair_point_jacobian(monkeypatch, dtype, poses):
    witness = build_witness(dtype, tied=poses == ('tie',))
    mjm = witness.mjm
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model = loader.put_model(mjm).cast(dtype)
    pair = witness.source.contact.geom[0]
    bodies = mjm.geom_bodyid[pair]
    slots = np.flatnonzero(witness.candidate_at_slot >= 0)
    assert len(slots) == 2 and slots[0] > 0
    sources = [_frame(mjm, witness.source.qpos, pair[0], pose, dtype) for pose in poses]
    inputs = loader.make_data(model, len(poses), dtype)
    for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com'):
        target = getattr(inputs, name)
        target[:] = np.stack([getattr(source, name) for source in sources]).reshape(target.shape)
    data = narrowphase_capsule_convex.run(model, broadphase.run(model, inputs))
    matches = _match(mjm, sources, data)
    layout = make_constraint_layout(model)
    addresses = np.full((len(poses), len(slots)), -1, np.int32)
    active = np.zeros_like(data.efc_active)
    for env, source in enumerate(sources):
        mapping = matches[env]
        live = slots[:source.ncon]
        assert sorted(mapping) == list(live)
        assert sorted(mapping.values()) == list(range(source.ncon))
        expected = np.full_like(witness.candidate_at_slot, -1)
        expected[live] = witness.candidate_at_slot[live]
        np.testing.assert_array_equal(data.contact_cand[env], expected)
        for local, slot in enumerate(live):
            index = mapping[slot]
            if dtype == np.float64 or poses[env] != 'tie':
                assert index == witness.row_at_slot[slot]
            contact = source.contact[index]
            np.testing.assert_array_equal(contact.geom, pair)
            np.testing.assert_array_equal(data.contact_pos[env, slot], data.cand_pos[env, expected[slot]])
            assert contact.dim == 3 and 0 <= contact.efc_address <= source.nefc - 3
            addresses[env, local] = contact.efc_address
            rows = contact.efc_address + np.arange(3)
            np.testing.assert_array_equal(source.efc_id[rows], index)
            np.testing.assert_array_equal(source.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
            fixed = layout.contact_efc_address[slot] + np.arange(3)
            np.testing.assert_array_equal(layout.efc_id[fixed], slot)
            active[env, fixed] = True

    data.efc_J.fill(23)
    data.efc_active.fill(True)
    result = constraint_contact_elliptic.run(model, data)
    np.testing.assert_array_equal(result.efc_active, active)
    np.testing.assert_array_equal(result.efc_J[~active], 0)
    points = data.contact_pos[:, slots]
    actual = _point_rows(model, data, slots, bodies, addresses, points)
    assert actual.dtype == result.efc_J.dtype == dtype
    for env, source in enumerate(sources):
        reference = source.efc_J.reshape(source.nefc, mjm.nv)
        for local, slot in enumerate(slots[:source.ncon]):
            rows = addresses[env, local] + np.arange(3)
            fixed = layout.contact_efc_address[slot] + np.arange(3)
            _check(actual[env, rows], reference[rows])
            _check(result.efc_J[env, fixed], reference[rows])
        if poses[env] == 'double':
            wrong = _point_rows(model, data, slots, bodies, addresses, np.repeat(points[:, :1], 2, axis=1))
            rows = addresses[env, 1] + np.arange(3)
            for body in bodies:
                start = mjm.body_dofadr[body]
                rotation = slice(start + 3, start + 6)
                _check(actual[env, rows, rotation], reference[rows, rotation])
                with pytest.raises(AssertionError, match='efc_J'):
                    _check(wrong[env, rows, rotation], reference[rows, rotation])
