import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.pyramid_row_pair.reference import pyramid_row_pair
from neuron_sim.primitives.support.reference import jac
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness

FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_active')


@pytest.fixture(params=[np.float32, np.float64])
def scene(request, monkeypatch):
    witness = build_witness(request.param)
    return witness, witness.model.cast(request.param)


def _source(witness, dtype, pose):
    mjm = witness.mjm
    source = mujoco.MjData(mjm)
    source.qpos[:] = witness.source.qpos
    capsule = mjm.geom('capsule0').id
    start = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[capsule]]]
    if pose == 'single':
        source.qpos[start:start + 7] = [.02, 0, 2.2, 1, 0, 0, 0]
    elif pose == 'moved':
        source.qpos[start:start + 2] = [-.05, .02]
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_kinematics(mjm, source)
    mujoco.mj_comPos(mjm, source)
    for field in (source.geom_xpos, source.geom_xmat, source.cdof, source.subtree_com):
        field[:] = field.astype(dtype)
    mujoco.mj_collision(mjm, source)
    mujoco.mj_makeConstraint(mjm, source)
    assert source.ncon == (1 if pose == 'single' else 2)
    assert np.all(source.contact.geom == witness.source.contact.geom[0])
    assert np.all(source.contact.efc_address >= 0)
    return source


def _match(mjm, model, data, sources):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = [mjref.contacts(mjm, source) for source in sources]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)]
    match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=data.dtype == np.float64, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    return match.slot_to_mj


def _rebuild(model, data, env, contact):
    assert contact.dim == 3
    point = np.broadcast_to(contact.pos.astype(data.dtype), (data.nenv, 1, 3))
    first, second = (jac(model, data, point, [body])[0][env, 0] for body in model.geom_bodyid[contact.geom])
    axes = contact.frame.reshape(3, 3).astype(data.dtype) @ (second - first).T
    return pyramid_row_pair(axes[0], axes[1:], contact.friction[:2].astype(data.dtype)).reshape(-1, model.nv)


def _compare(actual, expected, dtype):
    testing.assert_fields(actual, expected, pyramidal.BINDING.segment, dtype=dtype)


def _check_rows(witness, model, result, env, source, mapping):
    from tests.support.mujoco_reference import mjref

    layout = make_constraint_layout(model)
    kind = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    dense = mjref.efc_J_dense(witness.mjm, source)
    assert sorted(mapping.values()) == list(range(source.ncon))
    assert sorted(mapping) == np.flatnonzero(result.contact_cand[env] >= 0).tolist()
    active = np.zeros(layout.nefc_max, dtype=bool)
    blocks = {}
    for slot, record in mapping.items():
        candidate = result.contact_cand[env, slot]
        assert candidate == witness.candidate_at_slot[slot] >= 0
        contact = source.contact[record]
        offsets = np.arange(2 * (contact.dim - 1))
        fixed = layout.contact_efc_address[slot] + offsets
        compact = contact.efc_address + offsets
        np.testing.assert_array_equal(fixed, np.flatnonzero((layout.efc_type == kind) & (layout.efc_id == slot)))
        np.testing.assert_array_equal(compact, np.flatnonzero((source.efc_type == kind) & (source.efc_id == record)))
        active[fixed] = True
        reference = dense[compact]
        blocks[record] = (slot, fixed, reference)
        expected = {name: getattr(source, name)[compact] for name in ('efc_pos', 'efc_margin', 'efc_frictionloss')}
        expected['efc_J'] = reference
        rebuilt = _rebuild(model, result, env, contact)
        _compare({'efc_J': rebuilt}, {'efc_J': reference}, result.dtype)
        actual = {name: getattr(result, name)[env, fixed] for name in expected}
        _compare(actual, expected, result.dtype)
        _compare(actual, {'efc_J': rebuilt}, result.dtype)
    _compare({'efc_active': result.efc_active[env]}, {'efc_active': active}, result.dtype)
    inactive = (layout.efc_type == kind) & ~active
    for name in pyramidal.BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name)[env, inactive], 0)
    return blocks


def _frame(scene, data, poses):
    witness, model = scene
    sources = [_source(witness, data.dtype, pose) for pose in poses]
    fields = {name: np.stack([getattr(source, name) for source in sources]).astype(data.dtype).reshape(
        getattr(data, name).shape) for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com')}
    contacts = contact_assemble.run(model, data.replace(**fields))
    mappings = _match(witness.mjm, model, contacts, sources)
    result = pyramidal.run(model, contacts)
    blocks = [_check_rows(witness, model, result, env, source, mappings[env])
              for env, source in enumerate(sources)]
    return result, blocks[0]


@pytest.mark.parametrize('pose', ['single', 'moved'])
@pytest.mark.parametrize('nenv', [1, 2])
def test_current_frame_rows(scene, pose, nenv):
    witness, model = scene
    data = loader.make_data(model, nenv, witness.candidates.dtype)
    before, original = _frame(scene, data, ['double'] * nenv)
    control = {name: getattr(before, name)[1:].copy() for name in FIELDS}
    after, current = _frame(scene, before, [pose] + ['double'] * (nenv - 1))
    if pose == 'moved':
        for slot, _, _ in original.values():
            assert np.any(before.contact_pos[0, slot] != after.contact_pos[0, slot])
    else:
        assert len(current) == 1
    if nenv > 1:
        _compare({name: getattr(after, name)[1:] for name in FIELDS}, control, data.dtype)


def test_reject_reused_first_point(scene):
    witness, model = scene
    data = loader.make_data(model, 1, witness.candidates.dtype)
    result, blocks = _frame(scene, data, ['double'])
    first, first_rows, _ = blocks[0]
    second, second_rows, reference = blocks[1]
    body = model.geom_bodyid[result.contact_geom[0, second, 0]]
    assert model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE
    rotation = model.body_dofadr[body] + np.arange(3, 6)
    expected = {'efc_J': reference[:, rotation]}
    with pytest.raises(AssertionError, match='efc_J:'):
        _compare({'efc_J': result.efc_J[0, first_rows][:, rotation]}, expected, data.dtype)
    positions = result.contact_pos.copy()
    positions[0, second] = positions[0, first]
    wrong = pyramidal.run(model, result.replace(contact_pos=positions))
    with pytest.raises(AssertionError, match='efc_J:'):
        _compare({'efc_J': wrong.efc_J[0, second_rows][:, rotation]}, expected, data.dtype)
