"""Check capsule/box candidate ownership against same-frame MuJoCo frictionless rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row
from neuron_sim.constraint.contact_rows.frictionless_position import frictionless_position
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from neuron_sim.primitives.support.reference import jac
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness

POSES = {
    'parallel': (2.10, 0, [0, 1]),
    'tilted': (2.10, -.2, [0, 1]),
    'mixed': (2.12, .1, [0, -1]),
    'gap': (2.125, 0, [-1, -1]),
    'single': (2.20, None, [0]),
    'clear': (2.30, 0, []),
}
FIELDS = ('efc_J', 'efc_pos', 'efc_margin')
KIND = mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS


def _source(witness, dtype, pose):
    mjm = witness.mjm
    source = mujoco.MjData(mjm)
    source.qpos[:] = witness.source.qpos
    pair = witness.source.contact.geom[0]
    start = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[pair[0]]]]
    height, angle, addresses = POSES[pose]
    source.qpos[start + 2] = height
    quat = source.qpos[start + 3:start + 7]
    if angle is None:
        quat[:] = (1, 0, 0, 0)
    elif angle:
        rotation = np.array([np.cos(angle / 2), 0, np.sin(angle / 2), 0])
        mujoco.mju_mulQuat(quat, rotation, quat.copy())
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_kinematics(mjm, source)
    mujoco.mj_comPos(mjm, source)
    for field in (source.geom_xpos, source.geom_xmat, source.cdof, source.subtree_com):
        field[:] = field.astype(dtype)
    mujoco.mj_collision(mjm, source)
    mujoco.mj_makeConstraint(mjm, source)
    np.testing.assert_array_equal(source.contact.efc_address, addresses)
    assert np.all(source.contact.geom == pair) and np.all(source.contact.dim == 1)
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
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype,
                                   params=True, pointwise=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    assert match.count == sum(source.nefc for source in sources)
    return match.slot_to_mj


def _check_slots(witness, layout, active, detected, env, source, mapping):
    slots = np.flatnonzero(detected.contact_cand[env] >= 0)
    assert len(slots) == detected.ncon[env] == source.ncon
    np.testing.assert_array_equal(slots, np.flatnonzero(witness.row_at_slot >= 0)[:source.ncon])
    np.testing.assert_array_equal(detected.contact_cand[env, slots], witness.candidate_at_slot[slots])
    gap_slots = sorted(set(slots) - mapping.keys(), key=lambda slot: detected.contact_pos[env, slot, 0])
    gap_records = np.flatnonzero(source.contact.efc_address < 0)
    gap_records = gap_records[np.argsort(source.contact.pos[gap_records, 0])]
    claims = mapping | dict(zip(gap_slots, gap_records, strict=True))
    records = np.array([claims[slot] for slot in slots], dtype=int)
    np.testing.assert_array_equal(np.sort(records), np.arange(source.ncon))
    if active.dtype == np.float64:
        np.testing.assert_array_equal(records, witness.row_at_slot[slots])
    got, want = {}, {}
    for name in ('pos', 'dist', 'frame', 'geom', 'includemargin'):
        key = 'contact_' + name
        got[key] = getattr(detected, key)[env, slots]
        want[key] = getattr(source.contact, name)[records].reshape(got[key].shape)
    testing.assert_fields(got, want, 'contact_assemble', dtype=active.dtype)
    expected = np.full_like(active.contact_cand[env], -1)
    owners = np.full(source.nefc, -1, dtype=int)
    for slot, record in mapping.items():
        address = source.contact[record].efc_address
        assert address >= 0 and source.efc_id[address] == record
        expected[slot] = witness.candidate_at_slot[slot]
        owners[address] = slot
    np.testing.assert_array_equal(active.contact_cand[env], expected)
    assert len(mapping) == active.ncon[env] == source.nefc
    assert np.all(owners >= 0) and np.all(source.efc_type == KIND)
    fixed = layout.contact_efc_address[owners]
    np.testing.assert_array_equal(layout.efc_id[fixed], owners)
    np.testing.assert_array_equal(layout.efc_type[fixed], source.efc_type)
    np.testing.assert_array_equal(np.flatnonzero(active.efc_active[env]), np.sort(fixed))
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(active, name)[env, ~active.efc_active[env]], 0)
    return fixed


def _assemble(model, data, layout):
    env, slots = np.nonzero(data.contact_cand >= 0)
    if not len(env):
        return
    rows = layout.contact_efc_address[slots]
    inputs = ('cdof', 'subtree_com', 'contact_geom', 'contact_pos', 'contact_frame',
              'contact_dist', 'contact_includemargin')
    live = loader.make_data(model, len(env), data.dtype).replace(**{
        name: getattr(data, name)[env] for name in inputs})
    data.efc_active[env, rows] = True
    for name, values in zip(FIELDS, frictionless_slot_row(model, live, slots), strict=True):
        assert values.dtype == data.dtype
        getattr(data, name)[env, rows] = values


def _check_rows(witness, model, data, env, source, fixed):
    from tests.support.mujoco_reference import mjref

    if not source.nefc:
        return
    contacts = source.contact
    records = source.efc_id
    points = np.broadcast_to(contacts.pos[records].astype(data.dtype), (data.nenv, source.nefc, 3))
    bodies = model.geom_bodyid[contacts.geom[records]]
    first, second = (jac(model, data, points, side)[0][env] for side in bodies.T)
    normal = contacts.frame[records, :3].astype(data.dtype)
    projected = frictionless_normal_row(first, second, normal)
    position = frictionless_position(contacts.dist[records].astype(data.dtype),
                                     contacts.includemargin[records].astype(data.dtype))
    reference = mjref.efc_J_dense(witness.mjm, source)
    want = dict(efc_J=reference, efc_pos=source.efc_pos, efc_margin=source.efc_margin)
    rebuilt = dict(zip(FIELDS, (projected, *position), strict=True))
    actual = {name: getattr(data, name)[env, fixed] for name in FIELDS}
    for got in (rebuilt, actual):
        testing.assert_fields(got, want, 'constraint_assemble', dtype=data.dtype)
    if source.nefc == 2:
        rotation = model.body_dofadr[bodies[0, 0]] + np.arange(3, 6)
        assert np.any(reference[0, rotation] * reference[1, rotation] < 0)
        with pytest.raises(AssertionError, match='efc_J'):
            testing.assert_fields({'efc_J': projected[[0, 0]]}, {'efc_J': reference},
                                  'constraint_assemble', dtype=data.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', [*POSES, 'batch'])
def test_pair_normal_rows(monkeypatch, dtype, case):
    witness = build_witness(dtype)
    mjm = witness.mjm
    capsule = mjm.geom('capsule0').id
    mjm.geom_condim[:] = 1
    mjm.geom_margin[capsule] = dtype(.005)
    mjm.geom_gap[capsule] = dtype(.03)
    model = loader.put_model(mjm).cast(dtype)
    poses = POSES if case == 'batch' else [case]
    sources = [_source(witness, dtype, pose) for pose in poses]
    data = loader.make_data(model, len(sources), dtype)
    for name in ('cdof', 'subtree_com', 'geom_xpos', 'geom_xmat'):
        field = getattr(data, name)
        field[:] = np.stack([getattr(source, name) for source in sources]).reshape(field.shape)
    active = contact_assemble.run(model, data)
    params = make_contact_params(model)
    valid = active.cand_dist < params.includemargin + params.gap
    detected = _contact_compact.compact(model, active, validity=[(slice(None), valid)])
    mappings = _match(mjm, model, detected, sources)
    layout = make_constraint_layout(model)
    _assemble(model, active, layout)
    for env, source in enumerate(sources):
        fixed = _check_slots(witness, layout, active, detected, env, source, mappings[env])
        _check_rows(witness, model, active, env, source, fixed)
