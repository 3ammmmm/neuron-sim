"""Check ordered C contacts at their uncompacted candidate addresses."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair.reference import ellipsoid_cylinder_pair
from tests.contact.narrowphase.test_ellipsoid_cylinder_feature import _rounded_candidate

SEGMENT = 'narrowphase_ellipsoid_cylinder'
FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
CAP = (.06, .29, .605)
GAP = (.06, .29, .615)
BOTTOM = (.04, .20, -.595)
TIE = (0, .25 + 1e-9, .042)


def _model(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="plane" type="plane" size="1 1 .1" pos="0 0 -4"/>
        <geom name="cylinder" type="cylinder" size=".2975 .45" pos="0 .25 0"/>
        <body><freejoint/><geom name="first" type="ellipsoid" size=".238 .22 .16"/>
          <geom name="capsule" type="capsule" size=".1 .2"/></body>
        <body><freejoint/><geom name="second" type="ellipsoid" size=".238 .22 .16" euler="0 0 30"/>
          <geom name="remote" type="cylinder" size=".1 .2" pos="0 0 4"/></body></worldbody>
      <contact><pair geom1="plane" geom2="capsule"/><pair geom1="first" geom2="cylinder"/>
        <pair geom1="second" geom2="cylinder"/><pair geom1="cylinder" geom2="remote"/></contact></mujoco>''')
    model.geom_size[:] = model.geom_size.astype(dtype)
    return model


def _reference(model, poses, dtype):
    ref = mujoco.MjData(model)
    ref.qpos[:3], ref.qpos[7:10] = poses
    mujoco.mj_kinematics(model, ref)
    ref.geom_xpos[:] = ref.geom_xpos.astype(dtype)
    ref.geom_xmat[:] = ref.geom_xmat.astype(dtype)
    mujoco.mj_collision(model, ref)
    return ref


def _record(contact):
    return dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pose, expected', [(GAP, False), (CAP, True)])
def test_pair_and_entry(pose, expected, dtype):
    mjm = _model(dtype)
    ref = _reference(mjm, (pose, GAP), dtype)
    pair = (mjm.geom('first').id, mjm.geom('cylinder').id)
    inputs = [value.astype(dtype)[None] for geom in pair for value in
              (ref.geom_xpos[geom], ref.geom_xmat[geom].reshape(3, 3), mjm.geom_size[geom])]
    valid, dist, pos, frame = ellipsoid_cylinder_pair(*inputs)
    assert ref.ncon == int(expected)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, [expected])
    if expected:
        np.testing.assert_array_equal(ref.contact.geom, [pair])
        testing.assert_fields(dict(contact_dist=dist[0], contact_pos=pos[0], contact_frame=frame[0]),
                              _record(ref.contact[0]), SEGMENT, dtype=dtype)
    _check_entry(mjm, [ref], [(pose, GAP)], dtype)


def _check_entry(mjm, refs, poses, dtype):
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat for ref in refs]).reshape(len(refs), -1, 3, 3).astype(dtype))
    layout = make_contact_layout(model)
    cylinder = mjm.geom('cylinder').id
    pairs = [(mjm.geom(name).id, cylinder) for name in ('first', 'second')]
    slots = []
    for pair in pairs:
        ((pair_id, slot, width),) = layout.candidates[(*sorted(pair), 3)]
        assert width == 1 and slot != pair_id
        slots.append(slot)
    assert len(set(slots)) == 2 and min(slots) > 0 and max(slots) < layout.ncand - 1
    foreign = np.setdiff1d(np.arange(layout.ncand), slots)
    for field in FIELDS:
        array = getattr(data, field)
        array[:] = 10 + np.arange(array.size).reshape(array.shape)
    data.pair_hit.fill(False)
    data.contact_dist.fill(77)
    before = {key: value.copy() for key, value in vars(data).items() if isinstance(value, np.ndarray)}
    result = run_segment(model, data, SEGMENT, device='reference')
    for field, original in before.items():
        np.testing.assert_array_equal(getattr(data, field), original)
        if field in FIELDS:
            np.testing.assert_array_equal(getattr(result, field)[:, foreign], original[:, foreign])
        else:
            np.testing.assert_array_equal(getattr(result, field), original)

    for env, (ref, locations) in enumerate(zip(refs, poses, strict=True)):
        records = {tuple(contact.geom): _record(contact) for contact in ref.contact}
        active = [location != GAP for location in locations]
        assert ref.ncon == sum(active)
        assert records.keys() == {pair for pair, hit in zip(pairs, active, strict=True) if hit}
        np.testing.assert_array_equal(result.cand_dist[env, slots] < 0, active)
        for slot, pair, location in zip(slots, pairs, locations, strict=True):
            dist, pos, frame = (getattr(result, key)[env, slot] for key in FIELDS)
            if pair not in records:
                assert dist == CONTACT_INACTIVE_DIST
                np.testing.assert_array_equal(pos, 0)
                np.testing.assert_array_equal(frame, 0)
                continue
            got = dict(contact_dist=dist, contact_pos=pos, contact_frame=frame)
            want = records[pair]
            if location == TIE and dtype == np.float32:
                fields = {(name, field): getattr(ref, 'geom_' + field)[geom] for name, geom in
                          zip(('ellipsoid', 'cylinder'), pair, strict=True) for field in ('xpos', 'xmat')}
                want = _rounded_candidate(got, fields, {key: np.asarray(value)[None] for key, value in want.items()})
            testing.assert_fields(got, want, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_slots(dtype):
    poses = [(CAP, GAP), (GAP, BOTTOM), (GAP, GAP), (CAP, BOTTOM), (TIE, GAP)]
    mjm = _model(dtype)
    _check_entry(mjm, [_reference(mjm, locations, dtype) for locations in poses], poses, dtype)
