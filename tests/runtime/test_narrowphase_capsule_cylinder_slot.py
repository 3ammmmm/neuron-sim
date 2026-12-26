"""Exercise the public segment with stale candidates between two other families."""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout

_SEGMENT = 'narrowphase_capsule_cylinder'


def _inputs(mjm, poses, dtype):
    for field in (mjm.geom_size, mjm.pair_margin, mjm.pair_gap):
        field[:] = field.astype(dtype)
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    refs = testing.states(mjm, len(poses))
    for ref, (offset, height, quat) in zip(refs, poses, strict=True):
        ref.qpos[:] = (offset, 0, height, *quat)
        mujoco.mj_kinematics(mjm, ref)
        ref.geom_xpos[:] = ref.geom_xpos.astype(dtype)
        ref.geom_xmat[:] = ref.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, ref)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat for ref in refs]).reshape(len(refs), -1, 3, 3).astype(dtype))
    return model, data, refs


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('multi', [True, False])
def test_pair_intervals(dtype, legacy, multi):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag nativeccd="{'disable' if legacy else 'enable'}" multiccd="{'enable' if multi else 'disable'}"/>
      </option><default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="plane" type="plane" size="1 1 .1" pos="0 0 -4"/>
        <geom name="near" type="cylinder" size=".3 .4"/>
        <geom name="far" type="cylinder" size=".3 .4" pos="2 0 0"/>
        <body><freejoint/><geom name="cap" type="capsule" size=".1 .2"/></body>
      </worldbody><contact><pair geom1="plane" geom2="cap"/><pair geom1="near" geom2="cap"/>
        <pair geom1="far" geom2="cap" margin=".01" gap=".005"/><pair geom1="near" geom2="far"/>
      </contact></mujoco>''')
    poses = [(0, .47, (.5, .5, .5, .5)), (2, .705, (1, 0, 0, 0)),
             (2, .713, (1, 0, 0, 0)), (0, .82, (1, 0, 0, 0))]
    model, data, refs = _inputs(mjm, poses, dtype)
    width = 5 if legacy and multi else 2
    assert [ref.ncon for ref in refs] == [width if multi else 1, 5 if legacy and multi else 1, 1, 0]
    layout = make_contact_layout(model)
    before, family, after = layout.families
    assert family.name == 'capsule_cylinder' and family.slots == slice(2, 2 + 2 * width)
    data.pair_hit[:] = False
    data.pair_hit[:, family.pairs] = True
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        values = getattr(data, name)
        values[:] = -1 - np.arange(values.size).reshape(values.shape)

    result = run_segment(model, data, _SEGMENT, device='reference')
    for name in ('cand_dist', 'cand_pos', 'cand_frame'):
        values = getattr(result, name)
        original = getattr(data, name)
        np.testing.assert_array_equal(original, -1 - np.arange(original.size).reshape(original.shape))
        for slots in (before.slots, after.slots):
            np.testing.assert_array_equal(values[:, slots], original[:, slots])

    np.testing.assert_array_equal(result.ncon, [refs[0].ncon, refs[1].ncon, 0, 0])
    for env, ref in enumerate(refs):
        expected_active = []
        for index, pair in enumerate(layout.pair_geom[family.pairs]):
            begin = family.slots.start + index * width
            interval = np.arange(begin, begin + width)
            valid = result.cand_dist[env, interval] != dtype(CONTACT_INACTIVE_DIST)
            slots = interval[valid]
            records = np.flatnonzero(np.all(ref.contact.geom == pair, axis=1))
            assert len(slots) == len(records), f'env {env}, pair {pair}: record count'
            if dtype == np.float32 and len(records) > 1:
                points = result.cand_pos[env, slots]
                records = np.asarray(min(permutations(records), key=lambda order:
                                         np.sum((points - ref.contact.pos[list(order)])**2)))
            np.testing.assert_array_equal(result.cand_pos[env, interval[~valid]], 0)
            np.testing.assert_array_equal(result.cand_frame[env, interval[~valid]], 0)
            want = dict(contact_dist=ref.contact.dist[records], contact_pos=ref.contact.pos[records],
                        contact_frame=ref.contact.frame[records].reshape(-1, 3, 3))
            got = {'contact_' + name: getattr(result, 'cand_' + name)[env, slots] for name in ('dist', 'pos', 'frame')}
            testing.assert_fields(got, want, _SEGMENT, dtype=dtype)
            active = ref.contact.dist[records] < ref.contact.includemargin[records]
            expected_active.extend(slots[active])
            rows = np.flatnonzero(np.isin(result.contact_cand[env], slots[active]))
            np.testing.assert_array_equal(result.contact_cand[env, rows], slots[active])
            np.testing.assert_array_equal(result.contact_geom[env, rows], ref.contact.geom[records[active]])
            testing.assert_fields({name: getattr(result, name)[env, rows] for name in want},
                                  {name: values[active] for name, values in want.items()}, _SEGMENT, dtype=dtype)
        actual = result.contact_cand[env]
        np.testing.assert_array_equal(actual[actual >= 0], expected_active)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('radius', [.125 - 2**-30, .125 - 2**-27])
def test_sidewall_boundary(dtype, radius):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option><flag nativeccd="disable" multiccd="disable"/></option>
        <worldbody><geom type="cylinder" size=".25 .5"/>
        <body><freejoint/><geom type="capsule" size="{radius} .25"/></body></worldbody></mujoco>''')
    model, data, (ref,) = _inputs(mjm, [(0, .75, (1, 0, 0, 0))], dtype)
    assert ref.ncon == 1
    data.pair_hit[:] = True
    result = run_segment(model, data, _SEGMENT, device='reference')
    np.testing.assert_array_equal(result.ncon, [1])
    np.testing.assert_array_equal(result.contact_cand, [[0, -1]])
    record = ref.contact[0]
    frame = record.frame.reshape(3, 3)
    if dtype == np.float32:
        np.testing.assert_array_equal(record.pos[:2], 0)
        flat, quarter_side = .5 - abs(record.pos[2]), .25 * .25
        assert abs(flat - quarter_side) <= 16 * np.finfo(dtype).eps * max(flat, quarter_side)
        tangent = np.array([0., 1., 0.])
        normals = [np.array([0., 0., -1.]), np.array([-1., 0., -1.]) / np.sqrt(2.)]
        frames = [np.stack((normal, tangent, np.cross(normal, tangent))) for normal in normals]
        frame = min(frames, key=lambda candidate: np.linalg.norm(result.cand_frame[0, 0] - candidate))
    want = dict(contact_dist=record.dist, contact_pos=record.pos, contact_frame=frame)
    for prefix in ('cand_', 'contact_'):
        got = {'contact_' + name: getattr(result, prefix + name)[0, 0] for name in ('dist', 'pos', 'frame')}
        testing.assert_fields(got, want, _SEGMENT, dtype=dtype)
