"""Check the whole local manifold against an unconstrained single-pair C scene.
"""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.narrowphase.capsule_cylinder_contacts import capsule_cylinder_contacts

_POSES = (((0, 0, .82), (1, 0, 0, 0)), ((.38, 0, 0), (1, 0, 0, 0)),
          ((0, 0, .47), (.5, .5, .5, .5)), ((.32, .09, .62), (.96, .28, 0, 0)),
          ((.18, 0, -.47), (.5, .5, .5, .5)), ((.36, .10, .2), (1, 0, 0, 0)),
          ((0, 0, .55), (1, 0, 0, 0)))


def _scene(dtype, options='', poses=_POSES, reverse=False, margin=0):
    cyl_radius, cyl_half, cap_radius, cap_half, margin = np.array([.3, .4, .1, .2, margin], dtype).astype(np.float64)
    cylinder = f'<body><geom name="cyl" type="cylinder" size="{cyl_radius} {cyl_half}"/></body>'
    capsule = f'<body><freejoint/><geom name="cap" type="capsule" size="{cap_radius} {cap_half}"/></body>'
    bodies = capsule + cylinder if reverse else cylinder + capsule
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><size memory="2M"/><option><flag {options}/></option>'
                                         f'<worldbody>{bodies}</worldbody><contact><pair geom1="cyl" geom2="cap" '
                                         f'margin="{margin}"/></contact></mujoco>')
    sources = testing.states(mjm, len(poses))
    for source, (pos, quat) in zip(sources, poses, strict=True):
        source.qpos[:] = (*pos, *quat)
    refs = testing.staged(mjm, sources, 'mj_kinematics')
    ids = mjm.geom('cap').id, mjm.geom('cyl').id
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    for ref in refs:
        ref.geom_xpos[:] = ref.geom_xpos.astype(dtype).astype(np.float64)
        ref.geom_xmat[:] = ref.geom_xmat.astype(dtype).astype(np.float64)
        mujoco.mj_collision(mjm, ref)
    args = []
    for geom in ids:
        args.extend((np.stack([ref.geom_xpos[geom] for ref in refs]).astype(dtype),
                     np.stack([ref.geom_xmat[geom].reshape(3, 3) for ref in refs]).astype(dtype),
                     mjm.geom_size[geom].astype(dtype)))
    result = capsule_cylinder_contacts(*args, margin=margin, disableflags=mjm.opt.disableflags,
                                       ccd_tolerance=mjm.opt.ccd_tolerance, ccd_iterations=mjm.opt.ccd_iterations)
    return result, refs, ids


def _tied_frames(ref, ids, point):
    """Evaluate both mjc_fixNormal branches at the double-precision C witness."""
    cap, cyl = ids
    cap_mat, cyl_mat = ref.geom_xmat[list(ids)].reshape(2, 3, 3)
    radial = cyl_mat.T @ (point - ref.geom_xpos[cyl])
    radius, half_length = ref.model.geom_size[cyl, :2]
    flat = abs(half_length - abs(radial[2]))
    round_quarter = .25 * abs(radius - np.linalg.norm(radial[:2]))
    if (abs(radial[2]) > .95 * half_length or
            abs(flat - round_quarter) > 16 * float(np.finfo(np.float32).eps) * max(flat, round_quarter)):
        return ()

    cap_local = cap_mat.T @ (point - ref.geom_xpos[cap])
    cap_half = ref.model.geom_size[cap, 1]
    cap_local[2] -= np.clip(cap_local[2], -cap_half, cap_half)
    radial[2] = 0
    mujoco.mju_normalize3(cap_local)
    mujoco.mju_normalize3(radial)
    cap_normal = cap_mat @ cap_local
    frames = []
    for normal in (cap_normal, cap_normal - cyl_mat @ radial):
        mujoco.mju_normalize3(normal)
        tangent = [0., 1., 0.] if abs(normal[1]) < .5 else [0., 0., 1.]
        third = np.cross(normal, tangent)
        mujoco.mju_normalize3(third)
        frames.append(np.stack((normal, np.cross(third, normal), third)))
    return frames


def _check(result, refs, ids, dtype):
    mask, dist, pos, frame = result
    assert mask.dtype == bool and mask.shape[0] == len(refs)
    assert (dist.shape, pos.shape, frame.shape) == (mask.shape, (*mask.shape, 3), (*mask.shape, 3, 3))
    assert dist.dtype == pos.dtype == frame.dtype == dtype
    for env, ref in enumerate(refs):
        slots = np.flatnonzero(mask[env])
        assert slots.size == ref.ncon, f'env {env}: record count'
        if not slots.size:
            continue
        records = ref.contact
        reversed_pair = np.all(records.geom == ids[::-1], axis=1)
        assert np.all(reversed_pair | np.all(records.geom == ids, axis=1))
        ref_frame = records.frame.copy().reshape(-1, 3, 3)
        ref_frame[reversed_pair, 0] *= -1
        ref_frame[reversed_pair, 2] *= -1
        order = list(min(permutations(range(ref.ncon)), key=lambda perm: np.sum(
            (pos[env, slots] - records.pos[list(perm)])**2)))
        got = dict(contact_dist=dist[env, slots], contact_pos=pos[env, slots], contact_frame=frame[env, slots])
        want = dict(contact_dist=records.dist[order], contact_pos=records.pos[order], contact_frame=ref_frame[order])
        if dtype == np.float32 and ref.model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD:
            for index, point in enumerate(want['contact_pos']):
                candidates = _tied_frames(ref, ids, point)
                if candidates:
                    actual = got['contact_frame'][index]
                    want['contact_frame'][index] = min(candidates, key=lambda item: np.linalg.norm(actual - item))
        testing.assert_fields(got, want, 'narrowphase_capsule_cylinder', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('legacy', [False, True])
def test_mixed(dtype, legacy):
    result, refs, ids = _scene(dtype, 'nativeccd="disable"' if legacy else '')
    assert refs[0].ncon == 0 and refs[2].ncon >= 2
    _check(result, refs, ids, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('legacy', [False, True])
def test_single_contact(dtype, legacy):
    options = 'multiccd="disable"' + (' nativeccd="disable"' if legacy else '')
    result, refs, ids = _scene(dtype, options, [((0, 0, .705), (1, 0, 0, 0))], reverse=True, margin=.01)
    assert refs[0].ncon == 1 and refs[0].contact.dist[0] > 0
    _check(result, refs, ids, dtype)


@pytest.mark.parametrize('legacy', [False, True])
def test_lost_secondary_record(legacy):
    result, refs, ids = _scene(np.float64, 'nativeccd="disable"' if legacy else '', [_POSES[2]])
    _check(result, refs, ids, np.float64)
    mask = result[0].copy()
    mask[0, np.flatnonzero(mask[0])[1]] = False
    with pytest.raises(AssertionError, match='record count'):
        _check((mask, *result[1:]), refs, ids, np.float64)
