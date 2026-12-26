"""Cylinder pair contacts of the non-native CCD perturbation path, checked against MuJoCo C contacts.
"""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts
from tests.support.fixtures import assert_fields, model, staged

SEGMENT = 'narrowphase_cylinder_cylinder'
POSES = {
    'separated': ((0.8, 0, 0), (0, 0, 0)),
    'side': ((0.35, 0.01, 0.02), (0, 0, 0)),
    'cap': ((0, 0, 0.55), (0, 0, 0)),
    'tilted': ((0.35, 0.01, 0.02), (12, 8, 3)),
    'tilted_side': ((0.32, 0, 0.05), (25, 0, 0)),
    'touch': ((0.4, 0, 0), (0, 0, 0)),
    'margin': ((0.408, 0, 0), (0, 0, 0)),
}


def _scene(tmp_path, margin=0, multiccd=True, second_size='.2 .3'):
    path = tmp_path / 'cylinders.xml'
    path.write_text(f'''<mujoco>
      <option><flag nativeccd="disable" multiccd="{'enable' if multiccd else 'disable'}"/></option>
      <default><geom type="cylinder" size=".2 .3" contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="base"/><geom name="other" pos="2 0 0"/>
        <body><freejoint/><geom name="first"/></body><body><freejoint/><geom name="second" size="{second_size}"/></body>
      </worldbody><contact><pair geom1="base" geom2="first" margin="{margin}"/>
      <pair geom1="other" geom2="second" margin="{margin}"/></contact></mujoco>''')
    return model(path)


def _batch(mjm, cases):
    sources = []
    for pair_cases in cases:
        source = mujoco.MjData(mjm)
        for pair, case in enumerate(pair_cases):
            offset, angles = POSES[case]
            qpos = source.qpos[7 * pair:7 * pair + 7]
            qpos[:3] = mjm.geom_pos[pair] + offset
            mujoco.mju_euler2Quat(qpos[3:], np.deg2rad(angles), 'xyz')
        sources.append(source)
    return staged(mjm, sources, 'mj_kinematics'), staged(mjm, sources, 'mj_forward')


def _contacts(mjm, poses, dtype, multiccd=True):
    pos = np.stack([source.geom_xpos for source in poses]).astype(dtype)
    mat = np.stack([source.geom_xmat for source in poses]).astype(dtype).reshape(pos.shape + (3,))
    size = mjm.geom_size.astype(dtype)
    return cylinder_cylinder_contacts(pos[:, :2], mat[:, :2], size[:2], pos[:, 2:], mat[:, 2:], size[2:],
                                      margin=mjm.pair_margin, ccd_iterations=mjm.opt.ccd_iterations,
                                      ccd_tolerance=mjm.opt.ccd_tolerance, multiccd=multiccd)


def _check(actual, references, dtype):
    valid, dist, pos, frame = actual
    assert valid.dtype == np.bool_ and valid.shape == (len(references), 2, 5)
    for field in (dist, pos, frame):
        assert field.dtype == dtype
        assert not field[~valid].any()
    for env, reference in enumerate(references):
        for pair in range(2):
            mask = valid[env, pair]
            con = reference.contact
            select = (con.geom1 == pair) & (con.geom2 == pair + 2)
            count = np.count_nonzero(select)
            assert mask.sum() == count, (env, pair)
            if not count:
                continue
            want = dict(contact_dist=con.dist[select], contact_pos=con.pos[select],
                        contact_frame=con.frame[select].reshape(count, 3, 3))
            points = pos[env, pair, mask]
            order = list(min(permutations(range(count)), key=lambda perm:
                             np.sum((points[list(perm)] - want['contact_pos'])**2)))
            got = dict(contact_dist=dist[env, pair, mask][order], contact_pos=points[order],
                       contact_frame=frame[env, pair, mask][order])
            assert_fields(got, want, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('case', 'count'), [('separated', 0), ('side', 3), ('cap', 5), ('tilted', 1),
                                            ('tilted_side', 5), ('touch', 0)])
def test_full_contact_set(tmp_path, dtype, case, count):
    mjm = _scene(tmp_path)
    poses, refs = _batch(mjm, [(case, 'separated')])
    assert refs[0].ncon == count
    _check(_contacts(mjm, poses, dtype), refs, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch_isolation(tmp_path, dtype):
    mjm = _scene(tmp_path)
    cases = [('cap', 'side'), ('tilted', 'separated'), ('separated', 'cap')]
    poses, refs = _batch(mjm, cases)
    first = _contacts(mjm, poses, dtype)
    _check(first, refs, dtype)
    cases[1] = ('side', 'tilted')
    poses, refs = _batch(mjm, cases)
    changed = _contacts(mjm, poses, dtype)
    _check(changed, refs, dtype)
    for before, after in zip(first, changed, strict=True):
        np.testing.assert_array_equal(before[[0, 2]], after[[0, 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_margin_without_perturbation(tmp_path, dtype):
    mjm = _scene(tmp_path, margin=0.01, multiccd=False)
    poses, refs = _batch(mjm, [('margin', 'cap')])
    assert refs[0].ncon == 2 and refs[0].contact.dist[0] > 0
    _check(_contacts(mjm, poses, dtype, multiccd=False), refs, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unequal_cylinders(tmp_path, dtype):
    mjm = _scene(tmp_path, second_size='.17 .36')
    rng = np.random.default_rng(71)
    sources = [mujoco.MjData(mjm) for _ in range(7)]
    for source in sources:
        for pair, qpos in enumerate(source.qpos.reshape(2, 7)):
            qpos[:3] = mjm.geom_pos[pair] + rng.uniform([.18, -.2, -.28], [.42, .2, .28])
            mujoco.mju_euler2Quat(qpos[3:], rng.uniform(-0.6, 0.6, 3), 'xyz')
    refs = staged(mjm, sources, 'mj_forward')
    assert any(np.any(ref.contact.geom2 == 3) for ref in refs)
    _check(_contacts(mjm, staged(mjm, sources, 'mj_kinematics'), dtype), refs, dtype)
