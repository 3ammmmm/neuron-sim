"""Compare pair-local prism slots with an isolated C collision, without a candidate layout.

Check the pair cap against MuJoCo 4.1.0's isolated hfield collision.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_capsule_pair as pair
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair
from neuron_sim.runtime import loader
from tests.support import fixtures as testing

SEPARATED = (.25, .06, 1.25)
INSIDE = (.36, .23, .55)
BOUNDARY = (.03, .18, .53)
DEEP = (.2, .28, .33)


def _compare_pair(mjm, sources, terrain, capsule, dtype):
    refs = testing.staged(mjm, sources, 'mj_kinematics')
    model = loader.put_model(mjm).cast(dtype)
    pos = np.stack([ref.geom_xpos for ref in refs]).astype(dtype)
    mat = np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype)
    mjm.geom_size[:] = model.geom_size
    mjm.hfield_size[:] = model.hfield_size
    mjm.geom_margin[:] = model.geom_margin
    for env, ref in enumerate(refs):
        ref.geom_xpos[:] = pos[env]
        ref.geom_xmat[:] = mat[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, ref)
    result = hfield_capsule_pair(make_convex(model).hfields[model.geom_dataid[terrain]],
                                 pos[:, terrain], mat[:, terrain], pos[:, capsule], mat[:, capsule],
                                 model.geom_size[capsule], (terrain, capsule), model.geom_margin[terrain])
    return result, refs


def _scene(positions, dtype, rotated=False, margin=0, crowded=False):
    quat = '.92 .15 -.2 .28' if rotated else '1 0 0 0'
    rows, cols = (14, 18) if crowded else (4, 5)
    size = '.72 .15' if crowded else '.16 .35'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <asset><hfield name="terrain" nrow="{rows}" ncol="{cols}" size="2 1.5 .6 .4"/></asset>
      <worldbody><geom type="sphere" size=".1" contype="0" conaffinity="0"/>
        <geom type="hfield" hfield="terrain" pos=".4 -.2 .1" quat="{quat}" margin="{margin}"/>
        <body><freejoint/><geom type="capsule" size="{size}"/></body></worldbody></mujoco>''')
    row, col = np.indices((rows, cols))
    mjm.hfield_data[:] = (.1 + .135 * row / (rows-1) + .08 * col / (cols-1) + .018 * ((row + col) % 2)).ravel()
    terrain, capsule = 1, 2
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, mjm.geom_quat[terrain])
    sources = testing.states(mjm, len(positions))
    cap_quat = np.array([.98, .12, .15, 0])
    for source, position in zip(sources, positions, strict=True):
        source.qpos[:3] = mjm.geom_pos[terrain] + rotation.reshape(3, 3) @ position
        mujoco.mju_mulQuat(source.qpos[3:], mjm.geom_quat[terrain], cap_quat / np.linalg.norm(cap_quat))
    return _compare_pair(mjm, sources, terrain, capsule, dtype)


def _check(result, refs, dtype):
    rows, cols = refs[0].model.hfield_nrow[0], refs[0].model.hfield_ncol[0]
    assert result.valid.shape == (len(refs), 2 * (rows - 1) * (cols - 1))
    assert result.valid.dtype == np.bool_
    for env, ref in enumerate(refs):
        valid = result.valid[env]
        assert np.count_nonzero(valid) == ref.ncon
        np.testing.assert_array_equal(result.geom[env, valid], ref.contact.geom)
        want = dict(contact_dist=ref.contact.dist, contact_pos=ref.contact.pos,
                    contact_frame=ref.contact.frame.reshape(-1, 3, 3))
        got = dict(contact_dist=result.dist[env, valid], contact_pos=result.pos[env, valid],
                   contact_frame=result.frame[env, valid])
        assert all(field.dtype == dtype for field in got.values())
        testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('point,kind', [(SEPARATED, 'empty'), (INSIDE, 'single'), (BOUNDARY, 'multiple'),
                                        (DEEP, 'penetrating')], ids=['separated', 'interior', 'boundary', 'deep'])
def test_pair(dtype, point, kind):
    result, refs = _scene([point], dtype)
    _check(result, refs, dtype)
    if kind == 'empty':
        assert refs[0].ncon == 0
    elif kind == 'single':
        assert refs[0].ncon == 1
        np.testing.assert_array_equal(np.flatnonzero(result.valid[0]), [12])
    else:
        assert refs[0].ncon > 1
        assert len(np.unique(np.flatnonzero(result.valid[0]) // 2)) > 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_rotated_batch(dtype):
    positions = [BOUNDARY, SEPARATED, INSIDE, (-1.4, -.94, .49), (1.94, 1.52, .55), (2.6, 0, .5), BOUNDARY]
    result, refs = _scene(positions, dtype, rotated=True, margin=.025)
    _check(result, refs, dtype)
    assert {0, 1} <= {ref.ncon for ref in refs}
    assert refs[0].ncon > 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prism_limit(dtype):
    result, refs = _scene([(.07, .13, .55), SEPARATED], dtype, crowded=True)
    assert refs[0].ncon == mujoco.mjMAXCONPAIR
    _check(result, refs, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotated_terrain_sweep(dtype):
    positions = np.random.default_rng(14).uniform((-2, -1.5, -.35), (2, 1.5, .72), size=(129, 3))
    result, refs = _scene(positions, dtype, rotated=True, margin=.025)
    _check(result, refs, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_prism_side(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <asset><hfield name="flat" nrow="4" ncol="5" size="2 1.5 .6 .4"/></asset>
      <worldbody><geom type="hfield" hfield="flat"/>
        <body><freejoint/><geom type="capsule" size=".16 .35"/></body></worldbody></mujoco>''')
    center = np.array([.07, .19, .2])
    sources = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    sources[0].qpos[:3] = center
    sources[1].qpos[:3] = center.astype(np.float32)
    result, refs = _compare_pair(mjm, sources, 0, 1, dtype)
    assert all(ref.ncon == 2 for ref in refs)
    _check(result, refs, dtype)


AT_LIMIT = (.07, .13, .73)
OVER_LIMIT = (.07, .13, .42)


def _check_environment(result, raw, env, ref, point, dtype):
    valid, dist, pos = (field[env] for field in raw)
    candidates = np.flatnonzero(valid)
    slots = np.flatnonzero(result.valid[env])
    assert len(slots) == ref.ncon == mujoco.mjMAXCONPAIR
    if point == AT_LIMIT:
        assert len(candidates) == mujoco.mjMAXCONPAIR
        np.testing.assert_array_equal(slots, candidates)
    else:
        assert len(candidates) > mujoco.mjMAXCONPAIR
        assert valid[slots].all()
    np.testing.assert_array_equal(result.dist[env, slots], dist[slots])
    np.testing.assert_array_equal(result.pos[env, slots], pos[slots])

    contacts = ref.contact
    order = np.arange(ref.ncon)
    if dtype == np.float32 and point == OVER_LIMIT:
        order = _match_tied_prisms(pos[candidates], result.pos[env, slots], contacts.pos)
    got = dict(geom=result.geom[env, slots], contact_dist=result.dist[env, slots],
               contact_pos=result.pos[env, slots], contact_frame=result.frame[env, slots])
    want = dict(geom=contacts.geom[order], contact_dist=contacts.dist[order],
                contact_pos=contacts.pos[order], contact_frame=contacts.frame[order].reshape(-1, 3, 3))
    testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)


def _match_tied_prisms(candidates, selected, reference):
    """Every distinct point survives here; tied prisms can change only the C row order."""
    assert len(np.unique(reference, axis=0)) == len(np.unique(candidates, axis=0)) == len(reference)
    delta = selected[:, None] - reference
    order = np.argmin(np.sum(delta**2, axis=-1), axis=1)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(reference)))
    return order


@pytest.fixture
def run_pair(monkeypatch):
    original = pair._limit_contacts
    captured = []

    def capture(valid, dist, pos):
        captured.append((valid.copy(), dist.copy(), pos.copy()))
        return original(valid, dist, pos)

    monkeypatch.setattr(pair, '_limit_contacts', capture)

    def run(points, dtype):
        result, refs = _scene(points, dtype, crowded=True)
        raw, = captured
        captured.clear()
        for env, (point, ref) in enumerate(zip(points, refs, strict=True)):
            _check_environment(result, raw, env, ref, point, dtype)
        return result

    return run


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('point', [AT_LIMIT, OVER_LIMIT], ids=['at-limit', 'over-limit'])
def test_pair_limit(run_pair, dtype, point):
    run_pair([point], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_change_one_environment(run_pair, dtype, fixed):
    points = [AT_LIMIT, OVER_LIMIT]
    before = run_pair(points, dtype)
    points[1 - fixed] = points[fixed]
    after = run_pair(points, dtype)
    np.testing.assert_array_equal(after.valid[fixed], before.valid[fixed])
    slots = np.flatnonzero(before.valid[fixed])
    for field in ('geom', 'dist', 'pos', 'frame'):
        np.testing.assert_array_equal(getattr(after, field)[fixed, slots], getattr(before, field)[fixed, slots])
