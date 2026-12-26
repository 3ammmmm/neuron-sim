import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts


def _case(index, dtype, translation):
    rng = np.random.default_rng([908, index])
    capsule = rng.uniform([.04, .12], [.13, .4])
    ellipsoid = rng.uniform(.05, .18, 3)
    origin = rng.uniform(-.5, .5, 3)
    quats = rng.normal(size=(2, 4))
    iterations = (1, 3, 35)[index % 3]
    if index == 300:
        capsule, ellipsoid = [.08, .32], [.15, .10, .06]
        origin, quats = np.array([.02, -.014, .031]), np.array([[4, 4, 9, -2], [-10, 7, 2, 1]])
        iterations = 35
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option ccd_iterations="{iterations}"/><worldbody>
      <body><freejoint/><geom type="capsule" size="{' '.join(map(str, capsule))}"/></body>
      <body><freejoint/><geom type="ellipsoid" size="{' '.join(map(str, ellipsoid))}"/></body>
      </worldbody></mujoco>''')
    state = mujoco.MjData(model)
    state.qpos[3:7], state.qpos[10:14] = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    origin = origin + translation
    state.qpos[:3] = origin
    mujoco.mj_kinematics(model, state)
    cap_mat, ell_mat = state.geom_xmat.reshape(2, 3, 3)
    axis = cap_mat[:, 2]
    normal = rng.normal(size=3)
    normal /= np.linalg.norm(normal)
    if index == 300:
        offset = [.03, -.01, -.16]
    elif index % 4 == 0:
        offset = rng.uniform(-.8, .8) * capsule[1] * axis + .3 * min(ellipsoid) * normal
    elif index % 4 == 1:
        offset = rng.uniform(-1, 1) * capsule[1] * axis + rng.uniform(.02, .2) * normal
    else:
        local = ell_mat.T @ normal * ellipsoid
        surface = ell_mat @ (local / np.linalg.norm(local) * ellipsoid)
        gap = rng.uniform(1e-7, 1e-4) if index % 4 == 3 else -rng.uniform(1e-6, .015)
        offset = np.sign(axis @ normal) * capsule[1] * axis + (capsule[0] + gap) * normal + surface
    state.qpos[7:10] = origin + offset
    mujoco.mj_kinematics(model, state)
    pos, mat, size = (value.astype(dtype) for value in
                      (state.geom_xpos, state.geom_xmat.reshape(2, 3, 3), model.geom_size))
    state.geom_xpos[:], state.geom_xmat[:], model.geom_size[:] = pos, mat.reshape(2, 9), size
    mujoco.mj_collision(model, state)
    return model, state, contacts(pos[0], mat[0], size[0], pos[1], mat[1], size[1],
                                  ccd_tolerance=model.opt.ccd_tolerance, ccd_iterations=iterations)


@pytest.mark.parametrize('index,translation', [
    *(pytest.param(index, 0, id=str(index)) for index in range(300)),
    pytest.param(300, 0, id='normal-x'),
    pytest.param(300, (256, -128, 64), id='translated-normal-x'),
])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_conformance(index, translation, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    model, state, (valid, dist, pos, frame) = _case(index, dtype, translation)
    assert valid.dtype == np.bool_ and dist.dtype == pos.dtype == frame.dtype == dtype
    if valid:
        assert dist < 0
    else:
        assert not (dist.any() or pos.any() or frame.any())
    if dtype == np.float64 or index == 300:
        assert int(valid) == state.ncon
    if index == 300:
        assert valid
    want = mjref.contacts(model, state)
    got = dict(dist=dist[valid], pos=pos[valid], geom=np.array([0, 1])[valid], includemargin=np.zeros(int(valid)))
    level = np.dtype(dtype).name
    pairs, _, problems = metrics.boundary_align(model, want, got, level)
    assert not problems, problems
    key = segments.tolerance_key(segments.get('narrowphase_capsule_ellipsoid'), mjm=model)
    for reference, actual in pairs:
        ref = state.contact[reference]
        fields = dict(contact_dist=got['dist'][actual], contact_pos=got['pos'][actual])
        expected = dict(contact_dist=ref.dist, contact_pos=ref.pos)
        if not metrics.shallow_frame(model, ref.geom, ref.dist, ref.pos, level):
            alternate = metrics.seed_frame(ref.frame, frame, level)
            fields['contact_frame'] = frame.ravel()
            expected['contact_frame'] = ref.frame if alternate is None else alternate
        assert_fields(fields, expected, key, dtype=dtype)
