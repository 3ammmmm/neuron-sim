from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref

SEGMENT = 'narrowphase_mesh_mesh'
TIE = 16 * np.finfo(np.float32).eps


def _scene():
    asset = Path(neuron_sim.asset('convex/meshes/dodecahedron.stl'))
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="solid" file="solid.stl" scale=".04 .04 .04"/></asset><worldbody>
      <geom type="mesh" mesh="solid"/><body><freejoint/><geom type="mesh" mesh="solid"/></body>
      </worldbody></mujoco>''', assets={'solid.stl': asset.read_bytes()})
    return model, mujoco.MjData(model)


def _pose(state):
    normal = np.array([1, 0, (1 + np.sqrt(5)) / 2])
    normal /= np.linalg.norm(normal)
    state.qpos[:3] = .626 * normal + [0, .02, 0] + .2 * np.cross(normal, [0, 1, 0])
    state.qpos[3:] = np.r_[np.cos(.1), np.sin(.1) * normal]


def _compare(got, expected, dtype):
    testing.assert_fields({'contact_' + key: value for key, value in got.items()},
                          {'contact_' + key: value for key, value in expected.items()}, SEGMENT, 'convex', dtype)


def _tied_patch(gjk32, model, state, ref, normal, incident, pos):
    arith = gjk32.Ar(float)
    moving = gjk32.geom_obj(arith, model, state, 1, 0, {})
    normals = model.mesh_polynormal @ state.geom_xmat[1].reshape(3, 3).T
    scores = normals @ normal
    tied = np.flatnonzero(scores - scores.min() <= TIE * abs(scores.min()))
    assert sorted(model.mesh_polyvertnum[tied]) == [3, 4]
    face_id, = tied[model.mesh_polyvertnum[tied] == len(incident)]
    face = gjk32.meshFace(arith, moving, face_id)
    _compare({'pos': incident}, {'pos': np.asarray(face)}, np.float32)
    points = gjk32.polygonClip(arith, len(ref) + len(face), ref, len(ref), face, len(face), normal, normals[face_id], 0)
    polygon = np.array([np.mean((first, second), axis=0) for first, second, _ in points])
    assert len(polygon) == 4
    indices = np.linalg.norm(pos[:, None] - polygon, axis=-1).argmin(axis=1)
    np.testing.assert_array_equal(np.sort(indices), np.arange(4))
    return polygon[indices]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_split_incident_face(monkeypatch, dtype):
    from tests.support.mujoco_reference import gjk32
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, state = _scene()
    _pose(state)
    mujoco.mj_kinematics(mjm, state)
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1, dtype).replace(
        geom_xpos=state.geom_xpos[None].astype(dtype), geom_xmat=state.geom_xmat.reshape(1, 2, 3, 3).astype(dtype))
    state.geom_xpos[:] = data.geom_xpos[0]
    state.geom_xmat[:] = data.geom_xmat.reshape(2, 9)
    mjm.mesh_polynormal[:] = mjm.mesh_polynormal.astype(dtype)
    mujoco.mj_collision(mjm, state)
    want = mjref.contacts(mjm, state)

    with patch.object(gjk32, 'polygonClip', wraps=gjk32.polygonClip) as replay_clip:
        replay = gjk32.pair_contacts(gjk32.Ar(float), mjm, state, 0, 1, 0, {})
    _compare({'pos': np.array([point for _, point, _ in replay])}, {'pos': want['pos']}, np.float64)
    replay_clip.assert_called_once()
    _, _, ref, _, face, _, normal, _, _ = replay_clip.call_args.args

    with (patch.object(numpy_ref, '_polygon_clip', wraps=numpy_ref._polygon_clip) as reference_clip,
          patch.object(numpy_ref, '_reduce', wraps=numpy_ref._reduce) as reduce):
        result = numpy_ref.run(model, data)
    live = result.contact_cand[0] >= 0
    assert state.ncon == live.sum() == result.ncon.item() == 4
    reference_clip.assert_called_once()
    assert reduce.call_args.args[1].sum() == 4
    reference, incident, mask, count, _ = reference_clip.call_args.args
    _compare({'pos': reference[mask]}, {'pos': np.asarray(ref)}, dtype)
    incident = incident[0, 0, :count.item()]
    got = {key: getattr(result, 'contact_' + key)[0, live].reshape(want[key].shape) for key in mjref.CONTACT_FIELDS}
    pairs, excused, problems = metrics.boundary_align(mjm, want, got, np.dtype(dtype).name)
    assert len(pairs) == 4 and not excused and not problems
    c_order, reference_order = np.array(pairs).T
    expected = {key: want[key][c_order] for key in got}
    actual = {key: value[reference_order] for key, value in got.items()}
    if dtype == np.float64:
        _compare({'pos': incident}, {'pos': np.asarray(face)}, dtype)
    else:
        expected['pos'] = _tied_patch(gjk32, mjm, state, ref, normal, incident, actual['pos'])
    _compare(actual, expected, dtype)
