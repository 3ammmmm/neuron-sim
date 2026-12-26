"""Common world rotations of the equal-size, face-on dodecahedra."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_convex_face_four import HEIGHT, _mesh, _pentagon
from tests.contact.convex_ccd.test_convex_face_selection import SEGMENT, _ids, _legal_groups


def _rotation(step):
    quat, matrix = np.empty(4), np.empty(9)
    axis = np.array([1., 2., 3.]) / np.sqrt(14.)
    mujoco.mju_axisAngle2Quat(quat, axis, step * .17)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _inputs(step, dtype):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{_mesh('solid', 1.25)}</asset><worldbody>
      <geom type="mesh" mesh="solid"/><body><freejoint/><geom type="mesh" mesh="solid"/></body>
      </worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    state.qpos[:3] = (0, 0, 2.5 * HEIGHT - .125)
    state.qpos[3:] = (np.cos(np.pi / 2), 0, 0, 1)
    mujoco.mj_kinematics(mjm, state)
    rotation = _rotation(step)
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1, dtype).replace(
        geom_xpos=(state.geom_xpos @ rotation.T)[None].astype(dtype),
        geom_xmat=(rotation @ state.geom_xmat.reshape(2, 3, 3))[None].astype(dtype))
    state.geom_xpos[:] = data.geom_xpos[0]
    state.geom_xmat[:] = data.geom_xmat[0].reshape(2, 9)
    mjm.mesh_polynormal[:] = mjm.mesh_polynormal.astype(dtype)
    mujoco.mj_collision(mjm, state)
    polygon = np.column_stack((1.25 * _pentagon(0), np.full(5, 1.25 * HEIGHT - .0625)))
    return model, data, mjm, state, polygon @ rotation.T


@pytest.mark.parametrize('step', [1, 2, 3, 4, 7, 11, 211])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotated_contacts(step, dtype, monkeypatch):
    from tests.support.mujoco_reference import metrics

    model, data, mjm, state, _ = _inputs(step, dtype)
    result = numpy_ref.run(model, data)
    slots = result.contact_cand[0, result.contact_cand[0] >= 0]
    assert len(slots) == result.ncon.item() == state.ncon == 4
    pos, dist, frame = result.cand_pos[0, slots], result.cand_dist[0, slots], result.cand_frame[0, slots]
    contact = state.contact
    if dtype == np.float64:
        order = _ids(pos, contact.pos)
        np.testing.assert_array_equal(np.sort(order), np.arange(4))
        want = dict(cand_pos=contact.pos[order], cand_dist=contact.dist[order],
                    cand_frame=contact.frame[order].reshape(4, 3, 3))
    else:
        patch = metrics.face_patch(mjm, state, 0, 1)
        assert patch is not None
        want = dict(cand_pos=np.stack([metrics.hull_project(point, patch) for point in pos]),
                    cand_dist=contact.dist.min(), cand_frame=contact.frame.reshape(4, 3, 3))
        dist = dist.min()
    testing.assert_fields(dict(cand_pos=pos, cand_dist=dist, cand_frame=frame), want, SEGMENT, 'convex', dtype)


def test_world_clip_contour(monkeypatch):
    model, data, _, _, polygon = _inputs(211, np.float64)
    contours = []
    reduce = numpy_ref._reduce

    def observe(poly, valid, edge, ends):
        assert not edge.any()
        contours.append(poly[valid])
        return reduce(poly, valid, edge, ends)

    monkeypatch.setattr(numpy_ref, '_reduce', observe)
    numpy_ref.run(model, data)
    contour, = contours
    incident = polygon - .0625 * _rotation(211)[:, 2]
    corners = _ids(contour, incident)
    np.testing.assert_array_equal(np.sort(corners), np.arange(len(incident)))
    testing.assert_fields({'contact_pos': contour}, {'contact_pos': incident[corners]}, SEGMENT)


def test_virtual_hull_returns_local_normal():
    model, data, _, state, _ = _inputs(4, np.float64)
    (_, _, _, hull_a, hull_b, _, _, _), = numpy_ref.tables(model)
    poses = [(data.geom_xpos[:, geom], data.geom_xmat[:, geom]) for geom in (0, 1)]
    dist, _, normal, hit = numpy_ref._collide(*poses, hull_a, hull_b, features_a=None, features_b=None,
                                              margin=np.float64(0), model=None, first=None, second=None)
    np.testing.assert_array_equal(hit, [[True, False, False, False]])
    world_normal = poses[1][1][0] @ normal[0, 0]
    testing.assert_fields(dict(cand_dist=dist[0, 0], cand_frame=world_normal),
                          dict(cand_dist=state.contact.dist.min(), cand_frame=state.contact.frame[0, :3]),
                          SEGMENT, 'convex')


def test_second_vertex_and_mixed_groups():
    """Cut one corner of a pentagon at the midpoints of its two sides."""
    face = np.column_stack((_pentagon(0), np.ones(5)))
    clipped = np.vstack(((face[-1] + face[0]) / 2, (face[0] + face[1]) / 2, face[1:]))
    groups = _legal_groups(clipped)
    assert groups == {(0, 2, 3, 4), (1, 3, 4, 5), (2, 3, 4, 5)}
    rotation = _rotation(4)
    polygon = clipped @ rotation.T
    cut = clipped[1, 0]
    ref = np.array([[-2, -2, 1], [-2, 2, 1], [cut, 2, 1], [cut, -2, 1], [cut, -2, 1]])
    poly, valid = numpy_ref._polygon_clip((ref @ rotation.T)[None], (face @ rotation.T)[None],
                                          np.arange(5)[None] < 4, np.array([5]), rotation[:, 2][None])
    contour = poly[valid]
    contour = np.roll(contour, -_ids(polygon[:1], contour)[0], axis=0)
    testing.assert_fields({'contact_pos': contour}, {'contact_pos': polygon}, SEGMENT)
    indices = numpy_ref._reduce(contour[None], np.ones((1, 6), bool), np.array([False]), contour[None, :2])[0]
    assert indices[1] == 2 and tuple(indices) in groups

    mixed = (0, 1, 3, 4)
    assert set(mixed) <= set.union(*map(set, groups)) and mixed not in groups


def test_nearby_but_outside_side():
    ref = np.array([[[0, 0, 0], [0, 1, 0], [16, 1, 0], [16, 0, 0]]], np.float32)
    incident = np.array([[[1, -2e-6, 0], [1, -1e-6, 0], [2, -1e-6, 0], [2, -2e-6, 0]]], np.float32)
    _, valid = numpy_ref._polygon_clip(ref, incident, np.ones((1, 4), bool), np.array([4]),
                                       np.array([[0, 0, 1]], np.float32))
    assert not valid.any()
