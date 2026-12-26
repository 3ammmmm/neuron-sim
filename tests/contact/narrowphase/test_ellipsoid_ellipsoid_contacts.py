"""Single-pair native CCD against independently reconstructed C inputs."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_contacts import contacts
from neuron_sim.types import Option


def _rotation(axis, angle, dtype):
    quat = np.empty(4)
    mujoco.mju_axisAngle2Quat(quat, np.array(axis) / np.linalg.norm(axis), angle)
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3).astype(dtype)


def _model(sizes, opt):
    bodies = ''.join(f'<body><freejoint/><geom type="ellipsoid" size="{" ".join(map(str, size.tolist()))}"/></body>'
                     for size in sizes)
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')
    model.opt.ccd_iterations, model.opt.ccd_tolerance = opt.ccd_iterations, opt.ccd_tolerance
    np.testing.assert_array_equal(model.geom_size, sizes)
    return model


def _reference(model, centers, rotations, expected):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[:] = centers
    data.geom_xmat[:] = rotations.reshape(2, 9)
    mujoco.mj_collision(model, data)
    assert data.ncon == expected
    if data.ncon:
        assert tuple(data.contact.geom[0]) == (0, 1)
        return dict(contact_dist=data.contact.dist[0], contact_pos=data.contact.pos[0].copy(),
                    contact_frame=data.contact.frame[0].reshape(3, 3).copy())


def _axial_candidates(sizes, centers, rotations, opt, direct):
    """Re-solve the same geometry with exchanged labels and a world half-turn about x."""
    np.testing.assert_array_equal(centers[:, 1:], 0)
    np.testing.assert_array_equal(rotations, np.tile(np.eye(3), (2, 1, 1)))
    candidates = {}
    for order in (1, -1):
        model = _model(sizes[::order], opt)
        for turn in (1, -1):
            rotation = np.diag([1, turn, turn])
            record = _reference(model, centers[::order] @ rotation, rotation @ rotations[::order], 1)
            record['contact_pos'] = record['contact_pos'] @ rotation
            frame = record['contact_frame'] @ rotation
            assert abs(frame[0, 1]) < .5
            record['contact_frame'] = frame * np.array([order, turn, order * turn])[:, None]
            reflection = np.array([1, order * turn, turn])
            np.testing.assert_allclose(record['contact_pos'], direct['contact_pos'] * reflection,
                                       rtol=16 * np.finfo(np.float32).eps, atol=0)
            np.testing.assert_allclose(record['contact_frame'][0], direct['contact_frame'][0] * reflection,
                                       rtol=16 * np.finfo(np.float32).eps, atol=0)
            assert abs(record['contact_dist'] - direct['contact_dist']) <= (
                16 * np.finfo(np.float32).eps * abs(direct['contact_dist']))
            candidates[tuple(np.sign(record['contact_pos'][1:]))] = record
    assert len(candidates) == 4
    return candidates


def _compare(sizes, positions, matrices, opt, expected, *, axial=False):
    dtype = positions.dtype
    opt = replace(opt, ccd_tolerance=float(dtype.type(opt.ccd_tolerance)))
    model = _model(sizes, opt)
    valid, dist, pos, frame = contacts(*sizes, positions[:, 0], matrices[:, 0], positions[:, 1], matrices[:, 1], opt)
    assert valid.shape == dist.shape == (len(positions),) and valid.dtype == bool
    assert pos.shape == (len(valid), 3) and frame.shape == (len(valid), 3, 3)
    for row, (centers, rotations) in enumerate(zip(positions, matrices, strict=True)):
        want = _reference(model, centers, rotations, expected[row])
        assert int(valid[row]) == expected[row]
        if want is not None:
            got = dict(contact_dist=dist[row], contact_pos=pos[row], contact_frame=frame[row])
            if axial and dtype == np.float32:
                candidates = _axial_candidates(sizes, centers, rotations, opt, want)
                quadrant = tuple(np.sign(pos[row, 1:] - centers[0, 1:]))
                assert quadrant in candidates
                want = candidates[quadrant]
                np.testing.assert_array_equal(np.sign(frame[row, 0, 1:]), np.sign(want['contact_frame'][0, 1:]))
            assert_fields(got, want, 'narrowphase_ellipsoid_ellipsoid', dtype=dtype)
    return valid, dist, pos, frame


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', ['separated', 'axial', 'oblique', 'swapped', 'mixed', 'limited', 'loose'])
def test_single_pair(case, dtype):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]], dtype=dtype)
    centers = np.array([[0., 0., 0.], [.254, 0., 0.]], dtype=dtype)
    matrices = np.tile(np.eye(3, dtype=dtype), (2, 1, 1))
    if case == 'separated':
        centers[1, 0] = .33
    if case not in ('separated', 'axial'):
        centers[1] = [.213, .038, -.014]
        matrices[0] = _rotation([1, 2, 3], .35, dtype)
    rotated = _rotation([2, -1, 3], .58, dtype)
    if case in ('oblique', 'swapped', 'limited', 'loose'):
        matrices[1] = rotated
    if case == 'swapped':
        sizes, centers, matrices = sizes[::-1], centers[::-1], matrices[::-1]
    if case != 'mixed':
        opt = {'limited': Option(ccd_iterations=12), 'loose': Option(ccd_tolerance=1e-3)}.get(case, Option())
        _compare(sizes, centers[None], matrices[None], opt, [case != 'separated'], axial=case == 'axial')
        return
    positions = np.tile(centers, (7, 1, 1))
    poses = np.tile(matrices, (7, 1, 1, 1))
    positions[::2, 1, 0] += .3
    expected = [0, 1, 0, 1, 0, 1, 0]
    opt = Option(ccd_iterations=60, ccd_tolerance=2e-7)
    before = _compare(sizes, positions, poses, opt, expected)
    poses[3, 1] = rotated
    after = _compare(sizes, positions, poses, opt, expected)
    for left, right in zip(before, after, strict=True):
        np.testing.assert_array_equal(left[np.arange(7) != 3], right[np.arange(7) != 3])
    assert before[1][3] != after[1][3]
