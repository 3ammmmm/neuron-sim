"""Reference prerequisite for the pair kernel: double precision uses the direct C witness."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_contacts import contacts
from neuron_sim.types import Option
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _axial_candidates, _compare, _model, _rotation
from tests.api.test_ellipsoid_ellipsoid_shallow_reference import _support_offset


@pytest.mark.parametrize('spacing', [.254, .259])
def test_float64_direct_axial_witness(spacing):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]])
    centers = np.array([[[0., 0., 0.], [spacing, 0., 0.]]])
    rotations = np.tile(np.eye(3), (1, 2, 1, 1))
    _compare(sizes, centers, rotations, Option(), [1], axial=True)


def test_float64_direct_witness_after_in_plane_rotation():
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]])
    centers = np.tile([[0., 0., 0.], [.05, .04, 0.]], (2, 1, 1))
    rotations = np.tile(np.eye(3), (2, 2, 1, 1))
    rotations[1, 1] = _rotation([0, 0, 1], .35, np.float64)
    _compare(sizes, centers, rotations, Option(), [1, 1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_direct_witness_after_out_of_plane_tilt(dtype, monkeypatch):
    """A small tilt breaks the planar model's z-reflection symmetry."""
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]], dtype=dtype)
    centers = np.tile(np.array([[0., 0., 0.], [.05, .04, 0.]], dtype=dtype), (2, 1, 1))
    rotations = np.tile(np.eye(3), (2, 2, 1, 1))
    planar = _rotation([0, 0, 1], .35, np.float64)
    rotations[:, 1] = planar
    rotations[1, 1] = _rotation([1, 2, 3], 1e-5, np.float64) @ planar
    rotations = rotations.astype(dtype)
    if dtype == np.float64:
        _compare(sizes, centers, rotations, Option(), [1, 1])
        return

    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    options = replace(Option(), ccd_tolerance=float(dtype(Option().ccd_tolerance)))
    model = _model(sizes, options)
    valid, dist, pos, frame = contacts(*sizes, centers[:, 0], rotations[:, 0], centers[:, 1], rotations[:, 1], options)
    for row in range(len(centers)):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[:] = centers[row]
        data.geom_xmat[:] = rotations[row].reshape(2, 9)
        mujoco.mj_collision(model, data)
        assert int(valid[row]) == data.ncon == 1
        reference = mjref.contacts(model, data)
        replay = metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, reference)
        fields = dict(contact_dist=dist[row, None, None], contact_pos=pos[row, None, None],
                      contact_frame=frame[row].reshape(1, 1, 9), contact_geom=np.array([[[0, 1]]]),
                      contact_includemargin=np.zeros((1, 1), dtype=dtype))
        def compare(record, expected=reference, source=replay):
            return metrics.match_contacts(model, [expected], record, 'narrowphase_ellipsoid_ellipsoid',
                                          metrics.Tolerances.load(), 'float32', dtype, replay=[source])

        match = compare(fields)
        assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
        if row == 1:
            alternative = replay(0, 1)
            assert alternative is not None
            for points, axes in ((reference, alternative), (alternative, reference)):
                mixed = dict(fields, contact_dist=points['dist'].astype(dtype).reshape(1, 1),
                             contact_pos=points['pos'].astype(dtype).reshape(1, 1, 3),
                             contact_frame=axes['frame'].astype(dtype).reshape(1, 1, 9))
                assert not all(result.ok for result in compare(mixed).results)


def test_float64_thin_shallow_contact_count():
    sizes = np.array([[.18, .09, .005], [.08, .14, .004]])
    rotations = np.array([_rotation([1, 2, 3], .35, np.float64),
                          _rotation([2, -1, 3], np.deg2rad(7.), np.float64)])
    normal = np.array([1., .2, -.1])
    normal /= np.linalg.norm(normal)
    delta = (_support_offset(sizes[0], rotations[0], normal) - _support_offset(sizes[1], rotations[1], -normal)
             - 1.5e-6 * normal)
    centers = np.array([[np.zeros(3), delta]])
    _compare(sizes, centers, rotations[None], Option(), [0])


def _scenes(iterations=35, tolerance=1e-6):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]])
    normal = np.array([1., .2, -.1])
    normal /= np.linalg.norm(normal)
    pair = np.stack([_rotation([1, 2, 3], .35, np.float64), _rotation([2, -1, 3], .58, np.float64)])
    shallow = (_support_offset(sizes[0], pair[0], normal) - _support_offset(sizes[1], pair[1], -normal)
               - 1.5e-6 * normal)
    identity = np.tile(np.eye(3), (2, 1, 1))
    turn = _rotation([0, 0, 1], .3, np.float64)
    cases = [([.213, .038, -.014], pair), ([.33, 0, 0], identity), (shallow, pair),
             ([.254, 0, 0], identity), (turn @ shallow, turn @ pair)]
    if iterations != 35 or tolerance != 1e-6:
        cases = cases[:1]
    sizes = sizes.astype(np.float32)
    opt = replace(Option(), ccd_iterations=iterations, ccd_tolerance=float(np.float32(tolerance)))
    entries = [(sizes, delta, poses) for delta, poses in cases]
    if len(cases) > 1:
        thin = np.array([[.18, .09, .005], [.08, .14, .004]])
        tilted = np.stack([pair[0], _rotation([2, -1, 3], np.deg2rad(7.), np.float64)])
        delta = _support_offset(thin[0], tilted[0], normal) - _support_offset(thin[1], tilted[1], -normal)
        entries.append((thin.astype(np.float32), delta - 1.5e-6 * normal, tilted))
        tilted = np.stack([np.eye(3), _rotation([1, 2, 3], 1e-5, np.float64) @ _rotation([0, 0, 1], .35, np.float64)])
        entries.append((sizes, [.05, .04, 0.], tilted))
        joint = _rotation([0, 0, 1], .33753, np.float64)
        entries.append((sizes, joint @ cases[0][0], joint @ pair))
    for sizes, delta, poses in entries:
        model = _model(sizes, opt)
        poses = poses.astype(np.float32)
        positions = np.array([np.zeros(3), delta], dtype=np.float32)
        args = tuple(arr for idx in range(2) for arr in (positions[idx], poses[idx].ravel(), sizes[idx]))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[:] = positions
        data.geom_xmat[:] = poses.reshape(2, 9)
        mujoco.mj_collision(model, data)
        numpy_ref = contacts(*sizes, positions[None, 0], poses[None, 0], positions[None, 1], poses[None, 1], opt)
        yield args, data, numpy_ref


@pytest.mark.parametrize('count,iterations,tolerance', [(1, 12, 1e-6), (1, 35, 1e-3), (7, 35, 1e-6), (129, 35, 1e-6)])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_pair(level, count, iterations, tolerance, monkeypatch, tmp_path):
    from neuron_sim.contact.narrowphase import ellipsoid_ellipsoid_pair as device
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    scenes = list(_scenes(iterations, tolerance))
    group = (count + 127) // 128
    model = scenes[0][1].model
    instance = device.build(model, group)
    physical = [scenes[(row if row < count else 1) % len(scenes)][0] for row in range(128 * group)]
    ports = zip(*physical, strict=True)
    args = [np.stack(port).reshape(shape) for port, shape in zip(ports, instance.shapes, strict=True)]
    if level == 1:
        with kernel_compare.SimWatch(str(Path(device.__file__).resolve().parents[3])) as watch:
            outputs = instance.simulate_batch(*args)
        assert all(result.ok for result in watch.verdict())
    else:
        outputs, seconds, counts = compile_program(instance, args, tmp_path)
    for tile, width in zip(outputs, (1, 1, 3, 9), strict=True):
        assert tile.shape == (128, group, 1, width) and tile.dtype == np.float32
    records = zip(*(tile.reshape(-1, tile.shape[-1]) for tile in outputs), strict=True)
    key = 'narrowphase_ellipsoid_ellipsoid'
    tols = metrics.Tolerances.load()
    errors = np.zeros((2, 3))

    def compare(model, ref, got, tier, **options):
        return metrics.match_contacts(model, [ref], got, key, tols, tier, np.float32, **options).results

    for row, (valid, dist, pos, frame) in enumerate(records):
        if row == count:
            break
        scene = row % len(scenes)
        _, data, numpy_ref = scenes[scene]
        model = data.model
        assert data.ncon == int(scene not in (1, 5))
        assert valid.item() in (0, 1) and valid.item() == int(dist.item() < 0)
        reference = mjref.contacts(model, data)
        replay = metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, reference)
        if valid.item() != data.ncon:
            assert scene == 5
            reference = replay(0, 1)
            assert reference is not None and valid.item() == len(reference['dist'])
        fields = dict(contact_dist=dist.reshape(1, 1), contact_pos=pos.reshape(1, 1, 3),
                      contact_frame=frame.reshape(1, 1, 9), contact_geom=np.array([[[0, 1]]]),
                      contact_includemargin=np.zeros((1, 1), np.float32))
        if scene == 3:
            direct = dict(contact_dist=reference['dist'][0], contact_pos=reference['pos'][0],
                          contact_frame=reference['frame'].reshape(3, 3))
            candidates = _axial_candidates(model.geom_size, data.geom_xpos, data.geom_xmat.reshape(2, 3, 3),
                                            model.opt, direct)
            choice = candidates[tuple(np.sign(pos[1:]))]
            np.testing.assert_array_equal(np.sign(frame[1:3]), np.sign(choice['contact_frame'][0, 1:]))
            reference = dict(reference, frame=choice['contact_frame'].reshape(1, 9),
                             pos=choice['contact_pos'][None], dist=np.array([choice['contact_dist']]))
        against_c = compare(model, reference, fields, 'float32', replay=[replay] if scene not in (3, 5) else None)
        if valid.item():
            bucket = int(scene in (2, 4, 5))
            errors[bucket] = np.maximum(errors[bucket], [np.max(np.abs(value - reference[name])) for value, name in
                                                         ((dist, 'dist'), (pos, 'pos'), (frame, 'frame'))])
        for result in against_c:
            assert result.ok, (row, result.line(), dist, pos, frame)
        active, distance, point, axes = numpy_ref
        if scene == 7:
            assert abs(reference['frame'][0, 1]) < .5 <= abs(axes[0, 0, 1])
        expected = dict(dist=distance[active], pos=point[active], frame=axes[active].reshape(-1, 9),
                        geom=np.array([[0, 1]])[active], active=active[active], includemargin=np.zeros(active.sum()))
        against_reference = compare(model, expected, fields, 'kernel', ref32=True)
        for result in against_reference:
            result.field = 'kernel_vs_reference:' + result.field
        case = SimpleNamespace(seg=segments.get(key))
        superseded = kernel_compare.reference_contacts_superseded(case, against_reference, against_c)
        assert all(result.ok for result in superseded)
        if scene == 0:
            wrong = frame.reshape(3, 3).copy()
            wrong[1:] *= -1
            corrupted = dict(fields, contact_frame=wrong.reshape(1, 1, 9))
            assert not all(result.ok for result in compare(model, reference, corrupted, 'float32', replay=[replay]))
