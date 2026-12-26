"""Direct float64 prerequisites and mixed physical batches on both device tiers.
"""

from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.narrowphase.test_capsule_ellipsoid_conformance import _case
from tests.contact.narrowphase.test_capsule_ellipsoid_contacts import CASES, IDENTITY, MODEL
from tests.contact.narrowphase.test_capsule_ellipsoid_deep_reference import _symmetric_record

KEY = 'narrowphase_capsule_ellipsoid'


@pytest.mark.parametrize(('offset', 'quat'), [
    ((.05, 0, 0), (1, 0, 0, 0)),
    ((0, 0, 0), (.96, .21, .15, -.09)),
], ids=['eccentric-symmetric', 'concentric-rotated'])
def test_required_float64_reference(offset, quat):
    _check_reference(offset, (1, 0, 0, 0), quat, np.float64)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('offset', [(.05, -.01, -.15), (.03, -.01, -.16), (0., -.01, .07)],
                         ids=['core-intersection', 'normal-x', 'positive-z'])
def test_eccentric_rotated_reference(dtype, offset):
    _check_reference(offset, (4, 4, 9, -2), (-10, 7, 2, 1), dtype)


def _scene(offset, capsule_quat, ellipsoid_quat, dtype, scale=1.):
    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    data.qpos[:3] = (.02, -.014, .031)
    model.geom_size[:] *= scale
    data.qpos[7:10] = data.qpos[:3] + np.asarray(offset) * scale
    data.qpos[3:7] = capsule_quat / np.linalg.norm(capsule_quat)
    data.qpos[10:14] = ellipsoid_quat / np.linalg.norm(ellipsoid_quat)
    mujoco.mj_kinematics(model, data)
    centers, rotations, sizes = (value.astype(dtype) for value in
                                (data.geom_xpos, data.geom_xmat.reshape(2, 3, 3), model.geom_size))
    data.geom_xpos[:], data.geom_xmat[:], model.geom_size[:] = centers, rotations.reshape(2, 9), sizes
    mujoco.mj_collision(model, data)
    args = centers[0], rotations[0], sizes[0], centers[1], rotations[1], sizes[1]
    return data, args


def _check_reference(offset, capsule_quat, ellipsoid_quat, dtype):
    data, args = _scene(offset, capsule_quat, ellipsoid_quat, dtype)
    assert data.ncon == 1
    contact = data.contact[0]
    assert tuple(contact.geom) == (0, 1)
    valid, dist, pos, frame = contacts(*args)
    assert valid == data.ncon
    if dtype == np.float32:
        return
    assert_fields(dict(ncon=valid, contact_dist=dist, contact_pos=pos, contact_frame=frame),
                  dict(ncon=data.ncon, contact_dist=contact.dist, contact_pos=contact.pos,
                       contact_frame=contact.frame.reshape(3, 3)),
                  'narrowphase_capsule_ellipsoid', dtype=dtype)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 9, 129])
@pytest.mark.parametrize('level', [pytest.param(1), pytest.param(2, marks=pytest.mark.compiled)])
def test_device(count, level, tmp_path):
    from neuron_sim.contact.narrowphase import capsule_ellipsoid_pair as device
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    specs = [((.05, 0, 0), IDENTITY, IDENTITY), ((0, 0, 0), IDENTITY, (.96, .21, .15, -.09)),
             CASES['separated'][:3], CASES['rotated'][:3], CASES['upper'][:3]]
    specs.extend((offset, (4, 4, 9, -2), (-10, 7, 2, 1)) for offset in
                 ((.05, -.01, -.15), (.03, -.01, -.16), (0., -.01, .07)))
    scenes = [_scene(*spec, np.float32) for spec in specs]
    scenes.append(_scene(*CASES['lower'][:3], np.float32, scale=.8))
    if count > 128:
        for index in range(2, 96, 3):
            model, data, _ = _case(index, np.float32, 0)
            centers, rotations, sizes = (field.astype(np.float32) for field in
                                        (data.geom_xpos, data.geom_xmat.reshape(2, 3, 3), model.geom_size))
            scenes.append((data, (centers[0], rotations[0], sizes[0], centers[1], rotations[1], sizes[1])))
    expected = [contacts(*args)[0] for _, args in scenes]
    group = (count + 127) // 128
    kernel = device.build(scenes[0][0].model, group)
    ports = zip(*(scenes[(row % count) % len(scenes)][1] for row in range(128 * group)), strict=True)
    inputs = [np.stack(port).reshape(shape) for port, shape in zip(ports, kernel.shapes, strict=True)]
    if level == 1:
        with kernel_compare.SimWatch(str(Path(device.__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*inputs)
        assert all(result.ok for result in watch.verdict())
    else:
        outputs, seconds, counts = compile_program(kernel, inputs, tmp_path)
    for tile, width, dtype in zip(outputs, (1, 1, 3, 9), (np.int32, *(np.float32,) * 3), strict=True):
        assert tile.shape == (128, group, 1, width) and tile.dtype == dtype
    tols = metrics.Tolerances.load()
    tier = 'float32' if level == 1 else 'kernel'

    def compare(model, target, record, source):
        return metrics.match_contacts(model, [target], record, KEY, tols, tier, np.float32, replay=[source])

    maxima = np.zeros(3)
    matched_errors = {}
    for row in range(count):
        scene = row % len(scenes)
        data, _ = scenes[scene]
        valid, dist, pos, frame = (tile.reshape(-1, tile.shape[-1])[row] for tile in outputs)
        assert valid.item() == expected[scene] == data.ncon
        assert valid.item() == (dist.item() < 0.)
        if not valid.item():
            assert not any(np.any(field) for field in (dist, pos, frame))
        fields = dict(contact_dist=dist.reshape(1, 1), contact_pos=pos.reshape(1, 1, 3),
                      contact_frame=frame.reshape(1, 1, 9), contact_geom=np.array([[[0, 1]]]),
                      contact_includemargin=np.zeros((1, 1), np.float32))
        reference = mjref.contacts(data.model, data)
        replay = metrics.replay32_source(data.model, data.geom_xpos, data.geom_xmat, reference)
        match = compare(data.model, reference, fields, replay)
        if scene in (0, 1) and not all(result.ok for result in match.results):
            signs = product([1], [1, -1], [1, -1]) if scene == 0 else [(-1, -1, -1)]
            for reflection in signs:
                alternate = _symmetric_record(data.contact[0], data.geom_xpos[0], np.array(reflection))
                target = dict(reference, pos=alternate['contact_pos'][None],
                              frame=alternate['contact_frame'].reshape(1, 9))
                match = compare(data.model, target, fields, None)
                if all(result.ok for result in match.results):
                    break
        assert all(result.ok for result in match.results), (row, [result.line() for result in match.results])
        for result in match.results:
            if result.kind == 'value' and result.n:
                matched_errors[result.field] = max(matched_errors.get(result.field, 0.), result.err)
        if valid.item():
            maxima = np.maximum(maxima, [np.max(np.abs(value - reference[name])) for value, name in
                                         ((dist, 'dist'), (pos, 'pos'), (frame, 'frame'))])
        if row == 0:
            reversed_frame = frame.copy()
            reversed_frame[:3] *= -1
            wrong = dict(fields, contact_frame=reversed_frame.reshape(1, 1, 9))
            assert not all(result.ok for result in compare(data.model, reference, wrong, replay).results)
        if row == 2:
            wrong = dict(fields, contact_dist=np.full((1, 1), -.1, np.float32))
            assert not all(result.ok for result in compare(data.model, reference, wrong, replay).results)
