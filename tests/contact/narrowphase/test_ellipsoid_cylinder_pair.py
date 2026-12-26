"""One ordered ellipsoid and cylinder pair per C scene: the reference on poses and sizes, then the kernel ports.

The kernel cases round once before C collision and replay identical pair ports at both NKI levels.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair.reference import ellipsoid_cylinder_pair
from tests.constraint.core.test_efc_jac import compile_program


def _scene(offset, tilt, turn, scale, reverse, dtype):
    ellipsoid = f'<geom name="ell" type="ellipsoid" size="{.28*scale} .22 .16"/>'
    cylinder = (f'<body><freejoint/><geom name="cyl" type="cylinder" size="{.35*scale} .45" '
                f'axisangle=".6 .8 0 {np.rad2deg(turn)}"/></body>')
    moving = f'<body><freejoint/>{ellipsoid}</body>'
    world = moving + cylinder if not reverse else cylinder + moving
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')
    data = mujoco.MjData(model)
    cylinder_id = model.geom('cyl').id
    ellipsoid_id = model.geom('ell').id
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[cylinder_id])
    qposadr = model.jnt_qposadr[model.body_jntadr[model.geom_bodyid[ellipsoid_id]]]
    data.qpos[qposadr:qposadr + 3] = rotation.reshape(3, 3) @ offset
    relative = np.empty(4)
    mujoco.mju_axisAngle2Quat(relative, np.array([0., 1., 0.]), tilt)
    mujoco.mju_mulQuat(data.qpos[qposadr + 3:qposadr + 7], model.geom_quat[cylinder_id], relative)
    mujoco.mj_forward(model, data)
    fields = tuple(value for geom in (ellipsoid_id, cylinder_id) for value in
                   (data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3), model.geom_size[geom]))
    inputs = tuple(field.astype(dtype) for field in fields)
    for field, value in zip(fields, inputs, strict=True):
        field[:] = value.astype(np.float64)
    mujoco.mj_collision(model, data)
    return inputs, data, (ellipsoid_id, cylinder_id)


_FAR = ((1.2, .2, .4), .3, -.2, 1.1)
_SIDE = ((.54, .09, .07), 0., 0., 1.)
_CAP = ((.06, .12, .55), 0., 0., .93)
_RIM = ((.42, .15, .50), -.45, .62, 1.1)


def test_float32_reference_uses_rounded_geometry():
    offset = np.array([.12, .08, .07])
    perturbed = offset + np.spacing(np.float32(offset)) / 16
    scenes = [_scene(value, .27, 0., 1., False, np.float32) for value in (offset, perturbed)]
    for left, right in zip(scenes[0][0], scenes[1][0], strict=True):
        np.testing.assert_array_equal(left, right)
    first, second = (scene[1] for scene in scenes)
    assert first.ncon == second.ncon == 1
    for field in ('geom', 'dist', 'pos', 'frame'):
        np.testing.assert_array_equal(getattr(first.contact, field), getattr(second.contact, field))
    _assert_c_pair(scenes, [1, 1], np.float32)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cases,counts', [([_FAR], [0]), ([_SIDE], [1]), ([_CAP], [1]),
    ([_RIM, _FAR, _SIDE, _CAP, ((-.52, -.11, .08), .27, -.4, 1.),
      ((.08, -.1, -.55), -.35, .5, 1.), _FAR], [1, 0, 1, 1, 1, 1, 0])],
    ids=['separated', 'side', 'cap', 'rotated-mixed'])
def test_c_pair(cases, counts, dtype):
    scenes = [_scene(*case, reverse=index % 2, dtype=dtype) for index, case in enumerate(cases)]
    _assert_c_pair(scenes, counts, dtype)


def _assert_c_pair(scenes, counts, dtype):
    inputs = [np.stack(field) for field in zip(*(scene[0] for scene in scenes), strict=True)]
    valid, dist, pos, frame = ellipsoid_cylinder_pair(*inputs)
    np.testing.assert_array_equal([scene[1].ncon for scene in scenes], counts)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, counts)
    for env in np.flatnonzero(valid):
        _, data, ids = scenes[env]
        np.testing.assert_array_equal(data.contact.geom, [ids])
        got = dict(contact_dist=dist[env], contact_pos=pos[env], contact_frame=frame[env])
        want = dict(contact_dist=data.contact.dist[0], contact_pos=data.contact.pos[0],
                    contact_frame=data.contact.frame[0].reshape(3, 3))
        testing.assert_fields(got, want, 'narrowphase_ellipsoid_cylinder', dtype=dtype)


SEGMENT = 'narrowphase_ellipsoid_cylinder'
GAP = ((0., .5700002, .07), 0., 0., 1.)
NEAR = ((0., .5700002, .07000005), 0., 0., 1.)
CAP = ((.06, .04, .605), 0., 0., .85)
TIE = ((0., 0., .042), 0., 0., .85)
CASES = ((GAP, 0), (CAP, 1), (_RIM, 1), (_FAR, 0), (_SIDE, 1), (NEAR, 0), (TIE, 1))


def _cases(dtype, iterations, tolerance):
    if (iterations, tolerance) == (35, 1e-6):
        turns = np.random.default_rng(902).uniform(-.7, .7, 4)
        cases = CASES + ((((0., 1e-16, .605), 0., 0., 1.), 1), (((.04, -.07, .607), 0., turns[1], 1.), 1),
                         (((0., -.5700004, -.08), .25, turns[0], 1.), 0), (((.626, .008, .09), 0., turns[2], 1.), 1),
                         (((-.08, .03, -.6100005), 0., turns[3], 1.), 0))
    else:
        cases = ((_RIM, int(iterations == 35)),)
    scenes = []
    for case, count in cases:
        _, data, ids = _scene(*case, reverse=case == CAP, dtype=np.float64)
        if case in (CAP, TIE):
            data.geom_xpos[:, 1] += .25
        model = data.model
        model.opt.ccd_iterations = iterations
        model.opt.ccd_tolerance = tolerance
        for field in (data.geom_xpos, data.geom_xmat, model.geom_size):
            field[:] = field.astype(dtype)
        inputs = tuple(field[geom].astype(dtype) for geom in ids for field in
                       (data.geom_xpos, data.geom_xmat, model.geom_size))
        mujoco.mj_collision(model, data)
        assert data.ncon == count
        np.testing.assert_array_equal(data.contact.geom, np.tile(ids, (count, 1)))
        scenes.append((inputs, data, ids, case))
    return scenes


def _check(scene, record, dtype, level, tols, reference=None):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    _, data, ids, case = scene
    valid, dist, pos, frame = record
    assert valid in (0, 1)
    if reference is None and case != NEAR:
        assert valid == data.ncon, (case, valid, data.ncon)
    if valid:
        assert dist < 0
    got = dict(contact_dist=np.array([[dist if valid else 0]], dtype=dtype), contact_pos=pos.reshape(1, 1, 3),
               contact_frame=frame.reshape(1, 1, 9), contact_geom=np.array([[ids]]),
               contact_includemargin=np.zeros((1, 1), dtype=dtype))
    if reference is None:
        expected = mjref.contacts(data.model, data)
    else:
        active, distance, point, basis = reference
        stop = int(active)
        expected = dict(dist=np.asarray([distance])[:stop], pos=point.reshape(1, 3)[:stop],
                        frame=basis.reshape(1, 9)[:stop], geom=np.asarray([ids])[:stop],
                        active=np.ones(stop, bool), includemargin=np.zeros(stop))
    if case == NEAR and reference is None and valid != data.ncon:
        actual = {key.removeprefix('contact_'): val[0, :int(valid)] for key, val in got.items()}
        _, excused, problems = metrics.boundary_align(data.model, expected, actual, level)
        assert excused and not problems, problems
        return [metrics.FieldResult('contact_set', True, msg=str(excused))]
    replay = None if reference is not None else [metrics.replay32_source(
        data.model, data.geom_xpos, data.geom_xmat, expected)]

    def compare(candidate, alternative=None):
        return metrics.match_contacts(data.model, [candidate], got, SEGMENT, tols, level, dtype,
                                      family='ellipsoid_cylinder', pointwise=True, ref32=reference is not None,
                                      replay=alternative).results

    results = compare(expected, replay)
    if dtype == np.float32 and case == TIE and not all(result.ok for result in results):
        np.testing.assert_array_equal(data.geom_xmat, np.tile(np.eye(3).ravel(), (2, 1)))
        origin = data.geom_xpos[ids[1]]
        np.testing.assert_array_equal(data.geom_xpos[ids[0], :2], origin[:2])
        for signs in ([-1, 1, 1], [1, -1, 1], [-1, -1, 1]):
            basis = expected['frame'].reshape(-1, 3, 3) * signs
            basis[:, 2] *= np.prod(signs)
            alternative = compare({**expected, 'pos': origin + signs * (expected['pos'] - origin),
                                   'frame': basis.reshape(-1, 9)})
            if all(result.ok for result in alternative):
                return alternative
    return results


def _numpy_ref(scenes, iterations, tolerance):
    fields = [np.stack(values) for values in zip(*(scene[0] for scene in scenes), strict=True)]
    fields[1] = fields[1].reshape(-1, 3, 3)
    fields[4] = fields[4].reshape(-1, 3, 3)
    return list(zip(*ellipsoid_cylinder_pair(*fields, ccd_iterations=iterations, ccd_tolerance=tolerance), strict=True))


@pytest.mark.simulator
def test_resident_ports():
    from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair import kernel as device
    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(2)
    inputs = [context.temp(2, width) for width in (3, 9, 3, 3, 9, 3)]
    before = context.live
    outputs = device.emit(context, *(tile.rows(1, 1) for tile in inputs))
    for tile in outputs:
        context.release(tile)
    assert context.live == before and context.instructions['DMA'] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_witnesses(dtype):
    from tests.support.mujoco_reference import metrics

    scenes = _cases(dtype, 35, 1e-6)
    for scene, record in zip(scenes, _numpy_ref(scenes, 35, 1e-6), strict=True):
        for result in _check(scene, record, dtype, np.dtype(dtype).name, metrics.Tolerances.load()):
            assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param(1, id='nki'),
                                   pytest.param(2, marks=pytest.mark.compiled, id='compiled')])
@pytest.mark.parametrize('count,iterations,tolerance', [(1, 35, 1e-6), (7, 35, 1e-6), (129, 35, 1e-6),
                                                        (1, 3, 1e-6), (1, 35, .01)])
def test_pair(count, iterations, tolerance, level, tmp_path):
    from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair import kernel as device
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import segments

    dtype = np.float32
    cases = _cases(dtype, iterations, tolerance)
    numpy_ref = _numpy_ref(cases, iterations, tolerance)
    group = (count + 127) // 128
    instance = device.build(loader.put_model(cases[0][1].model), group)
    scenes = [cases[index % len(cases)] for index in range(count)]
    physical = scenes + [cases[-1]] * (128 * group - count)
    args = [np.stack(values).reshape(shape) for values, shape in
            zip(zip(*(scene[0] for scene in physical), strict=True), instance.shapes, strict=True)]
    if level == 1:
        with kernel_compare.SimWatch(str(Path(device.__file__).resolve().parents[4])) as watch:
            outputs = instance.simulate_batch(*args)
        for result in watch.verdict():
            assert result.ok, result.line()
    else:
        outputs, _, counts = compile_program(instance, args, tmp_path)
    for tile, width in zip(outputs, (1, 1, 3, 9), strict=True):
        assert tile.dtype == dtype and tile.shape == (128, group, 1, width)
    valid, distance, position, frame = [tile.reshape(-1, tile.shape[-1]) for tile in outputs]
    errors, tie_errors = np.zeros(3), np.zeros(3)
    tols = metrics.Tolerances.load()
    case_type = SimpleNamespace(seg=segments.get(SEGMENT))
    for idx, scene in enumerate(scenes):
        record = valid[idx, 0], distance[idx, 0], position[idx], frame[idx]
        against_c = _check(scene, record, dtype, 'float32', tols)
        against_reference = _check(scene, record, dtype, 'kernel', tols, numpy_ref[idx % len(numpy_ref)])
        for result in against_reference:
            result.field = 'kernel_vs_reference:' + result.field
        for result in against_c + kernel_compare.reference_contacts_superseded(case_type, against_reference, against_c):
            assert result.ok, (idx, result.line())
        if record[0] and scene[1].ncon:
            contact = scene[1].contact[0]
            delta = [abs(record[1] - contact.dist), abs(record[2] - contact.pos).max(),
                     abs(record[3] - contact.frame).max()]
            if scene[3] == TIE:
                tie_errors = np.maximum(tie_errors, delta)
            else:
                errors = np.maximum(errors, delta)
