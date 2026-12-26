"""Independent C rays and diffuse lighting checks for the sequence component."""

from copy import deepcopy
from dataclasses import replace
from importlib import import_module

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_render import TILE_COLS, TILE_ROWS
from neuron_sim.render.lighting.render_light_step import reference as render_light_step
from tests.support.extension_case_runner import compare

sequence = import_module('tests.support.cases.light_sequence')
CAPABILITY = 'render_light_step'
EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module', params=[1, 7])
def sample(request):
    case = next(item for item in sequence.cases(CAPABILITY, 935) if item['nenv'] == request.param)
    outputs, rules = case['reference'](deepcopy(case['inputs']))
    return case, outputs, rules


def test_rebuild(sample):
    case, outputs, rules = sample
    assert case['capability'] == CAPABILITY and not case.get('extensions')
    assert case['segments'] == ('kinematics', 'com_pos', 'camlight', 'raster', CAPABILITY)
    assert set(case['outputs']) == case['sources'].keys() == outputs.keys() == rules.keys()
    fresh = {item['name']: item for item in sequence.cases(CAPABILITY, 935)}[case['name']]
    actual, criteria = fresh['reference'](fresh['inputs'])
    assert criteria == rules
    compare(actual, outputs, rules, case['nenv'])
    for name, value in outputs.items():
        np.testing.assert_array_equal(actual[name], value, strict=True)
        assert np.isfinite(value).all() and not np.shares_memory(actual[name], value)
    np.testing.assert_array_equal(outputs['qpos'][:, 0], case['inputs']['qpos'], strict=True)


def test_cross_batch_reordering():
    case = next(item for item in sequence.cases(CAPABILITY, 17) if item['nenv'] == 7)
    rows = np.arange(129)[::-1] % 7
    initial = case['inputs']['qpos']
    expected, _ = case['reference'](case['inputs'])
    actual, _ = case['reference']({'qpos': initial[rows]})
    assert np.any(actual['raster_rgb'][0] != actual['raster_rgb'][-1])
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name][rows], strict=True, err_msg=name)


def test_surface_contract(sample):
    case, values, rules = sample
    source = mujoco.MjModel.from_xml_string(case['source'])
    ids, valid, depth = (values[key] for key in ('raster_geomid', 'valid', 'raster_depth'))
    width, height = source.cam_resolution[0]
    assert ids.shape == (case['nenv'], 7, source.ncam, height, width)
    assert ids.dtype == np.int32 and valid.dtype == np.bool_ and depth.dtype == np.float32
    assert rules['valid'] == rules['raster_geomid'] == {'kind': 'exact'}
    assert np.all((ids >= -1) & (ids < source.ngeom))
    np.testing.assert_array_equal(valid, ids >= 0)
    np.testing.assert_array_equal(valid, depth >= 0)
    np.testing.assert_array_equal(depth[~valid], -1)
    assert valid.any((-2, -1)).all() and (~valid).any((-2, -1)).all()
    assert height % TILE_ROWS and width % TILE_COLS
    assert valid[..., -1, -1].all()
    for name in ('raster_normal', 'raster_base_rgb', 'base_rgb', 'raster_rgb'):
        assert values[name].shape == (*ids.shape, 3) and values[name].dtype == np.float32
        np.testing.assert_array_equal(values[name][~valid], 0)
    np.testing.assert_array_equal(values['base_rgb'][valid], source.geom_rgba[ids[valid], :3])
    for name, expected in [('cam_id', np.arange(source.ncam)), ('cam_fovy', source.cam_fovy),
                           ('cam_resolution', source.cam_resolution)]:
        np.testing.assert_array_equal(values[name], np.broadcast_to(expected, values[name].shape))


def c_surface(source, state, camera):
    width, height = source.cam_resolution[camera]
    pitch = 2 * np.tan(np.deg2rad(source.cam_fovy[camera]) / 2) / height
    origin = state.cam_xpos[camera]
    rotation = state.cam_xmat[camera].reshape(3, 3)
    depth = np.full((height, width), -1.)
    ids = np.full(depth.shape, -1, np.int32)
    normals = np.zeros((*depth.shape, 3))
    points = np.zeros_like(normals)
    for row, col in np.ndindex(depth.shape):
        ray = rotation @ [(col + .5 - width / 2) * pitch, (height / 2 - row - .5) * pitch, -1]
        length = np.linalg.norm(ray)
        distance = mujoco.mj_ray(source, state, origin, ray / length, None, True, -1,
                                 ids[row, col:col + 1], normals[row, col])
        if distance >= 0:
            depth[row, col] = distance / length
            points[row, col] = origin + ray * depth[row, col]
    return ids, depth, normals, points


def check_camera(source, state, camera, values, index, active):
    ids, depth, normals, points = c_surface(source, state, camera)
    albedo = np.where((ids >= 0)[..., None], source.geom_rgba[ids, :3], 0.)
    cosine = np.maximum(0, normals @ -state.light_xdir[0])[..., None]
    sunlight = albedo * cosine * source.light_diffuse[0]
    offset = state.light_xpos[1] - points
    distance = np.linalg.norm(offset, axis=-1, keepdims=True)
    incidence = np.maximum(0, (normals * offset).sum(-1, keepdims=True) / distance)
    constant, linear, quadratic = source.light_attenuation[1]
    point = albedo * incidence * source.light_diffuse[1] / (constant + linear * distance + quadratic * distance**2)
    target = dict(raster_geomid=ids, raster_depth=depth, raster_normal=normals, raster_rgb=albedo * (.3 + .7 * cosine))
    got = {name: values['raster_base_rgb' if name == 'raster_rgb' else name][index] for name in target}
    testing.assert_fields(got, target, 'raster', dtype=np.float32)
    expected = active[0] * sunlight + active[1] * point
    actual = values['raster_rgb'][index]
    np.testing.assert_array_equal(actual[expected == 0], 0)
    ratio = np.max(abs(actual - expected) / (EPS * (1 + abs(expected))))
    assert ratio <= 1, (index, ratio)
    return ratio


def test_c_rays_and_closed_form(sample):
    case, values, _ = sample
    source = mujoco.MjModel.from_xml_string(case['source'])
    state = mujoco.MjData(source)
    maximum = 0.
    for frame, (pose, active) in enumerate(sequence.trajectory(case['inputs']['qpos'])):
        for env, row in enumerate(pose):
            state.qpos[:] = row
            mujoco.mj_forward(source, state)
            for segment, fields in [('kinematics', ('geom_xpos', 'geom_xmat')),
                                    ('camlight', ('cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir'))]:
                got = {name: values[name][env, frame] for name in fields}
                want = {name: getattr(state, name).reshape(got[name].shape) for name in fields}
                testing.assert_fields(got, want, segment, dtype=np.float32)
            for camera in range(source.ncam):
                index = (env, frame, camera)
                maximum = max(maximum, check_camera(source, state, camera, values, index, active))


def test_isolated_changes(sample):
    _, values, _ = sample
    for frame, names in [(1, ('cam_xpos', 'cam_xmat', 'raster_geomid', 'raster_depth')),
                         (2, ('light_xpos', 'light_xdir')), (3, ('geom_xmat', 'raster_normal', 'raster_depth'))]:
        for name in (*names, 'raster_rgb'):
            changed = values[name][:, frame] != values[name][:, frame - 1]
            assert changed.reshape(len(changed), -1).any(1).all(), (frame, name)
    rgb = values['raster_rgb']
    np.testing.assert_array_equal(rgb[:, 0, 0], rgb[:, 1, 0])
    for name in ('raster_depth', 'raster_geomid', 'raster_normal', 'raster_base_rgb'):
        np.testing.assert_array_equal(values[name][:, 1], values[name][:, 2])
    switches = np.array([[True, True], [True, False], [False, True], [False, False]])
    np.testing.assert_array_equal(values['light_active'][:, 3:], np.broadcast_to(switches, (len(rgb), 4, 2)))
    np.testing.assert_array_equal(rgb[:, 6], 0)
    assert (rgb[:, 4:6] > 0).any((-3, -2, -1)).all()
    expected = rgb[:, 4].astype(float) + rgb[:, 5]
    assert np.all(abs(rgb[:, 3] - expected) <= EPS * (1 + expected))


@pytest.fixture(scope='module')
def snapshots(sample):
    return list(sequence.frames(sample[0]['inputs']))


@pytest.mark.parametrize('fault,frame', [('camera', 1), ('depth', 3), ('pose', 2), ('omit', 3)])
def test_reject_wrong_lighting(sample, snapshots, fault, frame):
    case, outputs, rules = sample
    model, image, _ = snapshots[frame]
    previous = snapshots[frame - 1][1]
    if fault == 'camera':
        image = image.replace(cam_xpos=image.cam_xpos[:, ::-1], cam_xmat=image.cam_xmat[:, ::-1])
    elif fault == 'depth':
        common = (image.raster_geomid >= 0) & (image.raster_geomid == previous.raster_geomid)
        image = image.replace(raster_depth=np.where(common, previous.raster_depth, image.raster_depth))
    elif fault == 'pose':
        image = image.replace(light_xpos=previous.light_xpos, light_xdir=previous.light_xdir)
    else:
        model = replace(model, arrays={**model.arrays, 'light_active': np.array([True, False])})
    actual = outputs.copy()
    actual['raster_rgb'] = outputs['raster_rgb'].copy()
    actual['raster_rgb'][:, frame] = render_light_step.run(model, image).raster_rgb
    with pytest.raises(ValueError, match='raster_rgb: error/bound'):
        compare(actual, outputs, rules, case['nenv'])
