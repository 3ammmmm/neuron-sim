"""Independent trn2 camera launches, packed in MuJoCo declaration order.

Blocking trn2 runs of the public clipping leaves, in camera-frame batches.
"""

import os

import numpy as np
import pytest

from neuron_sim.render.core.raster_clip.static import make_raster_clip
from neuron_sim.render.core.render_mesh import make_render_mesh
from tests.chip.render.test_raster_setup import compile_probe
from tests.render.core.test_raster_clip import CENTERS, SEED, SWEEP, cases, check
from tests.render.core.test_raster_clip import CAMERA, reference, scene
from tests.render.core.test_raster import OUTPUTS

pytestmark = pytest.mark.chip

NEAR, FAR = (1, 3), (5, 9)
STACK = (2, 4, 8)
PHASES = {
    'base': ('AB', NEAR, FAR, STACK),
    'clips': ('AB', FAR, NEAR, STACK),
    'order': ('BA', FAR, NEAR, STACK),
    'depths': ('BA', FAR, NEAR, (8, 2, 4)),
    'multiple': ('AB', (2, 4), (5, 7), (4, 8, 2)),
    'return': ('AB', NEAR, FAR, STACK),
}


def inputs(order, count, depths):
    cameras = ''.join(CAMERA.replace('<camera ', f'<camera name="{name}" ') for name in order)
    source, model, data = scene(np.float32, cameras=cameras, nenv=count)
    names = tuple(source.camera(index).name for index in range(model.ncam))
    assert ''.join(names) == order and model.ngeom == 3 and source.stat.extent == 1
    positions = data.geom_xpos.copy()
    positions[..., 2] = -np.asarray(depths)
    if count > 1:
        positions[-1, :, 2] = np.roll(positions[-1, :, 2], 1)
    return names, model, data.replace(geom_xpos=positions)


def pack(names, frames):
    ordered = [frames[name] for name in names]
    front = tuple(np.concatenate(values, axis=1) for values in zip(*(item[0] for item in ordered), strict=True))
    fields = {field: np.concatenate([getattr(image, field) for _, image in ordered], axis=1) for field in OUTPUTS}
    return front, fields


def verify(model, data, bounds, front, fields):
    from tests.support import kernel_contract_checks as _testing

    indices = front[0]
    triangles = make_render_mesh(model).tri_geom
    depths = np.empty_like(data.raster_depth)
    samples = []
    for env, cam in np.ndindex(data.nenv, model.ncam):
        ids, depths[env, cam], bins = reference(model, data, env, cam, bounds[cam])
        buckets = [slots[slots >= 0].tolist() for slots in indices[env, cam]]
        for actual, expected in zip(buckets, bins, strict=True):
            assert sorted(actual) == sorted(expected), 'camera bucket'
        live = np.unique(indices[env, cam][indices[env, cam] >= 0])
        visible = np.unique(triangles[live])
        axial = -data.geom_xpos[env, :, 2]
        near, far = bounds[cam]
        np.testing.assert_array_equal(visible, np.flatnonzero((near <= axial) & (axial <= far)))
        np.testing.assert_array_equal(fields['raster_geomid'][env, cam], ids, err_msg='packed geomid')
        if env in (0, data.nenv - 1):
            samples.append(dict(frame=env * model.ncam + cam, buckets=buckets, primitives=live.tolist(),
                                geoms=visible.tolist(), center=int(fields['raster_geomid'][env, cam, 4, 24]),
                                depth=float(fields['raster_depth'][env, cam, 4, 24]), hits=int((ids >= 0).sum())))
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': fields['raster_depth']}, {'raster_depth': depths})
    return dict(samples=samples, **check(model, data, bounds, front, data.replace(**fields)))


def exercise():
    report = dict(target='trn2', core_id=0, visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'),
                  extent=1, resolution=[48, 8], fovy=90, center=[4, 24], compile={}, runs=[])
    compiled, cases = {}, {}

    def run(model, data, intervals, cameras, events):
        from neuron_sim.render.core.raster_clip import kernel as raster_clip

        outputs = []
        for build in (raster_clip.build_setup, raster_clip.build):
            kernel = build(model, intervals)
            segment = kernel.segment
            if segment not in compiled:
                compiled[segment], report['compile'][segment] = compile_probe(kernel)
            result, launches = launch(model, data, kernel, compiled[segment], report['compile'][segment])
            events.extend(dict(cameras=cameras, **event) for event in launches)
            outputs.append(result)
        return outputs

    for count in (1, 7, 129):
        for phase, (order, clip_a, clip_b, depths) in PHASES.items():
            names, model, data = inputs(order, count, depths)
            clips = {'A': clip_a, 'B': clip_b}
            bounds = make_raster_clip(model, [clips[name] for name in names])
            frames, events = {}, []
            for name in ('A', 'B'):
                _, single, state = inputs(name, count, depths)
                front, image = run(single, state, [clips[name]], name, events)
                np.testing.assert_array_equal(image.flags, state.flags, strict=True)
                np.testing.assert_array_equal(image.overflow_count, state.overflow_count, strict=True)
                frames[name] = front, image
            packed = pack(names, frames)
            stats = verify(model, data, bounds, *packed)
            paired = check(model, data, bounds, *run(model, data, bounds, order, events))
            report['runs'].append(dict(nenv=count, phase=phase, order=order, bounds=bounds.tolist(),
                                       depths=depths, last_depths=(-data.geom_xpos[-1, :, 2]).tolist(),
                                       launches=events, paired=paired, **stats))
            if count == 129:
                cases[phase] = model, data, bounds, *packed
    return cases, report


@pytest.fixture(scope='module')
def measured():
    return exercise()[0]


@pytest.mark.parametrize('phase,centers', [('base', [0, 2]), ('clips', [2, 0]), ('order', [0, 2]),
                                           ('depths', [1, 0]), ('multiple', [2, -1]), ('return', [0, 2])])
def test_camera_order(measured, phase, centers):
    _, _, _, _, fields = measured[phase]
    np.testing.assert_array_equal(fields['raster_geomid'][0, :, 4, 24], centers)


@pytest.mark.parametrize('fault', ['setup_clip', 'image_clip', 'foreign_bucket', 'frame_offset'])
def test_reject_corruption(measured, fault):
    model, data, bounds, front, fields = measured['base']
    reason = 'camera bucket'
    if fault == 'setup_clip':
        front = measured['clips'][3]
    elif fault == 'image_clip':
        fields = measured['clips'][4]
        reason = 'packed geomid'
    elif fault == 'foreign_bucket':
        front = tuple(field.copy() for field in front)
        for field in front:
            field[-1, 0, 1] = field[-1, 1, 1]
    else:
        fields = {name: np.roll(value.reshape(-1, *value.shape[2:]), 1, axis=0).reshape(value.shape)
                  for name, value in fields.items()}
        reason = 'packed geomid'
    with pytest.raises(AssertionError, match=reason):
        verify(model, data, bounds, front, fields)


def launch(model, data, kernel, executable, stats):
    from neuron_sim.runtime import device as _device

    frames = data.nenv * model.ncam
    batches = (frames + 127) // 128
    model.cache((_device.__name__, kernel.segment, frames, kernel.G), lambda: executable)
    runtime, _ = _device._runtime()
    state = _device.DeviceData(frames, np.float32, {}, {}, {})
    for name in (*kernel.input_names, *kernel.output_names):
        state.tensors[name] = [None] * batches
    for name, shape in zip(kernel.output_names, stats['shapes'], strict=True):
        dtype = np.int32 if name in ('indices', 'overflow', 'lengths', 'raster_geomid') else np.float32
        state.fields[name] = (shape[1:], np.dtype(dtype))
    for batch, arrays in enumerate(kernel.batches(data)):
        for name, value in zip(kernel.input_names, arrays, strict=True):
            state.tensors[name][batch] = runtime.NrtpyTensor.from_numpy(value, name, core_id=0)
    events = []
    _device._launch(model, state, kernel, events)
    assert [event['executed'] for event in events] == ['chip'] * batches
    assert sum(event['nenv'] for event in events) == frames
    outputs = []
    for name in kernel.output_names:
        field = _device.read_field(state, name)
        outputs.append(field.reshape(data.nenv, model.ncam, *field.shape[2:]))
    return kernel.unpack(data, tuple(outputs)), [
        {key: event[key] for key in ('kernel', 'executed', 'nenv', 'seconds')} for event in events]


def raster_clip_exercise():
    from neuron_sim.render.core.raster_clip import kernel as raster_clip

    report = dict(target='trn2', core_id=0, visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'), seed=SEED,
                  resolution=[48, 8], fovy=90, extent=1, launch_unit='camera frames', compile={}, runs=[])
    compiled = {}
    for count in (2, 1, 129):
        if count == 2:
            model, data, bounds = cases()
        else:
            _, model, data = scene(np.float32, cameras=CAMERA * 2, nenv=count)
            bounds = make_raster_clip(model, [[5, 9], [1, 3]])
            positions = data.geom_xpos.copy()
            positions[-1, 2, 2] = -7
            data = data.replace(geom_xpos=positions)
        events, results = [], []
        for build in (raster_clip.build_setup, raster_clip.build):
            kernel = build(model, bounds)
            if kernel.segment not in compiled:
                compiled[kernel.segment], report['compile'][kernel.segment] = compile_probe(kernel)
            result, launches = launch(model, data, kernel, compiled[kernel.segment], report['compile'][kernel.segment])
            events.extend(launches)
            results.append(result)
        stats = check(model, data, bounds, *results)
        image = results[-1]
        centers = image.raster_geomid[0, :, 4, 24].tolist()
        if count == 2:
            sweep = image.raster_geomid[1, 8:32]
            assert np.any((sweep[0] == 0) & (sweep[12] == 1))
            assert set(np.unique(image.raster_geomid[:, -8:])) >= {-1, 0}
            primary = results
        else:
            assert centers == [2, 0]
            assert image.raster_depth[-1, 0, 4, 24] == 7
        report['runs'].append(dict(nenv=count, bounds=bounds.tolist(), launches=events, centers=centers, **stats))
    return primary, report


@pytest.fixture(scope='module')
def raster_clip_measured():
    results, report = raster_clip_exercise()
    return results, report


@pytest.mark.parametrize('cam,expected', list(enumerate(CENTERS)))
def test_centers(raster_clip_measured, cam, expected):
    (front, image), _ = raster_clip_measured
    assert image.raster_geomid[0, cam, 4, 24] == expected
    assert image.raster_depth[0, cam, 4, 24] == (2, 4, 8, -1)[expected]
    assert front[3][0, cam, 1] == (0 if expected < 0 else 2)


@pytest.mark.parametrize('index', range(len(SWEEP)))
def test_bounds(raster_clip_measured, index):
    (_, image), report = raster_clip_measured
    for cam in (8 + index, 32 + index):
        near, far = report['runs'][0]['bounds'][cam]
        depth = image.raster_depth[:, cam]
        assert np.all((depth == -1) | ((depth >= near) & (depth <= far)))
        expected = next((geom for geom, value in enumerate((2, 4, 8)) if near <= value <= far), -1)
        assert image.raster_geomid[0, cam, 4, 24] == expected
