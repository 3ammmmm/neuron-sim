"""Enumerate logical samples independently of the scheduler and tile helpers.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.core.render_resident_batches import raster_batches, ray_batches

pytestmark = pytest.mark.simulator


def _model(width, height, cameras):
    eyes = f'<camera resolution="{width} {height}"/>' * cameras
    xml = f'<mujoco><worldbody>{eyes}<geom type="plane" size="1 1 .1"/></worldbody></mujoco>'
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)


@pytest.fixture(scope='module')
def models():
    return _model(19, 9, 2), _model(10, 17, 1), _model(16, 8, 1)


def _rays(data, width):
    points = np.zeros((data.nenv, width, 3), np.float32)
    return data.replace(ray_pnt=points, ray_vec=np.ones_like(points))


def _check_rays(batches, start, stop, width, groups):
    expected = {}
    for env in range(start, stop):
        for ray in range(width):
            ordinal = env * ((width + 127) // 128) + ray // 128
            expected[ordinal // groups, ordinal % groups, ray % 128] = env, ray, env * width + ray
    assert [batch.launch for batch in batches] == sorted({key[0] for key in expected})
    actual = {}
    for batch in batches:
        valid = batch.valid
        assert valid.shape == (128, groups) and valid.dtype == np.bool_
        assert 0 <= batch.first < batch.first + len(batch.spans) <= groups
        for group in range(groups):
            member = group - batch.first
            if not 0 <= member < len(batch.spans):
                assert not valid[:, group].any()
                continue
            span = batch.spans[member]
            assert span.device_row == divmod(span.env, 128)
            assert 0 < span.count <= 128
            for lane in range(128):
                assert valid[lane, group] == (lane < span.count)
                if valid[lane, group]:
                    actual[batch.launch, group, lane] = span.env, span.start + lane, span.slot + lane
    assert actual == expected


@pytest.mark.parametrize('nenv,width,groups,start,stop', [
    (1, 0, 1, 0, 1), (1, 1, 4, 0, 1), (3, 127, 2, 0, 3), (4, 128, 2, 0, 4),
    (7, 129, 5, 1, 6), (7, 256, 3, 2, 2), (129, 257, 4, 0, 129), (131, 383, 5, 127, 130),
])
def test_ray_range(models, nenv, width, groups, start, stop):
    model = models[0]
    data = _rays(loader.make_data(model, nenv, np.float32), width)
    _check_rays(ray_batches(model, data, groups, start=start, stop=stop), start, stop, width, groups)


def test_previous_width(models):
    model = models[0]
    data = loader.make_data(model, 3, np.float32)
    for width in (127, 257, 1, 0, 129, 129, 128):
        data = _rays(data, width)
        batches = ray_batches(model, data, 3)
        _check_rays(batches, 0, 3, width, 3)
        assert ray_batches(model, data, 3) == batches
        data = data.replace(ray_dist=np.zeros((3, width), np.float32), ray_geomid=np.zeros((3, width), np.int32))


def test_resident_width(models):
    from neuron_sim.runtime.device import DeviceData

    model = models[0]
    for width in (128, 130, 0, 5):
        shapes = dict(geom_xpos=(1, 3), geom_xmat=(1, 3, 3), ray_pnt=(width, 3), ray_vec=(width, 3))
        fields = {name: (shape, np.dtype('float32')) for name, shape in shapes.items()}
        data = DeviceData(130, np.dtype('float32'), fields, {}, {})
        _check_rays(ray_batches(model, data, 5, start=126), 126, 130, width, 5)


def test_mismatched_inputs(models):
    model = models[0]
    data = _rays(loader.make_data(model, 2, np.float32), 129)
    with pytest.raises(ValueError, match='matching'):
        ray_batches(model, data.replace(ray_vec=data.ray_vec[:, :128]))


def _check_launches(batches, expected, capacities):
    assert [(batch.source, batch.launch) for batch in batches] == sorted({key[:2] for key in expected})
    actual = {}
    for batch in batches:
        assert batch.capacity == capacities[batch.source]
        assert len(batch.valid) == batch.capacity
        assert 0 <= batch.first < batch.first + len(batch.frames) <= batch.capacity
        for member, active in enumerate(batch.valid):
            key = batch.source, batch.launch, member
            assert active == (key in expected)
            if active:
                assert member >= batch.first
                actual[key] = batch.frames[member - batch.first]
    assert actual == expected


@pytest.mark.simulator
@pytest.mark.parametrize('sources,nenv,start,stop', [
    ((0,), 1, 0, 1), ((2,), 8, 0, 8), ((0, 1), 9, 0, 9), ((1, 0), 19, 3, 18),
    ((0, 0, 2), 65, 61, 65), ((0, 1, 2), 131, 0, 131), ((2, 1), 130, 127, 129),
])
def test_frame_routing(models, sources, nenv, start, stop):
    from neuron_sim.render.core.raster import kernel as raster

    selected = tuple(models[source] for source in sources)
    schedule = raster_batches(selected, nenv, start=start, stop=stop)
    capacities = [raster.build(model).frames for model in selected]
    sizes = [(19, 9), (10, 17), (16, 8)]
    eyes = [(source, cam, *sizes[index]) for source, index in enumerate(sources)
            for cam in range(2 if index == 0 else 1)]
    stride = sum(width * height for _, _, width, height in eyes)
    assert len(schedule.compose) == (stop - start) * len(eyes)
    setup, image = {}, {}
    cursor = start * stride
    for number, frame in enumerate(schedule.compose):
        env = start + number // len(eyes)
        source, cam, width, height = eyes[number % len(eyes)]
        assert frame.pose == (source, env, cam)
        camera = frame.camera
        assert (camera.width, camera.height) == (width, height)
        count = selected[source].ncam
        ordinal = env * count + cam
        setup[source, ordinal // 128, ordinal % 128] = frame
        block, member = divmod(env, capacities[source])
        image[source, block * count + cam, member] = frame
        assert (frame.start, frame.stop) == (cursor, cursor + width * height)
        for field, channels in [('raster_depth', 1), ('raster_geomid', 1), ('raster_rgb', 3), ('raster_normal', 3)]:
            assert frame.field_range(field) == range(cursor * channels, (cursor + width * height) * channels)
        assert camera.valid.sum() == width * height
        assert np.all(camera.indices[~camera.valid] == -1)
        for row in range(height):
            for col in range(width):
                tile = (row // 8) * ((width + 15) // 16) + col // 16
                lane = (row % 8) * 16 + col % 16
                assert camera.valid[tile, lane]
                assert frame.target(tile, lane) == cursor
                cursor += 1
    assert cursor == stop * stride
    _check_launches(schedule.setup, setup, [128] * len(selected))
    _check_launches(schedule.image, image, capacities)


def test_repeat_and_resize(models):
    for model in (models[0], models[1], models[0]):
        schedule = raster_batches(model, 10)
        assert [frame.pose for frame in schedule.compose] == [
            (0, env, cam) for env in range(10) for cam in range(model.ncam)]
        assert schedule.compose[-1].stop == 10 * sum(int(width * height) for width, height in model.cam_resolution)


def test_empty_frames(models):
    for schedule in (raster_batches((), 7), raster_batches(models, 0), raster_batches(models, 7, start=4, stop=4),
                     raster_batches(_model(1, 1, 0), 1)):
        assert schedule.setup == schedule.image == schedule.compose == ()


@pytest.mark.parametrize('start,stop', [(-1, 2), (2, 1), (1, 4), (False, 2), (0, 1.5)])
def test_bad_bounds(models, start, stop):
    data = loader.make_data(models[0], 3, np.float32)
    with pytest.raises(ValueError, match='environment'):
        ray_batches(models[0], data, start=start, stop=stop)
    with pytest.raises(ValueError, match='environment'):
        raster_batches(models, 3, start=start, stop=stop)
