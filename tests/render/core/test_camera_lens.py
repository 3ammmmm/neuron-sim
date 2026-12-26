from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.camera_lens import host
from neuron_sim.render.core.camera_lens import reference as camera_lens
from neuron_sim.render.core.camera_lens import reference as numpy_ref
from neuron_sim.render.core.camera_lens.host import Lens, bind, cameras
from neuron_sim.render.core.ray import reference as reference_ray
from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


@pytest.mark.parametrize('kind,xi', [('unknown', 0), ('pinhole', .5), ('fisheye', 0), ('fisheye', 1.1),
                                     ('fisheye', np.inf), ('fisheye', np.nan), ('fisheye', True),
                                     (np.array(['pinhole']), 0)])
def test_invalid_lens(kind, xi):
    with pytest.raises((TypeError, ValueError)):
        Lens(kind, xi)


@pytest.mark.parametrize('selection', [{-1: Lens()}, {2: Lens()}, {True: Lens()}, {0: 'fisheye'}, [Lens()]])
def test_invalid_selection(selection):
    with pytest.raises((TypeError, ValueError)):
        cameras(SimpleNamespace(ncam=2), selection)


def test_selection():
    model = SimpleNamespace(ncam=2, cam_resolution=[[32, 24], [10, 16]], cam_fovy=[90, 60])
    default = cameras(model)
    mixed = cameras(model, {1: Lens('fisheye', .75)})
    assert default[0] == mixed[0] and default[1].xi == 0
    assert mixed[1].focal == 3.75 and mixed[1].xi == .75
    assert cameras(model) == default


@pytest.mark.parametrize('angle,width', [(180, 1), (0, 1), (np.nan, 1), (60, 0)])
def test_invalid_intrinsics(angle, width):
    with pytest.raises(ValueError):
        cameras(SimpleNamespace(ncam=1, cam_resolution=[[width, 4]], cam_fovy=[angle]))


@pytest.mark.parametrize('shape', [(1, 1, 2), (1, 2, 1, 2), (1, 1, 0, 2), (1, 1, 1, 3)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        bind(SimpleNamespace(ncam=1), SimpleNamespace(nenv=1, dtype=np.float32), pixels=np.zeros(shape))


LENSES = {1: host.Lens('fisheye', 1.), 2: host.Lens('fisheye', .5)}
LIMIT = 16 * np.finfo(np.float32).eps


def scene(count):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <camera resolution="11 9" fovy="90" pos="1 2 3"/>
      <camera resolution="11 9" xyaxes="0 1 0 -1 0 0" pos="1 2 3"/>
      <camera resolution="11 9" pos="1 2 3"/>
      <geom type="plane" size="0 0 .1"/>
      <geom type="sphere" size=".25" pos="1 4 1.5"/>
    </worldbody></mujoco>''')
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, [state] * count, model, np.float32)
    data.cam_xpos[:, :, 0] += np.arange(count)[:, None] / 128
    return model, data


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    args = next(kernel.batches(data))
    folder.mkdir()
    with kernel.compilation(folder):
        path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path).stat().st_size > 0
    return outputs


def check(actual, expected):
    error = abs(actual.astype(float) - expected)
    ratio = error / (LIMIT * (1 + abs(expected)))
    assert np.max(ratio) <= 1


def execute(model, data, inputs, projection, level, folder):
    from neuron_sim.render.core.camera_lens import kernel as camera_lens
    from tests.support import kernel_contract_checks as _testing

    if level == 'nki':
        with _testing.simulator_only():
            run = camera_lens.project if projection else camera_lens.rays
            return run(model, data, inputs, LENSES)
    query = host.bind(model, data, **{'points' if projection else 'pixels': inputs})
    kernel = camera_lens.build(model, count=inputs.shape[2], lenses=LENSES, projection=projection)
    outputs = compiled(kernel, query, folder)
    assert np.isin(outputs[-1], [0, 1]).all()
    fields = {}
    for name, raw in zip(kernel.writes, outputs, strict=True):
        target = getattr(query, name)
        fields[name] = raw[:data.nenv].reshape(target.shape).astype(target.dtype)
    return query.replace(**fields)


@pytest.mark.parametrize('level,count', [pytest.param('nki', 1, marks=pytest.mark.simulator),
                                         pytest.param('nki', 129, marks=pytest.mark.simulator),
                                         pytest.param('trn2', 7, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('projection', [True, False])
def test_mixed(level, count, projection, tmp_path):
    from neuron_sim.render.core.ray import kernel as ray
    from tests.support import kernel_contract_checks as _testing

    model, data = scene(count)
    rng = np.random.default_rng(953)
    if projection:
        offsets = np.array([[0, 0, -1], [4, 0, -3], [0, 3, -4], [1, 0, 0], [0, 0, 1], [0, 0, 0],
                            [-2, -1, -4], [1, 1, -2], [0, 7, -7], [0, 7.001, -7]], np.float32)
        extra = rng.uniform(-2, 2, (230, 3)).astype(np.float32)
        extra[:, 2] -= 3
        inputs = np.concatenate((offsets, extra)) + data.cam_xpos[:, :, None]
        local = inputs - data.cam_xpos[:, :, None]
        near = abs(local[..., 2]) < LIMIT
        bounds = -local[:, 0, :, 2:] * np.array([11 / 9, 1])
        near[:, 0] |= (abs(abs(local[:, 0, :, :2]) - bounds) < LIMIT * (abs(bounds) + 1)).any(-1)
        threshold = np.count_nonzero(near)
        expected = numpy_ref.project(model, data, inputs, LENSES)
    else:
        pixels = [[5, 4], [7.25, 4], [5, 1], [9.5, 4], [10, 0], [-1, 3], [4, 6], [6, 3]]
        pixels.append([5, np.nextafter(np.float32(-.5), np.float32(-1))])
        extra = rng.uniform([-1, -1], [11, 9], (216, 2))
        samples = np.vstack((pixels, extra)).astype(np.float32)
        inputs = np.broadcast_to(samples, (count, 3, len(samples), 2))
        radial = ((inputs[:, 1:] - [5, 4])**2).sum(-1)
        threshold = np.count_nonzero(abs(radial - 4.5**2) < LIMIT * (1 + 4.5**2))
        threshold += np.count_nonzero(abs(inputs[:, 0, :, 1] + .5) < LIMIT * 1.5)
        expected = numpy_ref.rays(model, data, inputs, LENSES)
    assert threshold * 100 <= expected.valid.size
    actual = execute(model, data, inputs, projection, level, tmp_path / 'lens')
    np.testing.assert_array_equal(actual.valid, expected.valid)
    if projection:
        check(actual.pixels, expected.pixels)
        check(actual.pixels[:, 1, 1], np.array([5., 6.25]))
        check(actual.pixels[:, 2, 1], np.array([5 + 9 / 5.5, 4]))
        np.testing.assert_array_equal(actual.valid[0, :, 3], [False, True, True])
        np.testing.assert_array_equal(actual.valid[0, 0, 8:10], [True, False])
        check(actual.pixels[:, 0, 8], np.array([5., -.5]))
        np.testing.assert_array_equal(actual.pixels[~actual.valid], 0)
    else:
        check(actual.ray_vec, expected.ray_vec)
        check(actual.ray_pnt, expected.ray_pnt)
        check(actual.ray_vec[:, 0, 1], np.array([1, 0, -2]) / np.sqrt(5))
        check(actual.ray_vec[:, 1, 1], np.array([0, .8, -.6]))
        check(actual.ray_vec[:, 1, 3], np.array([0, 1, 0]))
        np.testing.assert_array_equal(actual.ray_vec[:, 1:, 3, 2], 0)
        np.testing.assert_array_equal(actual.valid[0, :, 4], [True, False, False])
        assert not actual.valid[:, :, 8].any()
        np.testing.assert_array_equal(actual.ray_vec[~actual.valid], 0)
        if level == 'trn2':
            subset = actual.replace(**{key: getattr(actual, key)[:, :, :8] for key in ('ray_vec', 'ray_pnt', 'valid')})
            packed = host.ray_inputs(data, subset)
            distances, ids = compiled(ray.build(model), packed, tmp_path / 'ray')
            replay = reference_ray.run(model, packed)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': distances[:24, 0, 0, 0],
                                                       'ray_geomid': ids[:24, 0, 0, 0]},
                                          {'ray_dist': replay.ray_dist[0], 'ray_geomid': replay.ray_geomid[0]})
            assert ids[9, 0, 0, 0] == 1
            check(distances[9, 0, 0], np.array([2.25]))
            point = packed.ray_pnt[0, 9] + distances[9, 0, 0, 0] * packed.ray_vec[0, 9]
            check(point, np.array([1., 3.8, 1.65]))


@pytest.mark.simulator
def test_nki_trace():
    from tests.support import kernel_contract_checks as _testing

    model, data = scene(1)
    pixels = np.broadcast_to([[5, 4], [7.25, 4], [10, 0]], (1, 3, 3, 2))
    with _testing.simulator_only():
        query, hits = host.trace(model, data, pixels, LENSES)
    np.testing.assert_array_equal(hits.ray_geomid[0, 3:6], [0, 1, -1])
    check(hits.ray_dist[0, 3:6], np.array([3., 2.25, -1]))
    check(query.ray_pnt[0, 1, 1] + hits.ray_dist[0, 4] * query.ray_vec[0, 1, 1], np.array([1., 3.8, 1.65]))


@pytest.mark.simulator
def test_nki_default_frame_and_tail():
    from neuron_sim.render.core.camera_lens import kernel as camera_lens
    from tests.support import kernel_contract_checks as _testing

    model, data = scene(1)
    rows, cols = np.indices((9, 11))
    samples = np.tile(np.stack((cols, rows), axis=-1).reshape(-1, 2), (3, 1))
    pixels = np.broadcast_to(samples, (1, 3, len(samples), 2))
    with _testing.simulator_only():
        result = camera_lens.rays(model, data, pixels)
        explicit = camera_lens.rays(model, data, pixels, {1: host.Lens()})
    assert result.valid.all()
    np.testing.assert_array_equal(result.ray_vec, explicit.ray_vec)
    check(result.ray_vec, numpy_ref.rays(model, data, pixels).ray_vec)


@pytest.mark.simulator
def test_nki_nonfinite_isolation():
    from neuron_sim.render.core.camera_lens import kernel as camera_lens

    model, data = scene(3)
    pixels = np.full((3, 3, 1, 2), [5, 4], np.float32)
    pixels[1, 0, 0, 0] = np.nan
    pixels[1, 1, 0, 1] = np.inf
    result = camera_lens.rays(model, data, pixels, LENSES)
    np.testing.assert_array_equal(result.valid[..., 0], [[1, 1, 1], [0, 0, 1], [1, 1, 1]])
    np.testing.assert_array_equal(result.ray_vec[~result.valid], 0)


def reference_scene(dtype):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <camera resolution="32 24" fovy="60" pos="1 -1 3" xyaxes="0 1 0 -1 0 0"/>
        <geom type="plane" size="0 0 .1"/>
        <geom type="sphere" size=".25" pos="1 1 1.5"/>
    </worldbody></mujoco>''')
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    model = loader.put_model(source).cast(dtype)
    return source, state, model, loader.put_data(source, [state], model, dtype)


def close(actual, reference):
    limit = 16 * np.finfo(actual.dtype).eps
    assert np.all(abs(actual - reference) <= limit * (abs(reference) + 1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('xi', [.5, .7, 1.])
def test_angular_reference(dtype, xi):
    _, _, model, data = reference_scene(dtype)
    lenses = {0: host.Lens('fisheye', xi)}
    theta = np.linspace(0, np.pi / 2, 201)
    azimuth = np.linspace(-np.pi, 3 * np.pi, len(theta))
    horizontal, vertical = np.cos(azimuth), np.sin(azimuth)
    directions = np.stack((-np.sin(theta) * vertical, np.sin(theta) * horizontal, -np.cos(theta)), axis=-1)
    directions[-1] = (0, -1, 0)
    radius = 12 * xi * np.sin(theta) / (xi + np.cos(theta))
    pixels = np.stack((15.5 + radius * horizontal, 11.5 - radius * vertical), axis=-1)
    pixels[-1] = (3.5, 11.5)
    points = data.cam_xpos[:, :, None] + 8 * directions
    forward = camera_lens.project(model, data, points, lenses)
    inverse = camera_lens.rays(model, data, pixels[None, None], lenses)
    assert forward.valid.all() and inverse.valid.all()
    close(forward.pixels[0, 0], pixels)
    close(inverse.ray_vec[0, 0], directions)
    np.testing.assert_array_equal(inverse.ray_vec[0, 0, 0], [0, 0, -1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_default_pinhole(dtype):
    _, _, model, data = reference_scene(dtype)
    rows, cols = np.indices((24, 32))
    pixels = np.stack((cols, rows), axis=-1).reshape(1, 1, -1, 2)
    expected = np.stack((rows - 11.5, cols - 15.5, np.full(rows.shape, -12 * np.sqrt(3))), axis=-1)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    implicit = camera_lens.rays(model, data, pixels)
    explicit = camera_lens.rays(model, data, pixels, {0: host.Lens()})
    assert implicit.valid.all()
    np.testing.assert_array_equal(implicit.ray_vec, explicit.ray_vec)
    close(implicit.ray_vec.reshape(expected.shape), expected)


def test_pinhole_closed_edge():
    source, _, _, data = reference_scene(np.float32)
    source.cam_fovy[0] = 90
    source.cam_resolution[0] = [11, 9]
    model = loader.put_model(source).cast(np.float32)
    depth = np.arange(1, 201, dtype=np.float32)
    height = depth / 2
    height[[6, 34]] = [7, 35]
    points = data.cam_xpos[:, :, None] + np.stack((-height, np.zeros_like(depth), -depth), axis=-1)
    edge = camera_lens.project(model, data, points)
    assert edge.valid.all()
    close(edge.pixels[..., 0], 5.)
    close(edge.pixels[..., 1], 4 - 4.5 * (height / depth))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('lens', [host.Lens(), host.Lens('fisheye', .8)])
def test_sensor_top_edge(dtype, lens):
    _, _, model, data = reference_scene(dtype)
    pixels = np.full((1, 1, 201, 2), [15.5, 11.5], dtype=dtype)
    pixels[0, 0, :, 1] = np.linspace(0, 23, 201)
    pixels[0, 0, :2, 1] = [-.5, np.nextafter(dtype(-.5), dtype(-1))]
    result = camera_lens.rays(model, data, pixels, {0: lens})
    np.testing.assert_array_equal(result.valid[0, 0], np.arange(201) != 1)
    np.testing.assert_array_equal(result.ray_vec[0, 0, 1], 0)


def test_invalid():
    _, _, model, data = reference_scene(np.float64)
    lenses = {0: host.Lens('fisheye', .8)}
    pixels = [[27.501, 11.5], [0, 0], [np.nan, 0], [1, np.inf]]
    inverse = camera_lens.rays(model, data, [[pixels]], lenses)
    assert not inverse.valid.any() and not inverse.ray_vec.any() and not inverse.ray_pnt.any()
    points = [[1, -1, 3], [1, -1, 4], [1, np.inf, 1]]
    forward = camera_lens.project(model, data, [[points]], lenses)
    assert not forward.valid.any() and not forward.pixels.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_trace_c(dtype):
    source, state, model, data = reference_scene(dtype)
    pixels = [[[[15.5, 11.5], [21.5, 11.5], [0, 0]]]]
    query, hits = host.trace(model, data, pixels, {0: host.Lens('fisheye', 1)}, device='reference')
    expected = np.full((1, 3), -1., dtype=dtype)
    ids = np.full((1, 3), -1, np.int32)
    for index, direction in enumerate([[0, 0, -1], [0, .8, -.6]]):
        vector = np.array(direction, dtype=dtype).astype(float)
        expected[0, index] = mujoco.mj_ray(source, state, np.array([1., -1., 3.]), vector,
                                           None, True, -1, ids[0, index:index + 1])
    testing.assert_fields({'ray_dist': hits.ray_dist, 'ray_geomid': hits.ray_geomid},
                          {'ray_dist': expected, 'ray_geomid': ids}, 'ray', '*', dtype)
    np.testing.assert_array_equal(ids, [[0, 1, -1]])
    close(query.ray_pnt[0, 0, 1] + hits.ray_dist[0, 1] * query.ray_vec[0, 0, 1], np.array([1., .8, 1.65]))
