"""Address and port checks only; synthetic labels are not intersection results.
"""

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_render import RayOptions
from neuron_sim.render.core.ray_batch_bindings import bind_ray_batch

pytestmark = pytest.mark.simulator


@pytest.fixture(scope='module')
def model():
    xml = '<mujoco><worldbody><geom size="1"/><geom type="box" size="1 2 3"/></worldbody></mujoco>'
    return loader.put_model(mj.MjModel.from_xml_string(xml)).cast(np.float32)


def _request(model, nenv, width, phase=0):
    data = loader.make_data(model, nenv, np.float32)
    env, local = np.indices((nenv, width))
    source = local % 11
    points = np.stack((env, source, env + phase), axis=-1).astype(np.float32)
    vectors = np.stack((source + 1, env - phase, -2 * source), axis=-1).astype(np.float32)
    poses = np.arange(nenv * model.ngeom * 3, dtype=np.float32).reshape(nenv, model.ngeom, 3)
    matrices = np.arange(poses.size * 3, dtype=np.float32).reshape(*poses.shape, 3)
    return data.replace(ray_pnt=points, ray_vec=vectors, geom_xpos=poses + phase, geom_xmat=matrices - phase)


def _roundtrip(plan, labels, misses):
    data = plan.data
    nenv, width = labels.shape
    groups = plan.kernel.G
    tiles = (width + 127) // 128
    launches = (nenv * tiles + groups - 1) // groups
    ports = list(plan.pack())
    assert len(ports) == launches
    outputs = []
    for batch, ((positions, matrices, points, vectors), spans) in enumerate(ports):
        expected_size = min(groups, nenv * tiles - batch * groups)
        assert len(spans) == expected_size
        assert positions.shape == (1, groups, max(1, data.geom_xpos.shape[1]), 3)
        assert matrices.shape == (*positions.shape[:-1], 9)
        assert points.shape == vectors.shape == (128, groups, 1, 3)
        for array in (positions, matrices, points, vectors):
            assert array.dtype == np.float32
            np.testing.assert_array_equal(array[:, expected_size:], 0)
        dist = np.full((128, groups, 1, 1), np.nan, np.float32)
        ids = np.full(dist.shape, -777, np.int32)
        outputs.append((dist, ids))

    expected_dist = np.where(misses, -1, labels + .25).astype(np.float32)
    expected_ids = np.where(misses, -1, labels + 100000).astype(np.int32)
    for env in range(nenv):
        for local in range(width):
            tile, lane = divmod(local, 128)
            batch, group = divmod(env * tiles + tile, groups)
            (positions, matrices, points, vectors), spans = ports[batch]
            span = spans[group]
            assert (span.env, span.start + lane, span.slot + lane) == (env, local, env * width + local)
            if lane == 0:
                assert span.count == min(128, width - local)
                section = slice(local, local + 128)
                for actual, source in ((points, data.ray_pnt), (vectors, data.ray_vec)):
                    np.testing.assert_array_equal(actual[:span.count, group, 0], source[env, section], strict=True)
                    np.testing.assert_array_equal(actual[span.count:, group], 0)
                if data.geom_xpos.shape[1]:
                    np.testing.assert_array_equal(positions[0, group], data.geom_xpos[env])
                    np.testing.assert_array_equal(matrices[0, group], data.geom_xmat[env].reshape(-1, 9))
                else:
                    np.testing.assert_array_equal(positions[0, group], 0)
                    np.testing.assert_array_equal(matrices[0, group], 0)
            dist, ids = outputs[batch]
            dist[lane, group, 0, 0] = expected_dist[env, local]
            ids[lane, group, 0, 0] = expected_ids[env, local]
    result = plan.unpack(iter(outputs))
    np.testing.assert_array_equal(result[0], expected_dist, strict=True)
    np.testing.assert_array_equal(result[1], expected_ids, strict=True)
    return result


@pytest.mark.parametrize('nenv,width,groups', [
    (0, 129, 2), (1, 0, 1), (7, 0, 3), (1, 1, 4), (2, 127, 1), (3, 128, 3), (7, 129, 3),
    (2, 255, 4), (3, 256, 2), (5, 257, 4), (129, 3, 7), (1, 513, 2),
])
def test_dense_addresses(model, nenv, width, groups):
    data = _request(model, nenv, width)
    labels = np.arange(nenv * width).reshape(nenv, width)
    _roundtrip(bind_ray_batch(model, data, groups), labels, labels % 13 == 5)


@pytest.mark.parametrize('widths', [(137, 11, 131), (257, 0, 257, 1), (129, 129, 3, 128, 259)])
def test_recover_permuted_occurrences(model, widths):
    nenv = 5
    total = sum(widths)
    original = _request(model, nenv, total)
    rng = np.random.default_rng(1248)
    order = np.stack([rng.permutation(total) for _ in range(nenv)])
    recovered = np.full((nenv, total), -1, np.int32)
    previous = original
    offset = 0
    for phase, width in enumerate(widths):
        env = np.roll(np.arange(nenv), phase)[:, None]
        occurrence = order[env[:, 0], offset:offset + width]
        labels = env * total + occurrence
        data = previous.replace(ray_pnt=original.ray_pnt[env, occurrence], ray_vec=original.ray_vec[env, occurrence],
                                geom_xpos=original.geom_xpos[env[:, 0]], geom_xmat=original.geom_xmat[env[:, 0]])
        dist, ids = _roundtrip(bind_ray_batch(model, data, 3), labels, np.zeros(labels.shape, bool))
        recovered[env, occurrence] = ids - 100000
        previous = data.replace(ray_dist=dist, ray_geomid=ids)
        offset += width
    np.testing.assert_array_equal(recovered, np.arange(nenv * total).reshape(nenv, total))


def test_strided_and_broadcast_inputs(model):
    base = _request(model, 3, 257)
    points = base.ray_pnt[:, ::-2]
    data = base.replace(ray_pnt=points, ray_vec=np.broadcast_to(base.ray_vec[:, :1], points.shape))
    labels = np.arange(3 * 257).reshape(3, 257)[:, ::-2]
    _roundtrip(bind_ray_batch(model, data, 4), labels, labels % 7 == 0)


def test_all_misses_replace_stale_hits():
    model = loader.put_model(mj.MjModel.from_xml_string('<mujoco/>')).cast(np.float32)
    data = _request(model, 3, 129).replace(ray_dist=np.ones((3, 129), np.float32),
                                          ray_geomid=np.zeros((3, 129), np.int32))
    _roundtrip(bind_ray_batch(model, data, 4), np.arange(387).reshape(3, 129), True)


@pytest.mark.simulator
def test_resident_metadata_only(model):
    from neuron_sim.runtime.device import DeviceData

    data = _request(model, 129, 129)
    fields = {name: (getattr(data, name).shape[1:], data.dtype)
              for name in ('geom_xpos', 'geom_xmat', 'ray_pnt', 'ray_vec')}
    tensors = {name: [object(), object()] for name in fields}
    resident = DeviceData(data.nenv, data.dtype, fields, tensors, {})
    options = RayOptions(geomgroup=(0, 1, 0, 1, 0, 1))
    plan = bind_ray_batch(model, resident, 5, options=options)
    assert plan.data is resident and plan.kernel.options == options
    assert plan.kernel.batch_shape == (129, 129)
    spans = [span for batch in plan.groups() for span in batch]
    assert len(spans) == 258
    for index, span in enumerate(spans):
        env, tile = divmod(index, 2)
        assert span.device_row == divmod(env, 128)
        assert (span.start, span.count, span.slot) == (128 * tile, 128 - 127 * tile, env * 129 + 128 * tile)
    with pytest.raises(TypeError, match='resident'):
        plan.pack()


@pytest.mark.parametrize('field,shape', [('ray_vec', (2, 3)), ('ray_pnt', (2, 4, 3)), ('ray_vec', (2, 5, 1)),
                                         ('geom_xpos', (2, 1, 3)), ('geom_xmat', (2, 2, 9))])
def test_reject_wrong_layout(model, field, shape):
    data = _request(model, 2, 5).replace(**{field: np.zeros(shape, np.float32)})
    with pytest.raises(ValueError):
        bind_ray_batch(model, data)


@pytest.mark.parametrize('count', [1, 3])
def test_reject_missing_or_extra_launch(model, count):
    plan = bind_ray_batch(model, _request(model, 2, 129), 2)
    pair = np.zeros((128, 2, 1, 1), np.float32), np.zeros((128, 2, 1, 1), np.int32)
    with pytest.raises(ValueError, match='zip'):
        plan.unpack([pair] * count)
