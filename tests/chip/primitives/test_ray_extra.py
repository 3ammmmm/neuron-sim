"""Exercise height-field and cylinder rays through the world-space ray kernel on trn2."""

import json

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.core.ray import reference as numpy_ref
from tests.primitives import test_ray_cylinder_replay as cylinder
from tests.primitives import test_ray_hfield_traversal_replay as ridge

pytestmark = pytest.mark.chip

SEED = 1274
WIDTH = 21


@pytest.fixture(scope='module')
def packets(tmp_path_factory):
    folder = tmp_path_factory.mktemp('packets')
    result = {}
    for family, replay in [('ridge', ridge), ('cylinder', cylinder)]:
        path = folder / f'{family}.npz'
        replay.freeze(path, 129)
        with np.load(path, allow_pickle=False) as packet:
            result[family] = dict(packet)
    return result


def scene(family, packet, dtype):
    if family == 'ridge':
        rows, cols = packet['heights'].shape
        size = ' '.join(map(str, packet['size'].astype(float)))
        asset = f'<hfield name="h" nrow="{rows}" ncol="{cols}" size="{size}"/>'
        geoms = '<geom type="hfield" hfield="h"/>'
    else:
        asset = ''
        radius, half = cylinder.inputs(1, dtype)['size'][:2].astype(float)
        geoms = f'<geom type="cylinder" size="{radius} {half}"/>' * 2
    model = mj.MjModel.from_xml_string(f'<mujoco><asset>{asset}</asset><worldbody>{geoms}</worldbody></mujoco>')
    if family == 'ridge':
        model.hfield_data[:] = packet['heights'].ravel()
    source = mj.MjData(model)
    mj.mj_forward(model, source)
    return model, source, loader.put_model(model).cast(dtype)


@pytest.fixture(scope='module')
def scenes(packets):
    return {(family, dtype): scene(family, packet, dtype) for family, packet in packets.items()
            for dtype in (np.float32, np.float64)}


def sweep(family):
    offset = np.linspace(-.16, .16, WIDTH)[:, None]
    slope = np.linspace(-.04, .04, WIDTH)[None, :]

    def xyz(first, second, third):
        return np.stack(np.broadcast_arrays(first, second, third, offset, slope)[:3], axis=-1)

    if family == 'ridge':
        cases = [
            (xyz(-2.4, .52 + offset, .95), xyz(1, slope, -.25)),
            (xyz(2.4, -.52 + offset, .95), xyz(-1, slope, -.25)),
            (xyz(-1.42 + offset, -1.8, .8), xyz(slope, 1, -.25)),
            (xyz(-2.4, .52 + offset, 1.04), xyz(1, slope, 0)),
            (xyz(-2.4, -.52 + offset, .05), xyz(1, slope, 0)),
        ]
    else:
        cases = []
        for sign in (-1, 1):
            cases.extend([
                (xyz(.15, offset, sign * 2.1), xyz(.5 + slope, 0, -sign)),
                (xyz(1.45, offset, sign * .1), xyz(-1, 0, sign * (.8 + slope))),
            ])
        cases.append((xyz(1.45, offset, 2.1), xyz(-1, 0, slope)))
    return tuple(np.concatenate(parts, axis=1) for parts in zip(*cases, strict=True))


def inputs(family, packet, model, count, by_env=False):
    dtype = model.dtype
    if count:
        if family == 'ridge':
            point, vector = packet['point'][:count], packet['direction'][:count]
            center, rotation = np.zeros(3), np.eye(3)
        else:
            original = packet if dtype == np.float32 else cylinder.inputs(count, dtype)
            point, vector = original['origin'][:count], original['direction'][:count]
            center, rotation = original['center'], original['rotation']
        if by_env:
            point, vector = point[:, None], vector[:, None]
            center = np.repeat(center[None], count, axis=0)
            rotation = np.repeat(rotation[None], count, axis=0)
        else:
            point, vector = point[None], vector[None]
            center, rotation = center[None], rotation[None]
    else:
        rng = np.random.default_rng(SEED)
        quat = rng.normal(size=(WIDTH, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        rotation = np.empty((WIDTH, 3, 3))
        for matrix, unit in zip(rotation, quat, strict=True):
            mj.mju_quat2Mat(matrix.ravel(), unit)
        center = rng.uniform(-.5, .5, (WIDTH, 3))
        local, direction = sweep(family)
        point = local @ rotation.transpose(0, 2, 1) + center[:, None]
        vector = direction @ rotation.transpose(0, 2, 1)
    positions = np.repeat(center[:, None], model.ngeom, axis=1)
    matrices = np.repeat(rotation[:, None], model.ngeom, axis=1)
    if family == 'cylinder':
        if count:
            positions[:, 1] += 10
        else:
            positions[1::2, 0] += 10
    return loader.make_data(model, len(point), dtype).replace(
        geom_xpos=positions.astype(dtype), geom_xmat=matrices.astype(dtype),
        ray_pnt=point.astype(dtype), ray_vec=vector.astype(dtype))


def mujoco_reference(mjm, source, data):
    shape = data.ray_pnt.shape[:2]
    distance = np.empty(shape)
    ids = np.empty(shape, np.int32)
    tied = np.zeros(shape, bool)
    rng = np.random.default_rng(SEED)
    perturbed_id = np.empty(1, np.int32)
    for env in range(data.nenv):
        source.geom_xpos[:] = data.geom_xpos[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for lane, (point, vector) in enumerate(zip(data.ray_pnt[env].astype(float),
                                                   data.ray_vec[env].astype(float), strict=True)):
            dist = mj.mj_ray(mjm, source, point, vector, None, 1, -1, ids[env, lane:lane+1])
            distance[env, lane] = dist
            speed = np.linalg.norm(vector)
            for _ in range(4):
                origin = point + rng.normal(0, 1e-4, 3)
                unit = vector / speed + rng.normal(0, 1e-4, 3)
                unit /= np.linalg.norm(unit)
                other = mj.mj_ray(mjm, source, origin, unit, None, 1, -1, perturbed_id)
                assert perturbed_id[0] == ids[env, lane]
                if dist >= 0:
                    assert abs(other - dist * speed) < .01 * max(1., dist * speed)
            if mjm.ngeom == 2 and dist >= 0:
                candidates = [mj.mju_rayGeom(source.geom_xpos[index], source.geom_xmat[index],
                                             mjm.geom_size[index], point, vector, mj.mjtGeom.mjGEOM_CYLINDER)
                              for index in range(2)]
                tied[env, lane] = candidates[0] == candidates[1] == dist
    return distance, ids, tied


def witness(family, model, distance):
    point, vector = sweep(family)
    if family == 'ridge':
        left, right, across, over, entry = np.split(distance, 5, axis=1)
        assert (over == -1).all()
        assert (entry > 0).all() and (entry < .5).all()
        assert (across > 1.8).all() and (across < 3.3).all()
        for hit in (left, right):
            base = -point[:, :WIDTH, 2] / vector[:, :WIDTH, 2]
            assert (1.4 < hit).all() and (hit < 2.4).all()
            assert (hit < base).all() and (base < 4.4).all()
    else:
        radius, half = model.geom_size[0, :2]
        assert (distance[:, -WIDTH:] == -1).all()
        for index, sign in enumerate((-1, -1, 1, 1)):
            block = slice(index * WIDTH, (index + 1) * WIDTH)
            origin, direction = point[:, block], vector[:, block]
            cap = (sign * half - origin[..., 2]) / direction[..., 2]
            radial = np.sqrt(radius**2 - origin[..., 1]**2)
            side = (radial - origin[..., 0]) / direction[..., 0]
            assert (abs(origin[..., 2] + side * direction[..., 2]) < half).all()
            assert (abs(origin[..., 0] + cap * direction[..., 0]) < radial).all()
            first, last = (cap, side) if index % 2 == 0 else (side, cap)
            assert (0 < first).all() and (first < last).all()
            testing.assert_fields({'ray_dist': distance[:, block]}, {'ray_dist': first}, 'ray')


def chip(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.ray import kernel as ray

    kernel = ray.build(model, nenv=data.nenv, nray=data.ray_pnt.shape[1])
    dist = np.empty(data.ray_pnt.shape[:2], np.float32)
    ids = np.empty(dist.shape, np.int32)
    launches = []
    for (tile,), args in kernel._packed(data):
        state = _device.DeviceData(128, np.float32, {}, {}, {})
        for name, array in zip(kernel.reads, args, strict=True):
            state.tensors[name] = [_device._upload_batch(array, name, None)]
        for name, output in zip(kernel.writes, (dist, ids), strict=True):
            state.fields[name] = ((1, 1, 1), output.dtype)
            state.tensors[name] = [None]
        _device._launch(model, state, kernel, launches)
        for name, output in zip(kernel.writes, (dist, ids), strict=True):
            values = _device.read_field(state, name).ravel()[tile.valid]
            output[tile.env, tile.start:tile.start + len(values)] = values
    assert len(launches) == data.nenv * ((dist.shape[1] + 127) // 128)
    assert all(item['executed'] == 'chip' and item['kernel'] == 'ray' for item in launches)
    return dist, ids, launches


def check(actual, ids, expected, *, device=False):
    from tests.support import kernel_contract_checks as _testing

    distance, winner, tied = expected
    np.testing.assert_array_equal(actual >= 0, distance >= 0, err_msg='hit mismatch')
    np.testing.assert_array_equal(actual[distance < 0], -1)
    legal = ids == winner
    if actual.dtype == np.float32:
        legal |= tied & ((ids == 0) | (ids == 1))
    assert legal.all(), 'ray_geomid mismatch'
    if device:
        _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual}, {'ray_dist': distance.astype('f')})
        table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
        rule = testing._comparison_entry(table, 'ray', '*', 'ray_dist', distance)
        scaled = np.abs(actual - distance) / (np.abs(distance) + rule['floor'])
        assert scaled.max() <= rule['kernel'], 'ray_dist exceeds kernel tolerance against double C output'
    else:
        testing.assert_fields({'ray_dist': actual}, {'ray_dist': distance}, 'ray', '*', actual.dtype)
    return float(np.abs(actual - distance).max())


@pytest.mark.parametrize('family', ['ridge', 'cylinder'])
@pytest.mark.parametrize(('count', 'by_env'), [(1, False), (7, False), (129, False), (129, True), (0, False)],
                         ids=['one', 'seven', 'tail', 'environments', 'sweep'])
def test_device(family, count, by_env, packets, scenes):
    packet = packets[family]
    errors = {}
    for dtype in (np.float64, np.float32):
        mjm, source, model = scenes[family, dtype]
        data = inputs(family, packet, model, count, by_env)
        expected = mujoco_reference(mjm, source, data)
        result = numpy_ref.run(model, data)
        errors[dtype.__name__] = check(result.ray_dist, result.ray_geomid, expected)
        if dtype == np.float64:
            if not count:
                witness(family, model, expected[0])
            continue
        if count:
            saved = packet['c_distance'][:count]
            np.testing.assert_array_equal(expected[0].ravel(), np.where(np.isfinite(saved), saved, -1))
        elif family == 'cylinder':
            assert expected[2].any() and (expected[1] == 1).any()
        actual, ids, launches = chip(model, data)
        errors['chip'] = check(actual, ids, expected, device=True)


@pytest.mark.parametrize('family', ['ridge', 'cylinder'])
def test_mutation_rejected(family, packets, monkeypatch):
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra

    packet = packets[family]
    mjm, source, model = scene(family, packet, np.float32)
    data = inputs(family, packet, model, 7)
    expected = mujoco_reference(mjm, source, data)
    if family == 'ridge':
        steps = sum(packet['heights'].shape)
        monkeypatch.setattr(_ray_extra, 'range', lambda *args: range(1) if args == (steps,) else range(*args),
                            raising=False)
    else:
        monkeypatch.setattr(_ray_extra._Math, 'moving', lambda work, value: work.const(value, 0.))
    actual, ids, _ = chip(model, data)
    with pytest.raises(AssertionError, match='hit mismatch'):
        check(actual, ids, expected, device=True)
    sweep_data = inputs(family, packet, model, 0)
    reference = mujoco_reference(mjm, source, sweep_data)
    actual, ids, launches = chip(model, sweep_data)
    block = np.s_[:, :WIDTH]
    assert (actual[block] > reference[0][block]).all()
    with pytest.raises(AssertionError, match='ray_dist'):
        check(actual[block], ids[block], tuple(value[block] for value in reference), device=True)
