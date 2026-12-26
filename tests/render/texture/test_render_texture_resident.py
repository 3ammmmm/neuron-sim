"""Replay the camera-local SSA edges through NKI and trn2 compiler simulation.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.texture.render_texture_step import reference
from tests.render.lighting.test_render_env_specular import compiled
from tests.render.texture.test_render_texture_step import WIDE, Frame, scene


@pytest.fixture(scope='module')
def models():
    source = scene()
    pair = loader.put_model(source).cast(np.float32)
    source.cam_resolution[:] = (23, 3)
    wide = loader.put_model(source).cast(np.float32)
    plain = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <camera resolution="5 2"/><geom size="1"/></worldbody></mujoco>''')
    return pair, wide, loader.put_model(plain).cast(np.float32)


def inputs(model, count):
    width, height = model.cam_resolution[0]
    shape = (count, model.ncam, height, width)
    rng = np.random.default_rng(938 + count)
    return dict(winner=rng.integers(-1, model.ngeom, shape, np.int32), live=np.ones(shape, np.int32),
                local=rng.uniform(-.25, 1.25, (*shape, 2)).astype(np.float32),
                lit=rng.uniform(.1, 2, (*shape, 3)).astype(np.float32),
                materials=np.tile(model.geom_matid, (count, 1)), qvel=rng.normal(size=(count, 4)).astype(np.float32))


def camera(model, name='camera'):
    from neuron_sim.render.texture import render_texture_resident

    return render_texture_resident.stage(model, name, geomid='winner', valid='live', uv='local',
                                         base='lit', geom_matid='materials', output='color')


def expected(model, data):
    result = np.empty_like(data['lit'])
    ids = np.where(data['live'], data['winner'], -1)
    for table in np.unique(data['materials'], axis=0):
        mask = (data['materials'] == table).all(axis=1)
        current = replace(model, arrays={**model.arrays, 'geom_matid': table})
        frame = Frame(int(mask.sum()), np.float32, ids[mask], data['local'][mask], data['lit'][mask],
                      np.ones_like(ids[mask], np.float32))
        result[mask] = reference.run(current, frame).raster_rgb
    return result


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv

    programs = {}

    def launch(kernel, args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return kernel.simulate_batch(*args)
        if id(kernel) not in programs:
            folder = tmp_path_factory.mktemp(kernel.segment)
            first, programs[id(kernel)] = compiled(kernel, args, folder)
            return first
        result, = programs[id(kernel)](*args)
        return result

    return launch


def assert_color(actual, expected_rgb):
    target = expected_rgb.astype(np.float64)
    assert actual.dtype == np.float32 and actual.shape == target.shape
    ratio = abs(actual - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
    assert ratio.max() <= 1


@pytest.fixture
def check(execute):
    from neuron_sim.render.texture import render_texture_resident
    from neuron_sim.render.texture.render_texture_step import kernel as render_texture_step

    def compare(model, data):
        binding = camera(model)
        plan = binding.target
        assert plan is render_texture_resident.build(model)
        assert plan.steps[-1].target is render_texture_step.build(plan.steps[-1].model)
        assert binding.outputs == {'raster_rgb': 'color'} and set(plan.outputs) == {'raster_rgb'}
        saved = {key: value.copy() for key, value in data.items()}
        count = len(data['winner'])
        results = []
        for start in range(0, count, 128):
            rows = np.minimum(start + np.arange(128), count - 1)
            values = {port: data[name][rows] for port, name in binding.inputs.items()}
            for step in plan.steps:
                kernel = step.target
                args = tuple(values[step.inputs[key]].reshape(shape)
                             for key, shape in zip(kernel.reads, kernel.shapes, strict=True))
                result = execute(kernel, args)
                dest, = kernel.writes
                if dest == 'texture_row':
                    geom = data['winner'][rows]
                    mask = (data['live'][rows] != 0) & (geom >= 0) & (geom < model.ngeom)
                    expected_rows = np.full_like(geom, -1)
                    env = np.nonzero(mask)[0]
                    expected_rows[mask] = data['materials'][rows[env], geom[mask]] + 1
                    np.testing.assert_array_equal(result.reshape(geom.shape), expected_rows, strict=True)
                values[step.outputs[dest]] = result
            results.append(values[plan.outputs['raster_rgb']])
        actual = np.concatenate(results)[:count].reshape(data['lit'].shape)
        for key, value in saved.items():
            np.testing.assert_array_equal(data[key], value, strict=True)
        assert_color(actual, expected(model, data))
        return actual

    return compare


@pytest.mark.parametrize('count', [1, 7, 129])
def test_tail_and_environment_tables(check, models, count):
    model = models[1]
    data = inputs(model, count)
    data['winner'].reshape(count, -1)[:, 127:129] = 2
    data['materials'][:, 2] = np.arange(count) % 3
    data['winner'][-1, -1, -1, -1] = 0
    data['materials'][-1, 0] = 1
    check(model, data)


def test_dynamic_material_by_geom(check, models):
    model = models[0]
    data = inputs(model, 7)
    data['winner'][:] = [3, 2, 0, 2, 1, 3, 4]
    first = check(model, data)
    data['materials'][:, 3] = 1
    second = check(model, data)
    assert np.array_equal(np.any(first != second, axis=-1), data['winner'] == 3)
    data['materials'][:, 3] = -1
    bare = check(model, data)
    np.testing.assert_array_equal(bare[..., 0, :], data['lit'][..., 0, :])


def test_current_uv_and_camera_order(check, models):
    model = models[0]
    data = inputs(model, 1)
    data['winner'][:] = 2
    data['local'][:, 0] = 0
    data['local'][:, 1] = 1
    data['lit'][:] = (1, 2, .5)
    before = check(model, data)
    for slot in (0, -1):
        np.testing.assert_array_equal(before[0, slot, 0, 0],
                                      WIDE[slot, slot].astype(np.float32) / 255 * data['lit'][0, slot, 0, 0])
    data['local'][:] = data['local'][:, ::-1].copy()
    np.testing.assert_array_equal(check(model, data), before[:, ::-1])


def test_fresh_base_not_sampled_color(check, models):
    model = models[0]
    data = inputs(model, 7)
    data['winner'][:] = 0
    first = check(model, data)
    data['lit'] *= 2
    second = check(model, data)
    np.testing.assert_array_equal(second, first * 2)
    np.testing.assert_array_equal(check(model, data), second)


def test_invalid_and_untextured(check, models):
    model = models[0]
    data = inputs(model, 7)
    data['winner'][:] = [-2147483648, 5, 2147483647, 2, 1, 4, 0]
    data['live'][..., 3] = 0
    data['lit'][..., :4, :] = np.nan
    data['local'][..., 6, :] = (np.inf, np.nan)
    result = check(model, data)
    np.testing.assert_array_equal(result[..., :4, :], 0)
    np.testing.assert_array_equal(result[..., 4:, :], data['lit'][..., 4:, :])


def test_no_atlas(check, models):
    model = models[2]
    data = inputs(model, 7)
    result = check(model, data)
    np.testing.assert_array_equal(result, np.where(data['winner'][..., None] == 0, data['lit'], 0))


@pytest.mark.simulator
def test_moving_raster_winners(check, models):
    from neuron_sim.render.core.raster import kernel as raster

    model = models[0]
    source = scene()
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    physics = loader.put_data(source, [state], model, np.float32)
    data = inputs(model, 1)
    positions = physics.geom_xpos.copy()
    positions[:, 2, 0] += 4
    images = []
    for current in (physics, physics.replace(geom_xpos=positions)):
        image = raster.build(model).simulate(current)
        data.update(winner=image.raster_geomid, lit=image.raster_rgb, live=(image.raster_depth > 0).astype(np.int32),
                    qpos=current.qpos, qvel=current.qvel, geom_xpos=current.geom_xpos)
        images.append(check(model, data))
    assert np.any(images[0] != images[1])


@pytest.mark.simulator
def test_nested_camera_batches(execute, models):
    from neuron_sim.runtime import resident_plan as _resident_plan

    stages, values, targets = [], {}, {}
    for index, model in enumerate(models[:2]):
        binding = camera(model, f'camera_{index}')
        data = inputs(model, 1)
        prefix = f'batch_{index}_'
        incoming = {key: prefix + name for key, name in binding.inputs.items()}
        specs = binding.target.inputs
        for port, name in incoming.items():
            values[name] = specs[port]
        color = prefix + 'result'
        targets[color] = expected(model, data)
        values[color] = specs['raster_rgb']
        stages.append(_source(prefix, incoming, specs, data, binding.inputs))
        stages.append(replace(binding, inputs=incoming, outputs={'raster_rgb': color}))
    root = _resident_plan.Plan({}, values, tuple(stages), {'raster_rgb': 'batch_0_result'})
    program = _resident_plan.build(models[0], root)
    assert program.commits == {'raster_rgb': 'batch_0_result'}
    storage = {}
    for leaf in program.steps:
        kernel = leaf.kernel
        if not leaf.inputs:
            outputs = kernel.simulate_batch()
        else:
            args = tuple(storage[leaf.inputs[key]].reshape(shape)
                         for key, shape in zip(kernel.reads, kernel.shapes, strict=True))
            outputs = (execute(kernel, args),)
        for key, result in zip(kernel.writes, outputs, strict=True):
            storage[leaf.outputs[key]] = result
    for name, target in targets.items():
        actual = storage[name][:1].reshape(target.shape)
        assert_color(actual, target)
    for index in range(2):
        lookup, sample = program.steps[index * 3 + 1:index * 3 + 3]
        assert lookup.outputs['texture_row'] == sample.inputs['raster_geomid'] == f'camera_{index}/row'
        assert sample.inputs['raster_uv'] == f'batch_{index}_local'
        assert sample.inputs['raster_rgb'] == f'batch_{index}_lit'
        assert sample.outputs['raster_rgb'] == f'batch_{index}_result'


def _source(prefix, incoming, specs, data, ports):
    """Test-only producer for child-plan expansion; private ports cannot be root fields."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan

    constants = tuple(np.repeat(data[ports[key]], 128, axis=0).reshape(128, -1) for key in incoming)
    dtypes = tuple(nl.int32 if value.dtype == np.int32 else nl.float32 for value in constants)

    @nki.jit
    def produce():
        outputs = []
        for index in range(len(constants)):
            value = constants[index]
            tile = nl.ndarray(value.shape, dtypes[index], buffer=nl.sbuf)
            dest = nl.ndarray(value.shape, dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=nl.shared_constant(value))
            nisa.dma_copy(dst=dest, src=tile)
            outputs.append(dest)
        return tuple(outputs)

    peak = sum(value.nbytes for value in constants) // 128
    kernel = _conv.Kernel(prefix, (), tuple(incoming.values()), 1, {'DMA': 2 * len(constants)}, peak, produce, ())
    return _resident_plan.Stage(prefix, kernel, {}, {name: name for name in kernel.writes},
                                auxiliary={name: specs[key] for key, name in incoming.items()})
