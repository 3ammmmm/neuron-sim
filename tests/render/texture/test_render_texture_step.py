"""Independent four-tap interpolation over small, asymmetric RGB grids, then the kernel against the reference.

The kernel cases run changing frames through one model build and one scheduled trn2 program.
"""

from dataclasses import replace
from math import floor

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.render.texture.render_texture_step import static as ports
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.texture.render_texture_step import reference as render_texture_step
from neuron_sim.render.texture.render_texture_step import reference as numpy_ref
from neuron_sim.types import make_data_class
from tests.render.lighting.test_render_env_specular import compiled
from tests.support import compiled as compiled_support

Frame = make_data_class((*ports.BINDING.reads, 'raster_depth'))
WIDE = np.array([[[0, 0, 0], [17, 201, 85], [255, 128, 32]],
                 [[35, 255, 180], [64, 27, 8], [56, 3, 225]]], np.uint8)
TALL = np.array([[[200, 5, 101]], [[19, 62, 211]], [[123, 140, 6]]], np.uint8)
GRID_BY_GEOM = (TALL, None, WIDE, TALL, None)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene():
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <texture name="wide" type="2d" builtin="flat" width="3" height="2"/>
      <texture name="unused" type="2d" builtin="flat" width="2" height="2"/>
      <texture name="tall" type="2d" builtin="flat" width="1" height="3"/>
      <material name="plain"/><material name="first" texture="wide"/>
      <material name="shared" texture="tall"/></asset><worldbody>
      <camera pos="0 0 3" resolution="7 3"/><camera pos="1 0 3" resolution="7 3"/>
      <geom type="sphere" size=".5" material="shared" pos="-1 0 0"/>
      <geom type="sphere" size=".2" pos="0 5 0"/>
      <geom type="sphere" size=".5" material="first"/>
      <geom type="sphere" size=".5" material="shared" pos="1 0 0"/>
      <geom type="sphere" size=".2" material="plain" pos="0 -5 0"/>
    </worldbody></mujoco>''')
    source.tex_data[:] = np.concatenate((WIDE.ravel(), np.full(12, 253, np.uint8), TALL.ravel()))
    return source


def frame(dtype, count=7):
    shape = (count, 2, 3, 7)
    lane = np.arange(np.prod(shape)).reshape(shape)
    geom = np.array([2, 0, -1, 3, 1, 4, 2, 5, -2], np.int32)[lane % 9]
    rng = np.random.default_rng(907)
    uv = rng.uniform(-.2, 1.2, (*shape, 2)).astype(dtype)
    base = rng.uniform(.1, 2, (*shape, 3)).astype(dtype)
    return Frame(count, dtype, geom, uv, base, lane.astype(dtype))


def reference(data):
    expected = np.zeros(data.raster_rgb.shape, np.float64)
    for pixel in np.ndindex(data.raster_geomid.shape):
        geom = data.raster_geomid[pixel]
        if not 0 <= geom < len(GRID_BY_GEOM):
            continue
        grid = GRID_BY_GEOM[geom]
        expected[pixel] = data.raster_rgb[pixel]
        if grid is None or not np.isfinite(data.raster_uv[pixel]).all():
            continue
        height, width = grid.shape[:2]
        column, row = data.raster_uv[pixel].astype(float) * (width, height) - .5
        value = np.zeros(3)
        for vertical in (floor(row), floor(row) + 1):
            for horizontal in (floor(column), floor(column) + 1):
                weight = (1 - abs(row - vertical)) * (1 - abs(column - horizontal))
                texel = grid[min(max(vertical, 0), height - 1), min(max(horizontal, 0), width - 1)]
                value += weight * texel.astype(float)
        expected[pixel] *= value / 255
    return expected


def check(model, data):
    expected = reference(data)
    before = data.raster_rgb.copy()
    result = render_texture_step.run(model, data)
    for name in ('raster_geomid', 'raster_uv', 'raster_depth'):
        assert getattr(result, name) is getattr(data, name)
    np.testing.assert_array_equal(data.raster_rgb, before)
    assert result.raster_rgb.dtype == data.dtype
    error = np.abs(result.raster_rgb - expected) / (1 + np.abs(expected))
    ratio = error.max(initial=0) / (16 * np.finfo(data.dtype).eps)
    assert ratio <= 1
    return result.raster_rgb


def test_shared_ports():
    model = loader.put_model(scene())
    assert render_texture_step.BINDING is ports.BINDING
    assert ports.BINDING.reads == ('raster_geomid', 'raster_uv', 'raster_rgb')
    assert ports.BINDING.writes == ('raster_rgb',)
    assert [layout.field_shapes(field, model)[0] for field in ports.FIELDS] == [
        (2, 3, 7), (2, 3, 7, 2), (2, 3, 7, 3)]
    assert all(name in model.arrays for name in ports.MODEL_FIELDS)


def test_current_frame_and_shared_material(dtype):
    model = loader.put_model(scene()).cast(dtype)
    data = frame(dtype)
    check(model, data)
    check(model, data.replace(raster_geomid=np.roll(data.raster_geomid, 1, axis=-1)))


def test_raster_winners(dtype):
    source = scene()
    model = loader.put_model(source).cast(dtype)
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    image = raster.run(model, loader.put_data(source, [state], model, dtype))
    assert {-1, 0, 2, 3} <= set(np.unique(image.raster_geomid))
    check(model, Frame(1, dtype, image.raster_geomid, frame(dtype, 1).raster_uv,
                       image.raster_rgb, image.raster_depth))


def test_centres_clamp_and_black(dtype):
    data = frame(dtype, 1)
    data.raster_geomid.fill(2)
    data.raster_rgb.fill(1)
    data.raster_uv[:] = [(0, 0), (1, 1), (-2, 4), (3, -1), (.5, .25), (.5, .75), (.32, .45)]
    rgb = check(loader.put_model(scene()), data)
    corners = WIDE[[0, 1, 1, 0, 0, 1], [0, 2, 0, 2, 1, 1]]
    np.testing.assert_array_equal(rgb[0, 0, 0, :6], corners.astype(dtype) / 255)


def test_missing_and_nonfinite(dtype):
    data = frame(dtype, 1)
    data.raster_uv[..., 0] = [np.nan, np.inf, 0, -np.inf, 1, 0, np.nan]
    data.raster_uv[..., 6, :] = [.5, np.nan]
    data.raster_geomid[:] = [0, 2, -1, 3, 1, 4, 2]
    expected = data.raster_rgb.copy()
    expected[..., 2, :] = 0
    np.testing.assert_array_equal(check(loader.put_model(scene()), data), expected)


def test_empty_batch(dtype):
    check(loader.put_model(scene()), frame(dtype, 0))


def test_background_without_geoms(dtype):
    source = loader.compile_source('<mujoco><worldbody><camera resolution="7 3"/><camera resolution="7 3"/>'
                                   '</worldbody></mujoco>')
    data = frame(dtype, 1)
    data.raster_geomid.fill(-1)
    data.raster_rgb.fill(np.nan)
    np.testing.assert_array_equal(render_texture_step.run(loader.put_model(source), data).raster_rgb, 0)


def test_frame_contract(dtype):
    model = loader.put_model(scene())
    data = frame(dtype, 1)
    with pytest.raises(ValueError, match='axes'):
        render_texture_step.run(model, data.replace(raster_uv=data.raster_uv.swapaxes(2, 3)))
    with pytest.raises(TypeError, match='int32'):
        render_texture_step.run(model, data.replace(raster_geomid=data.raster_geomid.astype(dtype)))


def test_no_assets(dtype):
    source = loader.compile_source('<mujoco><worldbody><camera resolution="7 3"/><camera resolution="7 3"/>'
                                   '<geom size="1"/></worldbody></mujoco>')
    data = frame(dtype, 1)
    data.raster_geomid.fill(0)
    result = render_texture_step.run(loader.put_model(source), data)
    np.testing.assert_array_equal(result.raster_rgb, data.raster_rgb)


@pytest.mark.parametrize(('field', 'slot', 'value'), [
    ('geom_matid', 0, 3), ('mat_texid', (2, 1), 3), ('tex_nchannel', 0, 4),
    ('tex_adr', 2, -1), ('tex_adr', 2, 31), ('tex_width', 0, 0), ('tex_type', 2, 1),
])
def test_bad_resource(field, slot, value):
    model = loader.put_model(scene())
    invalid = model.arrays[field].copy()
    invalid[slot] = value
    broken = replace(model, arrays={**model.arrays, field: invalid})
    with pytest.raises(ValueError):
        render_texture_step.run(broken, frame(np.float32))


def kernel_frame(count, seed=908):
    shape = (count, 2, 3, 23)
    rng = np.random.default_rng(seed)
    geom = rng.integers(-2, 7, shape, np.int32)
    uv = rng.uniform(-.25, 1.25, (*shape, 2)).astype(np.float32)
    rgb = rng.uniform(.1, 2, (*shape, 3)).astype(np.float32)
    return Frame(count, np.float32, geom, uv, rgb, np.ones(shape, np.float32))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.render_texture_step import kernel

    source = scene()
    source.cam_resolution[:] = (23, 3)
    textured = loader.put_model(source).cast(np.float32)
    plain = loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <camera resolution="23 3"/><camera resolution="23 3"/><geom size="1"/>
        </worldbody></mujoco>''')).cast(np.float32)
    programs = {}

    def compare(data, *, group=1, empty=False):
        model = plain if empty else textured
        program = kernel.build(model, group)
        assert kernel.BINDING is numpy_ref.BINDING is ports.BINDING
        assert kernel.build(model, group) is program
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        expected = numpy_ref.run(model, data).raster_rgb
        if request.param == 'nki':
            result = program.simulate(data)
            assert result.raster_depth is data.raster_depth and result.raster_uv is data.raster_uv
            assert result.raster_geomid is data.raster_geomid
            actual = result.raster_rgb
        else:
            batches = []
            key = empty, group
            for inputs in program.batches(data):
                if key not in programs:
                    folder = tmp_path_factory.mktemp('texture_step')
                    output, programs[key] = compiled(program, inputs, folder)
                    counts = compiled_support.namespace()['instruction_counts'](folder)
                    assert counts.get('GATHER', 0) == program.instructions['GpSimd']
                else:
                    output, = programs[key](*inputs)
                batches.append(output.reshape(-1, *expected.shape[1:]))
            actual = np.concatenate(batches)[:data.nenv]
        assert actual.shape == expected.shape and actual.dtype == np.float32
        geom = data.raster_geomid
        hit = (geom >= 0) & (geom < model.ngeom)
        unchanged = hit & (empty | np.isin(geom, [1, 4]) | ~np.isfinite(data.raster_uv).all(-1))
        np.testing.assert_array_equal(actual[~hit], 0.)
        np.testing.assert_array_equal(actual[unchanged].view(np.uint32), data.raster_rgb[unchanged].view(np.uint32))
        reference = expected.astype(np.float64)
        ratio = np.abs(actual - reference) / (1 + np.abs(reference)) / (16 * np.finfo(np.float32).eps)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1
        return actual

    return compare


@pytest.mark.parametrize('count', [1, 7, 129])
def test_environment_selection(run, count):
    data = kernel_frame(count, count)
    data.raster_geomid[:, 0, 0, 0] = np.arange(count) % 5
    run(data)


@pytest.mark.parametrize('geom,uv,texel', [
    (2, (-4, -1), WIDE[0, 0]), (2, (1, 0), WIDE[0, -1]), (2, (0, 2), WIDE[-1, 0]),
    (2, (1, 1), WIDE[-1, -1]), (0, (.5, 0), TALL[0, 0]), (3, (.5, 1), TALL[-1, 0]),
])
def test_channels_and_edges(run, geom, uv, texel):
    data = kernel_frame(1)
    data.raster_geomid[:] = geom
    data.raster_uv[:] = uv
    data.raster_rgb[:] = (2, .5, 1)
    np.testing.assert_array_equal(run(data), data.raster_rgb * (texel.astype(np.float32) / 255))


def test_shared_and_switch(run):
    data = kernel_frame(7)
    data.raster_geomid[:] = 0
    first = run(data)
    data.raster_geomid[:] = 3
    np.testing.assert_array_equal(run(data), first)
    data.raster_geomid[:] = 2
    second = run(data)
    assert np.any(first != second)
    data.raster_uv[:] = (.5, .5)
    moved = run(data)
    assert np.any(moved != second)
    data.raster_rgb[:] *= 2
    np.testing.assert_array_equal(run(data), moved * 2)


def test_four_taps_across_block_boundary(run):
    data = kernel_frame(1)
    data.raster_geomid.reshape(-1)[127:129] = 2
    data.raster_uv.reshape(-1, 2)[127:129] = (.25, .5)
    data.raster_rgb.reshape(-1, 3)[127:129] = (1, 2, .5)
    actual = run(data).reshape(-1, 3)[127:129]
    grid = WIDE.astype(np.float64)
    color = (3 * grid[:, 0].sum(0) + grid[:, 1].sum(0)) / (8 * 255)
    expected = color * (1, 2, .5)
    assert np.all(np.abs(actual - expected) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    np.testing.assert_array_equal(actual[0], actual[1])


def test_last_pixel_of_second_batch(run):
    data = kernel_frame(129)
    data.raster_geomid[:, -1, -1, -1] = -1
    before = run(data)
    data.raster_geomid[-1, -1, -1, -1] = 3
    after = run(data)
    np.testing.assert_array_equal(before.reshape(-1, 3)[:-1], after.reshape(-1, 3)[:-1])
    assert np.all(after[-1, -1, -1, -1] > 0)


def test_invalid_ids_and_nonfinite_uv(run):
    data = kernel_frame(7)
    data.raster_geomid[..., :9] = [-2147483648, -1, 5, 2147483647, 1, 4, 0, 2, 3]
    data.raster_uv[..., 6:9, :] = [(np.nan, 0), (1, -np.inf), (np.inf, np.nan)]
    data.raster_rgb[..., :4, :] = np.nan
    run(data)


def test_no_resources(run):
    data = kernel_frame(7)
    data.raster_geomid[..., ::2] = 0
    run(data, empty=True)


def test_groups(run):
    run(kernel_frame(129, 267), group=2)
