"""Execute the expanded SSA edges, including the physical raster-to-light handoff.
"""

from dataclasses import fields
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.lighting.render_light_step import reference
from tests.support import compiled
from tests.render.lighting.test_render_light_step import _compile as compile_light
from tests.render.lighting.test_render_light_step import check

XML = '''<mujoco><worldbody>
  <camera pos="0 0 2" resolution="3 2"/>
  <camera pos=".5 0 3" resolution="3 2" xyaxes="0 1 0 -1 0 0" fovy="36"/>
  <geom type="plane" size="0 0 .1" rgba=".2 .5 .8 1"/>
  <geom type="plane" size=".4 .5 .1" pos="0 0 1" rgba=".75 .25 .125 1"/>
  <light type="directional" dir="0 0 -1" diffuse=".4 .3 .5" specular="0 0 0"/>
  <body pos="0 0 2.5"><joint type="slide" axis="1 0 0"/>
    <inertial mass="1" diaginertia="1 1 1" pos="0 0 0"/>
    <light type="point" attenuation="1 .25 .125" diffuse=".75 .5 .25" specular="0 0 0"/>
  </body>
</worldbody></mujoco>'''


def _compile(leaf, args, folder):
    from nki import _config

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    return first


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def scene(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
    from neuron_sim.render.lighting import render_light_resident
    from neuron_sim.render.lighting.render_light_step import kernel as render_light_step
    from tests.support.kernel_contract_checks import simulator_only

    source = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(source).cast(np.float32)
    plan = render_light_resident.build(model)
    program = _resident_plan.build(model, plan)
    surface, light = program.steps
    assert light.kernel is render_light_step.build(model)
    assert set(program.commits) == {'raster_depth', 'raster_normal', 'raster_geomid', 'raster_rgb'}
    assert not plan.inputs.keys() & program.commits.keys()
    assert light.inputs == {name: surface.outputs.get(name, name) for name in render_light_step.BINDING.reads}
    assert light.outputs['raster_rgb'] == program.commits['raster_rgb']
    replays = {}

    def launch(leaf, args):
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with simulator_only():
                return leaf.simulate_batch(*args)
        if leaf is surface.kernel:
            return _compile(leaf, args, tmp_path_factory.mktemp(leaf.segment))
        if leaf.segment not in replays:
            first, replays[leaf.segment] = compile_light(leaf, args, tmp_path_factory.mktemp(leaf.segment))
            return first
        return replays[leaf.segment](args)

    def run(data):
        parts = {name: [] for name in program.commits}
        for start in range(0, data.nenv, 128):
            env = np.arange(start, start + 128)
            env[env >= data.nenv] = 0
            buffers = {name: getattr(data, name)[env] for name in plan.inputs}
            for step in program.steps:
                leaf = step.kernel
                args = tuple(buffers[step.inputs[name]].reshape(shape)
                             for name, shape in zip(leaf.reads, leaf.shapes, strict=True))
                result = launch(leaf, args)
                outputs = result if isinstance(result, tuple) else (result,)
                for name, value in zip(leaf.writes, outputs, strict=True):
                    buffers[step.outputs[name]] = value
            for name, value in program.commits.items():
                parts[name].append(buffers[value].reshape(128, *program.specs[value].shape))
        return data.replace(**{name: np.concatenate(batch)[:data.nenv] for name, batch in parts.items()})

    return source, model, run


def _frame(source, model, states):
    batch = []
    for state in states:
        item = mujoco.MjData(source)
        item.qpos[0] = state
        mujoco.mj_forward(source, item)
        batch.append(item)
    return camlight.run(model, loader.put_data(source, batch, model, np.float32))


@pytest.mark.parametrize('case,count', [('cameras', 1), ('move', 7), ('attached', 9), ('multi', 3),
                                        ('background', 1), ('occlusion', 5), ('repeat', 2), ('tail', 131)])
def test_frame(scene, case, count):
    source, model, run = scene
    env = np.arange(count)
    moving = case in ('attached', 'tail')
    data = _frame(source, model, np.linspace(-1, 2, count) if moving else np.zeros(count))
    data.raster_geomid.fill(-1)
    data.raster_depth.fill(np.nan)
    data.raster_normal.fill(np.nan)
    data.raster_rgb.fill(np.nan)
    if case in ('move', 'tail'):
        data.cam_xpos[:, 0, 0] += (env % 7) * .125
        data.cam_xpos[:, 1, 2] += (env % 5) * .0625
    if case == 'multi':
        data.light_xdir[1, 0] *= -1
        data.light_xpos[2, 1, 0] += 3
    if case == 'background':
        data.cam_xmat[..., 1:] *= -1
    if case in ('occlusion', 'repeat'):
        data = run(data)
        if case == 'occlusion':
            data.geom_xpos[:, 1, 0] += 2
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if field.name not in ('dtype', 'nenv')}
    expected = reference.run(model, raster.run(model, data))
    actual = run(data)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value, strict=True, err_msg=name)
        if not name.startswith('raster_'):
            assert getattr(actual, name) is getattr(data, name)
    np.testing.assert_array_equal(actual.raster_geomid, expected.raster_geomid, strict=True)
    for name in ('raster_depth', 'raster_normal', 'raster_rgb'):
        check(getattr(actual, name), getattr(expected, name), np.float32)
    rgb = actual.raster_rgb
    if case == 'background':
        np.testing.assert_array_equal(actual.raster_geomid, -1)
        np.testing.assert_array_equal(rgb, 0)
    elif case == 'repeat':
        np.testing.assert_array_equal(rgb, data.raster_rgb)
        with pytest.raises(AssertionError):
            check(rgb * 2, expected.raster_rgb, np.float32)
    elif case == 'occlusion':
        assert np.any(data.raster_geomid != actual.raster_geomid)
        stale = reference.run(model, expected.replace(raster_geomid=data.raster_geomid))
        with pytest.raises(AssertionError):
            check(rgb, stale.raster_rgb, np.float32)
    elif case == 'cameras':
        with pytest.raises(AssertionError):
            check(rgb[:, ::-1], expected.raster_rgb, np.float32)
    elif case == 'multi':
        swapped = data.replace(light_xdir=data.light_xdir[:, ::-1], light_xpos=data.light_xpos[:, ::-1])
        with pytest.raises(AssertionError):
            check(rgb, reference.run(model, raster.run(model, swapped)).raster_rgb, np.float32)
    else:
        assert not np.array_equal(rgb[0], rgb[-1])
