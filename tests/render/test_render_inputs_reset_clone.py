"""The inputs of the render topic (texture coordinates, render state of the terms) under reset, clone and warmup.

They are per-environment batch fields: a plain ``sim.reset`` puts them back to their values at attach on
every device, ``sim.clone`` copies them with the rest of a row, and ``sim.warmup`` leaves them as they were.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, ShapeError, StateError
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_auto_exposure import METERING

SCENE = '''<mujoco>
  <option gravity="0 0 0" timestep=".125"><flag contact="disable"/></option>
  <asset>
    <texture name="wide" type="2d" builtin="checker" width="8" height="4" rgb1=".9 .2 .1" rgb2=".1 .3 .9"/>
    <material name="warm" texture="wide"/>
  </asset><worldbody>
    <camera pos="0 0 4" fovy="60" resolution="11 7"/>
    <body><joint type="slide" axis="1 0 0"/>
      <geom type="box" size="1.3 .8 .1" material="warm" rgba=".8 .5 .7 1"/></body>
  </worldbody></mujoco>'''

INPUTS = ('raster_uv', 'render_exposure', 'render_exposure_time')


def _uv(model, nenv, scale=1.0):
    width, height = model.cam_resolution[0]
    grid = np.stack(np.meshgrid(np.linspace(0, scale, width), np.linspace(0, scale, height)), -1)
    return np.broadcast_to(grid, (nenv, model.ncam, height, width, 2)).astype(np.float32).copy()


def _options(model, nenv):
    """Texture with auto-exposure; the term meters the depth and geom ids, so the chain publishes them."""
    return Options(texture=_uv(model, nenv), outputs=('raster_rgb', 'raster_depth', 'raster_geomid'),
                   terms=(ops.Use('auto_exposure', **METERING),), exposure=1.5)


def _sim(nenv=3):
    sim = Sim(SCENE, nenv=nenv, device='reference')
    sim.attach(_options(sim._model, nenv))
    sim.write(qvel=np.linspace(-1, 1, nenv, dtype=np.float32)[:, None])
    return sim


def test_render_inputs_are_fields_on_the_host():
    sim = _sim()
    assert set(INPUTS) <= set(sim.fields())
    values = sim.read(*INPUTS)
    equal(values['raster_uv'], _uv(sim._model, 3))
    equal(values['render_exposure'], np.full(values['render_exposure'].shape, 1.5, np.float32))
    equal(values['render_exposure_time'], np.full(3, -1, np.float32))


def test_plain_reset_restores_the_render_inputs_of_the_reset_rows():
    sim = _sim()
    attached = sim.read(*INPUTS)
    sim.step(2)
    written = _uv(sim._model, 3, scale=.5)
    sim.solver('render').write(raster_uv=written)
    stepped = sim.read(*INPUTS)
    assert (stepped['render_exposure_time'] != -1).all()

    sim.reset([1])
    after = sim.read(*INPUTS)
    for name in INPUTS:
        equal(after[name][1], attached[name][1])
        equal(after[name][[0, 2]], stepped[name][[0, 2]])
    equal(after['raster_uv'][0], written[0])


def test_write_refuses_a_wrong_texture_with_the_classes_of_sim_write():
    sim = _sim()
    attached = sim.read('raster_uv')['raster_uv']
    uv = _uv(sim._model, 3, scale=.5)
    with pytest.raises(InvalidTypeError, match='raster_uv'):
        sim.solver('render').write(raster_uv=uv.astype(np.float64))
    with pytest.raises(InvalidTypeError, match='raster_uv'):
        sim.solver('render').write(raster_uv=uv.tolist())
    with pytest.raises(ShapeError, match='raster_uv'):
        sim.solver('render').write(raster_uv=uv[:2])
    equal(sim.read('raster_uv')['raster_uv'], attached)


def test_clone_copies_the_render_inputs():
    sim = _sim()
    sim.step(2)
    texture = _uv(sim._model, 3)
    texture[0] *= .25
    sim.solver('render').write(raster_uv=texture)
    sim.reset([2])
    before = sim.read(*INPUTS)
    assert not np.array_equal(before['render_exposure_time'][0], before['render_exposure_time'][2])

    sim.clone([0], [2])
    after = sim.read(*INPUTS)
    for name in INPUTS:
        equal(after[name][2], before[name][0])
        equal(after[name][:2], before[name][:2])
    sim.step()
    images = sim.read('raster_rgb')['raster_rgb']
    equal(images[2], images[0])


def test_warmup_leaves_the_render_inputs_as_they_were():
    sim = _sim()
    sim.step()
    before = sim.read('qpos', 'qvel', 'time', *INPUTS)
    assert sim.warmup() is True
    after = sim.read('qpos', 'qvel', 'time', *INPUTS)
    for name, value in before.items():
        equal(after[name], value)


def test_warmup_refused_by_the_restore_does_not_step(monkeypatch):
    sim = _sim()
    sim.step()
    before = sim.read('qpos', 'qvel', 'time', *INPUTS)

    def refuse(state, **_):
        raise StateError('cannot restore')

    monkeypatch.setattr(sim, 'set_state', refuse)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert sim.warmup() is False
    assert any('cannot restore' in str(item.message) for item in caught)
    after = sim.read('qpos', 'qvel', 'time', *INPUTS)
    for name, value in before.items():
        equal(after[name], value)


@pytest.mark.chip
def test_reset_and_clone_agree_with_the_host_on_trainium():
    host, chip = _sim(), Sim(SCENE, nenv=3, device='trainium')
    chip.attach(_options(chip._model, 3))
    chip.write(qvel=np.linspace(-1, 1, 3, dtype=np.float32)[:, None])
    assert set(INPUTS) <= set(chip.fields())
    for sim in (host, chip):
        sim.step(2)
        sim.solver('render').write(raster_uv=_uv(sim._model, 3, scale=.5))
        sim.reset([1])
        sim.clone([1], [2])
    expected, actual = host.read(*INPUTS), chip.read(*INPUTS)
    equal(actual['raster_uv'], expected['raster_uv'])
    equal(actual['render_exposure_time'], expected['render_exposure_time'])
