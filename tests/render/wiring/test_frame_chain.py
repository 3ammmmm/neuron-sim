"""The render chain the frame terms extend keeps the inputs and checks of the chain Options picked."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.texture import step_texture
from neuron_sim.render.wiring import frame
from neuron_sim.runtime import loader

SCENE = '''<mujoco>
  <option gravity="0 0 0" timestep=".125"><flag contact="disable"/></option>
  <asset>
    <texture name="wide" type="2d" builtin="checker" width="8" height="4" rgb1=".9 .2 .1" rgb2=".1 .3 .9"/>
    <texture name="tall" type="2d" builtin="checker" width="4" height="8" rgb1=".2 .8 .3" rgb2=".7 .7 .1"/>
    <material name="warm" texture="wide"/><material name="cool" texture="tall"/>
  </asset><worldbody>
    <camera pos="0 0 4" fovy="60" resolution="11 7"/>
    <body mocap="true"><geom type="box" size="1.3 .8 .1" material="warm" rgba=".8 .5 .7 1"/></body>
    <body mocap="true" pos=".4 .2 .5"><geom type="box" size=".6 .5 .1" material="cool" rgba=".4 .9 .6 1"/></body>
    <body><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
  </worldbody></mujoco>'''


def _model():
    return loader.put_model(mujoco.MjModel.from_xml_string(SCENE)).cast(np.float32)


def _uv(model, nenv):
    width, height = model.cam_resolution[0]
    grid = np.stack(np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height)), -1)
    return np.broadcast_to(grid, (nenv, model.ncam, height, width, 2)).astype(np.float32).copy()


def test_terms_keep_the_dynamic_texture_inputs():
    model = _model()
    selected = step_texture.resident_chain()
    chained = frame.chain(selected, ('display_transform',))
    names = [spec.name for spec in chained.inputs]
    assert names[:len(selected.inputs)] == [spec.name for spec in selected.inputs]
    assert {'raster_uv', 'geom_matid', 'render_display', 'render_exposure'} <= set(names)
    assert chained.groups == selected.groups and chained.outputs == selected.outputs
    chained.validate(model)


def test_terms_keep_the_dynamic_texture_checks():
    model = _model()
    selected = step_texture.resident_chain()
    broken = frame.chain(type(selected)(selected.bindings, selected.outputs, ()), ('depth_fog',))
    with pytest.raises(ValueError, match='dynamic texture'):
        broken.validate(model)


def test_terms_on_the_plain_texture_chain_are_unchanged():
    model = _model()
    chained = frame.chain(step_texture.CHAIN, ('depth_fog',))
    assert [spec.name for spec in chained.inputs] == ['raster_uv', 'render_rgb', 'render_depth', 'render_geomid']
    chained.validate(model)


@pytest.mark.chip
def test_display_transform_with_materials_on_trainium():
    from neuron_sim.sim import Sim

    nenv = 2
    sim = Sim(SCENE, nenv=nenv, device='trainium')
    materials = np.tile(np.asarray(sim._model.geom_matid, np.int32), (nenv, 1))
    materials[1] = materials[1, ::-1]
    sim.attach(Options(texture=_uv(sim._model, nenv), materials=materials, terms=('display_transform',),
                       exposure=1.5))
    sim.step()
    images = sim.read('raster_rgb', 'raster_geomid')
    exposure = np.full(images['raster_geomid'].shape[:2], 1.5, np.float32)
    expected = ops.reference('display_transform')(images['raster_rgb'], exposure, images['raster_geomid'] >= 0)
    actual = sim.solver('render').read('render_display')['render_display']
    # The kernel encodes sRGB with other float32 math than the reference: alpha matches exactly, the colour to
    # the relative bound of the kernel's own parity test (tests/render/texture/test_display_transform.py).
    assert actual.shape == (*expected.encoded.shape[:-1], 4)
    equal(actual[..., 3], expected.alpha)
    reference = expected.encoded.astype(np.float64)
    assert np.isfinite(actual[..., :3]).all()
    error = np.abs(actual[..., :3] - reference) / (1 + np.abs(reference))
    assert error.max() <= 16 * np.finfo(np.float32).eps
