"""Ordered texture cases. Only mocap positions cross the public write boundary."""

from functools import partial
from typing import NamedTuple

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_render import camera_rays
from neuron_sim.render.texture.render_texture_step.static import BINDING, RGB_ROLE
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.texture.render_texture_step import reference as render_texture_step
from neuron_sim.types import make_data_class

TextureInput = make_data_class(BINDING.reads)


class Frame(NamedTuple):
    scene_ids: np.ndarray
    local_id: np.ndarray
    raster_geomid: np.ndarray
    raster_depth: np.ndarray
    material: np.ndarray
    texture: np.ndarray
    raster_uv: np.ndarray
    base: np.ndarray
    sample: np.ndarray
    raster_rgb: np.ndarray


def _scene(swapped, seed):
    first, second = ('cool', 'warm') if swapped else ('warm', 'cool')
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <texture name="wide" type="2d" builtin="flat" width="7" height="4"/>
      <texture name="gap" type="2d" builtin="flat" width="3" height="2"/>
      <texture name="tall" type="2d" builtin="flat" width="5" height="6"/>
      <material name="cool" texture="tall"/><material name="warm" texture="wide"/>
    </asset><worldbody>
      <camera pos="0 0 4" fovy="60" resolution="27 19"/>
      <camera pos=".125 0 -4" quat="0 0 1 0" fovy="60" resolution="27 19"/>
      <body mocap="true"><geom type="box" size="1.32 .83 .1" material="{first}" rgba=".8 .5 .7 1"/></body>
      <body mocap="true"><geom type="box" size="1.05 1.18 .1" material="{second}" rgba=".4 .9 .6 1"/></body>
    </worldbody></mujoco>''')
    phase = np.random.default_rng(seed).integers(0, 16, size=3)
    for index in range(source.ntex):
        row, col = np.indices((source.tex_height[index], source.tex_width[index]))
        detail = (6 * col + 9 * row + 13 * row * col) % 64
        grid = np.stack((17 + 19 * col, 23 + 27 * row, 11 + 73 * index + detail), axis=-1)
        start = source.tex_adr[index]
        source.tex_data[start:start + grid.size] = (grid + phase).ravel()
    return source


def render(source, inputs):
    """Keep the intermediate images separate from the public Sim outputs."""
    model = loader.put_model(source)
    states = []
    for positions in inputs['mocap_pos']:
        state = mujoco.MjData(source)
        state.mocap_pos[:] = positions
        mujoco.mj_forward(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    image = raster.run(model, data)
    origins, rays = camera_rays(model, data.cam_xpos, data.cam_xmat)
    offset = data.geom_xpos[:, None] - origins[:, :, None]
    axis = data.cam_xmat[..., :, 2]
    distance = -np.einsum('ecgi,eci->ecg', offset, axis)
    scene_ids = distance.argsort(axis=-1).astype(np.int32)
    env, cam, row, col = pixels = np.nonzero(image.raster_geomid >= 0)
    local = np.full_like(image.raster_geomid, -1)
    local[pixels] = scene_ids.argsort(axis=-1)[env, cam, image.raster_geomid[pixels]]
    geom = np.full_like(local, -1)
    geom[pixels] = ids = scene_ids[env, cam, local[pixels]]
    material = np.full_like(local, -1)
    material[pixels] = model.geom_matid[ids]
    texture = np.full_like(local, -1)
    texture[pixels] = model.mat_texid[material[pixels], RGB_ROLE]

    direction = rays[env, cam, row, col]
    axial = -np.sum(direction * axis[env, cam], axis=-1)
    delta = direction * (image.raster_depth[pixels] / axial)[:, None] - offset[env, cam, ids]
    point = np.einsum('pi,pij->pj', delta, data.geom_xmat[env, ids])
    uv = np.zeros((*geom.shape, 2), np.float32)
    uv[pixels] = .5 + point[:, :2] / model.geom_size[ids, :2] * [.5, -.5]
    frame = TextureInput(data.nenv, data.dtype, geom, uv, image.raster_rgb)
    white = frame.replace(raster_rgb=np.ones_like(image.raster_rgb))
    sample = render_texture_step.run(model, white).raster_rgb
    rgb = render_texture_step.run(model, frame).raster_rgb
    return Frame(scene_ids, local, geom, image.raster_depth, material, texture, uv, image.raster_rgb, sample, rgb)


def _reference(source, inputs):
    frame = render(source, inputs)
    rules = {'raster_geomid': {'kind': 'exact'}, 'raster_depth': {'kind': 'float'}, 'raster_rgb': {'kind': 'float'}}
    return {name: getattr(frame, name) for name in rules}, rules


def cases(capability, seed):
    """Yield consecutive poses, including a binding-only transition at fixed pose."""
    sources = [_scene(swapped, seed) for swapped in (False, True)]
    for step, (left, right, height, swapped) in enumerate((
        (-.72, .51, .55, False), (-.24, .34, .55, False), (-.24, .34, -.55, False),
        (-.24, .34, -.55, True), (.53, -.41, -.55, True), (.53, -.41, .55, True),
    )):
        source = sources[swapped]
        positions = np.array([[left, .11, height], [right, -.18, -height]], np.float32)
        batch = np.repeat(positions[None], 3, axis=0)
        batch[:, :, 0] += np.array([0, -.19, .23], np.float32)[:, None]
        yield dict(name=f'texture-{step}', capability=capability, source=source, nenv=len(batch),
                   inputs={'mocap_pos': batch}, outputs=('raster_geomid', 'raster_depth', 'raster_rgb'),
                   segments=('raster', BINDING.segment), models={'raster': 'boxstack'},
                   reference=partial(_reference, source))
