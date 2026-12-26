"""Independent camera-by-camera MuJoCo rays at the step's forward poses."""

from functools import partial

import mujoco
import numpy as np

from neuron_sim.render.core.batch_camera import host as batch_camera

IMAGES = batch_camera.CHAIN.outputs


def scene(terrain):
    asset = ('<hfield name="slope" nrow="2" ncol="2" size="2 2 1 .1" elevation="0 1 0 1"/>'
             if terrain else '')
    hill = '<geom type="hfield" hfield="slope" rgba=".2 .7 .3 1"/>' if terrain else ''
    return f'''<mujoco><option timestep=".25" gravity="0 0 0"><flag contact="disable"/></option>
    <asset>{asset}</asset><worldbody>
    <camera pos="-.25 .0625 3" resolution="10 8" fovy="52"/>
    <camera pos=".375 -.125 3.25" resolution="10 8" fovy="58" xyaxes="0 1 0 -1 0 0"/>
    <geom type="plane" pos="0 0 -.25" size="0 0 .1" rgba=".25 .35 .8 1"/>{hill}
    <body pos="0 0 .375"><joint type="slide" axis="1 0 0"/>
    <geom type="box" size=".45 .52 .15" rgba=".9 .25 .1 1" mass="1"/></body>
    </worldbody></mujoco>'''


def reference(entry, *, source):
    model = mujoco.MjModel.from_xml_string(source)
    data = mujoco.MjData(model)
    width, height = model.cam_resolution[0]
    shape = (len(entry['qpos']), model.ncam, height, width)
    depth = np.empty(shape, np.float32)
    ids = np.empty(shape, np.int32)
    normal = np.zeros((*shape, 3), np.float32)
    for env, position in enumerate(entry['qpos']):
        data.qpos[:] = position
        mujoco.mj_forward(model, data)
        for camera in range(model.ncam):
            rotation = data.cam_xmat[camera].reshape(3, 3)
            pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[camera]) / 2) / height
            for row, col in np.ndindex(height, width):
                pixel = env, camera, row, col
                ray = rotation @ [(col + .5 - width / 2) * pitch, (height / 2 - row - .5) * pitch, -1]
                face = np.zeros(3)
                geom = np.empty(1, np.int32)
                depth[pixel] = mujoco.mj_ray(model, data, data.cam_xpos[camera], ray, None, True, -1, geom, face)
                ids[pixel] = geom[0]
                if geom[0] >= 0:
                    normal[pixel] = face
    shade = .3 + .7 * np.maximum(normal[..., 2:], 0)
    rgb = np.where(ids[..., None] >= 0, model.geom_rgba[ids, :3] * shade, 0)
    expected = dict(raster_depth=depth, raster_geomid=ids, raster_normal=normal, raster_rgb=rgb,
                    qpos=entry['qpos'] + model.opt.timestep * entry['qvel'], time=entry['time'] + model.opt.timestep)
    return expected, {name: dict(kind='exact' if name == 'raster_geomid' else 'float') for name in expected}


def cases(capability, seed):
    if capability != 'batch_camera':
        raise ValueError('expected batch_camera')
    position = np.random.default_rng(seed).permutation(63).astype(np.float32)[:, None] / 64 - .875
    for terrain in (False, True):
        source = scene(terrain)
        yield dict(name='slope' if terrain else 'plane', capability=capability, source=source, nenv=len(position),
                   extensions=(batch_camera.CHAIN,), segments=[batch_camera.BINDING.segment], models={},
                   inputs=dict(qpos=position, qvel=np.full_like(position, 1.25),
                               time=np.zeros(len(position), np.float32)),
                   frames=[{}, {}, {}], outputs=[*IMAGES, 'qpos', 'time'], reference=partial(reference, source=source))
