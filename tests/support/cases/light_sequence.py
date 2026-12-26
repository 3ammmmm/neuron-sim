"""Replayable lighting references, not a public Sim.step rendering extension.

Arrays start with (environment, frame). Camera fields then use MJCF camera
order, images continue with (row, column), and lights use model light order.
Depth is axial, normals are world-space, and both RGB snapshots are linear.
"""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.render.lighting.render_light_step.static import materials
from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.lighting.render_light_step import reference as render_light_step

SCENE = """<mujoco><worldbody>
  <camera name="wide" pos="-.35 .12 3.3" resolution="19 11" fovy="51"/>
  <light name="sun" type="directional" dir="-.3 .2 -1" diffuse=".8 .35 .2" specular="0 0 0"/>
  <geom type="box" pos="1.65 -.75 -.35" size="1.1 .72 .14" rgba=".2 .7 .4 1"/>
  <body pos="0 0 3">
    <joint type="slide" axis="1 0 0"/><joint axis="1 0 0"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    <camera name="rig" pos=".15 0 .1" resolution="19 11" fovy="39"/>
  </body>
  <body pos="0 0 1.7">
    <joint axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    <light name="arm" type="point" pos=".9 .35 .25" dir="0 0 -1" attenuation="1 .2 .1"
           diffuse=".25 .6 .9" specular="0 0 0"/>
  </body>
  <body pos="-.25 0 0">
    <joint axis="0 1 0"/>
    <geom type="box" size=".95 .68 .12" rgba=".9 .45 .25 1"/>
  </body>
</worldbody></mujoco>"""

STAGES = (kinematics, com_pos, camlight, raster, render_light_step)
SOURCES = {
    'qpos': 'trajectory.qpos', 'light_active': 'model.light_active',
    'cam_id': 'model camera index', 'cam_fovy': 'model.cam_fovy', 'cam_resolution': 'model.cam_resolution',
    'geom_xpos': 'kinematics.geom_xpos', 'geom_xmat': 'kinematics.geom_xmat',
    **{name: f'camlight.{name}' for name in camlight.BINDING.writes},
    **{name: f'raster.{name}' for name in ('raster_depth', 'raster_geomid', 'raster_normal')},
    'valid': 'raster_geomid >= 0 and raster_depth >= 0',
    'base_rgb': 'render_light_step.materials[raster_geomid]',
    'raster_base_rgb': 'raster.raster_rgb', 'raster_rgb': 'render_light_step.raster_rgb',
}


def trajectory(qpos):
    """Initial pose, rig only, arm only, receiver only, then isolated switches."""
    pose = qpos.copy()
    for joint_delta, switches in (
        ((0, 0, 0, 0), (True, True)), ((.42, -.09, 0, 0), (True, True)),
        ((0, 0, .85, 0), (True, True)), ((0, 0, 0, .56), (True, True)),
        ((0, 0, 0, 0), (True, False)), ((0, 0, 0, 0), (False, True)),
        ((0, 0, 0, 0), (False, False)),
    ):
        pose = pose + np.asarray(joint_delta, np.float32)
        yield pose, np.asarray(switches)


def frames(inputs):
    """Yield (model, pre-light Data, final Data) without consuming device results."""
    model = loader.put_model(loader.compile_source(SCENE)).cast(np.float32)
    data = loader.make_data(model, len(inputs['qpos']), np.float32)
    for pose, active in trajectory(inputs['qpos']):
        current = replace(model, arrays={**model.arrays, 'light_active': active})
        data = data.replace(qpos=pose)
        for stage in STAGES[:-1]:
            data = stage.run(current, data)
        image = data
        data = render_light_step.run(current, image)
        yield current, image, data


def reference(inputs):
    history = {name: [] for name in SOURCES}
    for model, image, final in frames(inputs):
        ids = image.raster_geomid
        values = dict(cam_id=np.arange(model.ncam, dtype=np.int32), cam_resolution=model.cam_resolution,
                      cam_fovy=model.cam_fovy, light_active=model.light_active)
        values = {name: np.broadcast_to(value, (image.nenv, *value.shape)) for name, value in values.items()}
        values.update(valid=(ids >= 0) & (image.raster_depth >= 0), base_rgb=materials(model)[0][ids],
                      raster_base_rgb=image.raster_rgb, raster_rgb=final.raster_rgb)
        for name in history:
            history[name].append(values[name] if name in values else getattr(image, name))
    outputs = {name: np.stack(series, axis=1) for name, series in history.items()}
    exact = ('qpos', 'cam_fovy', 'base_rgb')
    rules = {name: {'kind': 'exact' if value.dtype.kind != 'f' or name in exact else 'float'}
             for name, value in outputs.items()}
    return outputs, rules


def cases(capability, seed):
    rng = np.random.default_rng(seed)
    segments = tuple(stage.BINDING.segment for stage in STAGES)
    for nenv in (1, 7):
        qpos = rng.uniform(-.04, .04, (nenv, 4)).astype(np.float32) + np.array([-.2, .04, -.4, -.25], np.float32)
        yield dict(name=f'light_sequence_{nenv}', capability=capability, source=SCENE, nenv=nenv,
                   inputs={'qpos': qpos}, segments=segments, models=dict.fromkeys(segments[:-1], 'humanoid'),
                   outputs=tuple(SOURCES), sources=SOURCES.copy(), reference=reference)
