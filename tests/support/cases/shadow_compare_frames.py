"""Device-free, one-step inputs and post-step SHADOW images."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.support.cases.shadow_step_reference import segment_labels, shadow_scene


@dataclass(frozen=True)
class ShadowFrame:
    """Images use model order (env, camera, row, column[, light or RGB]).

    light_id maps (left/red, right/blue) to slots, camera_id maps (center, offset).
    """

    frame: int
    inputs: dict[str, np.ndarray]
    light_id: np.ndarray
    camera_id: np.ndarray
    light_xpos: np.ndarray
    expected: dict[str, np.ndarray]


def scene(reverse=False):
    """Receiver and crossing sphere, with two independent light slides."""
    base = shadow_scene(reverse)
    spec = mujoco.MjSpec()
    spec.option.timestep = base.opt.timestep
    spec.option.gravity[:] = 0
    spec.option.disableflags = base.opt.disableflags
    world = spec.worldbody
    receiver = base.geom('receiver')
    world.add_geom(name='receiver', type=mujoco.mjtGeom.mjGEOM_BOX, pos=receiver.pos, size=receiver.size)
    sphere = base.geom('crossing')
    body = world.add_body(pos=base.body_pos[sphere.bodyid[0]])
    body.add_joint(name='sweep', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    body.add_geom(name='crossing', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=sphere.size)
    pitch = base.site('sample1').pos[1] - base.site('sample0').pos[1]
    for index in range(base.nlight):
        light = base.light(index)
        mount = world.add_body(mass=1, inertia=[1, 1, 1], explicitinertial=True)
        mount.add_joint(name=light.name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
        color = [1, 0, 0] if light.name == 'left' else [0, 0, 1]
        mount.add_light(name=light.name, type=mujoco.mjtLightType.mjLIGHT_POINT, pos=light.pos,
                        diffuse=color, specular=[0, 0, 0], ambient=[0, .125, 0])
    cameras = [('center', 0), ('offset', .5)]
    for name, offset in reversed(cameras) if reverse else cameras:
        world.add_camera(name=name, pos=[offset, 0, 1], xyaxes=[0, 1, 0, -1, 0, 0],
                         resolution=[base.nsite, 1], fovy=np.degrees(2 * np.arctan(pitch / 2)))
    return spec.compile()


def inputs(model, motion='static', nenv=1):
    """33 consecutive pre-step batches; swap exchanges the two world positions."""
    if nenv < 1:
        raise ValueError('nenv must be positive')
    speeds = {'static': (0, 0), 'moving': (.125, -.125), 'swap': (1, -1)}
    velocity = np.zeros((nenv, model.nv), np.float32)
    velocity[:, model.joint('sweep').dofadr] = 1.5
    for name, speed in zip(('left', 'right'), speeds[motion], strict=True):
        velocity[:, model.joint(name).dofadr] = speed
    start = np.zeros((nenv, model.nq), np.float32)
    start[:, model.joint('sweep').qposadr[0]] = (7 + 32 * (np.arange(nenv) % 7)) / 1024
    delta = velocity * np.float32(model.opt.timestep)
    for frame in range(33):
        yield frame, {'qpos': start + (frame - 1) * delta, 'qvel': velocity.copy()}


def reference(model, batch, frame):
    """Replay the supplied entrance, not a nominal pose inferred from the frame number."""
    state = mujoco.MjData(model)
    crossing = model.geom('crossing').id
    centers, lights = [], []
    for qpos, qvel in zip(batch['qpos'], batch['qvel'], strict=True):
        mujoco.mj_resetData(model, state)
        state.qpos[:] = qpos
        state.qvel[:] = qvel
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        centers.append(state.geom_xpos[crossing].copy())
        lights.append(state.light_xpos.copy())
    light_xpos = np.stack(lights)
    width = model.cam_resolution[0, 0]
    columns = np.arange(width) - (width - 1) / 2
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy) / 2)
    points = np.broadcast_to(state.cam_xpos[:, None, None], (model.ncam, 1, width, 3)).copy()
    points[..., 1] += pitch[:, None, None] * columns
    points[..., 2] = 0
    targets = light_xpos[:, None, None, None]
    spheres = np.stack(centers).reshape(-1, 1, 1, 1, 1, 1, 3)
    blockers, alternate = segment_labels(points[..., None, :], targets, spheres, model.geom_size[[crossing], 0],
                                         np.array([crossing]), np.float32)
    if np.any(blockers != alternate):
        raise ValueError(f'frame {frame}: ambiguous shadow boundary')
    visible = blockers == -1
    delta = targets - points[..., None, :]
    cosine = delta[..., 2] / np.linalg.norm(delta, axis=-1)
    owner = model.geom('receiver').id
    rgb = (cosine * visible @ model.light_diffuse + model.light_ambient.sum(axis=0)) * model.geom_rgba[owner, :3]
    expected = {
        'shadow_visibility': visible,
        'shadow_ray_geomid': blockers.astype(np.int32),
        'shadow_geomid': np.full(visible.shape[:-1], owner, np.int32),
        'shadow_position': np.broadcast_to(points, rgb.shape).astype(np.float32),
        'shadow_rgb': rgb.astype(np.float32),
    }
    return ShadowFrame(frame, batch, np.array([model.light(name).id for name in ('left', 'right')], np.int32),
                       np.array([model.camera(name).id for name in ('center', 'offset')], np.int32),
                       light_xpos.astype(np.float32), expected)
