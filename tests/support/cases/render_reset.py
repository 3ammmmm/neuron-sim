"""Indexed restart schedule, public step inputs and same-time render reference."""

from dataclasses import dataclass

import mujoco
import numpy as np

DT = .125
XML = f'''
<mujoco>
  <option timestep="{DT}" gravity="0 0 0"><flag constraint="disable"/></option>
  <default><joint type="slide" axis="1 0 0"/><geom type="box" mass="1"/></default>
  <worldbody>
    <body name="upper" pos="-.5 .5 0">
      <joint name="red"/><geom name="brick" size=".31 .21 .0625" rgba=".9 .2 .1 1"/>
    </body>
    <body name="lower" pos=".5 -.5 0">
      <joint name="blue"/><geom name="tile" size=".23 .33 .0625" rgba=".1 .4 .8 1"/>
    </body>
    <body name="rig" pos="0 0 2.0625">
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <joint name="track"/>
      <camera name="front" resolution="20 16" fovy="90"/>
      <camera name="side" resolution="20 16" fovy="90" pos=".25 -.125 0" euler="0 0 90"/>
    </body>
  </worldbody>
  <actuator><motor joint="red"/><motor joint="blue"/><motor joint="track"/></actuator>
</mujoco>'''
POSE = ('xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')
STATE = ('qpos', 'qvel', 'time', 'ctrl')


@dataclass(frozen=True)
class Operation:
    """Reset, write controls, forward and capture, then advance one step."""

    reset_ids: np.ndarray
    reset: dict
    write_ids: np.ndarray
    ctrl: np.ndarray
    generation: np.ndarray
    frame: np.ndarray


def schedule(seed=0, nenv=129, ids=None, dtype=np.float32):
    rng = np.random.default_rng(seed)
    env = np.arange(nenv)
    if ids is None:
        ids = [index for index in (128, 2, 127, 0) if index < nenv]
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= nenv)))):
        raise ValueError('invalid reset ids')
    ids = ids.astype(np.intp)
    for tick in range(4):
        rows = env if tick == 0 else ids if tick == 2 else env[:0]
        write = ids if tick == 2 else env
        qpos = rng.integers(-8, 9, (nenv, 3)) / 64
        qvel = np.tile([2., -2., .5], (nenv, 1))
        if tick == 2:
            qpos += [-.375, .375, -.25]
            qvel *= -1
        reset = dict(qpos=qpos[rows].astype(dtype), qvel=qvel[rows].astype(dtype))
        ctrl = rng.choice([-2, -1, 1, 2], size=(nenv, 3)).astype(dtype)
        ctrl[:, 2] = 1 if tick % 2 == 0 else -1
        generation = (np.isin(env, ids) & (tick >= 2)).astype(np.int64)
        yield Operation(rows, reset, write, ctrl[write], generation, tick - 2 * generation)


def _snapshot(rows, names, dtype):
    result = {}
    for name in names:
        values = np.stack([getattr(row, name) for row in rows]).astype(dtype)
        result[name] = values.reshape(len(rows), -1, 3, 3) if name.endswith('xmat') else values
    return result


def check_reset(op, before, after):
    """Check the reset barrier before any control write or camera refresh."""
    assert set(STATE) <= before.keys() == after.keys()
    others = np.ones(len(op.frame), bool)
    others[op.reset_ids] = False
    for name in before:
        np.testing.assert_array_equal(after[name][others], before[name][others], strict=True,
                                      err_msg=f'neighbor {name}')
    for name in STATE:
        np.testing.assert_array_equal(after[name][op.reset_ids], op.reset.get(name, 0), err_msg=f'reset {name}')


def _load(model, inputs):
    rows = [mujoco.MjData(model) for _ in inputs['time']]
    for env, row in enumerate(rows):
        for name in STATE:
            setattr(row, name, inputs[name][env])
        mujoco.mj_forward(model, row)
    return rows


def step_reference(inputs):
    """Public Euler step keeps entry poses but advances generalized state."""
    model = mujoco.MjModel.from_xml_string(XML)
    rows = _load(model, inputs)
    dtype = inputs['qpos'].dtype
    result = _snapshot(rows, POSE, dtype)
    for row in rows:
        mujoco.mj_step(model, row)
    result.update(_snapshot(rows, STATE, dtype), flags=np.zeros(len(rows), np.int32))
    rules = {name: dict(kind='exact' if name in ('flags', 'ctrl', 'time') else 'float') for name in result}
    for name, rate in [('qpos', result['qvel']), ('qvel', inputs['ctrl'])]:
        rules[name] = dict(kind='sum', terms=[inputs[name], DT * rate], rounds=1)
    return result, rules


def cases(capability, seed):
    """Standalone public-step probes; joint replay must also consume schedule and check_capture."""
    model = mujoco.MjModel.from_xml_string(XML)
    rows = [mujoco.MjData(model) for _ in range(129)]
    for tick, op in enumerate(schedule(seed)):
        for slot, env in enumerate(op.reset_ids):
            mujoco.mj_resetData(model, rows[env])
            for name, values in op.reset.items():
                setattr(rows[env], name, values[slot])
        for env, ctrl in zip(op.write_ids, op.ctrl, strict=True):
            rows[env].ctrl[:] = ctrl
        yield dict(name=f'render_reset_{tick}', capability=capability, nenv=len(rows), source=XML,
                   inputs=_snapshot(rows, STATE, np.float32), outputs=(*POSE, *STATE, 'flags'),
                   segments=['kinematics', 'camlight', 'check_state'],
                   models=dict(kinematics='quadratic_frictionloss', camlight='humanoid'), reference=step_reference)
        for row in rows:
            mujoco.mj_step(model, row)


def _images(model, rows):
    width, height = model.cam_resolution[0]
    shape = (len(rows), model.ncam, height, width)
    owner = np.empty(shape, np.int32)
    rgb = np.zeros((*shape, 3))
    vertical, horizontal = np.indices((height, width)) + .5
    for cam in range(model.ncam):
        focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
        local = np.stack((horizontal - width / 2, height / 2 - vertical, np.full_like(vertical, -focal)), -1)
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
        for env, row in enumerate(rows):
            rotation = row.cam_xmat[cam].reshape(3, 3)
            rays = local @ rotation.T
            hits = owner[env, cam]
            normals = np.zeros_like(rays)
            mujoco.mj_multiRay(model, row, row.cam_xpos[cam], rays.ravel(), None, True, -1,
                               hits.ravel(), np.empty(hits.size), normals.ravel(), hits.size, np.inf)
            valid = hits >= 0
            shade = .3 + .7 * np.maximum(0, normals[valid] @ rotation[:, 2])
            rgb[env, cam, valid] = model.geom_rgba[hits[valid], :3] * shade[:, None]
    return owner, rgb


@dataclass(frozen=True)
class Capture:
    objects: tuple
    pose: dict
    cameras: dict
    raster_geomid: np.ndarray
    raster_rgb: np.ndarray


def reference(op, inputs):
    """Reconstruct the capture from the checked physical entry, not exported poses."""
    np.testing.assert_array_equal(inputs['time'], op.frame * DT, err_msg='physical time')
    model = mujoco.MjModel.from_xml_string(XML)
    rows = _load(model, inputs)
    objects = []
    for kind in ('body', 'geom', 'cam'):
        for index in range(getattr(model, 'n' + kind)):
            body = index if kind == 'body' else getattr(model, kind + '_bodyid')[index]
            objects.append((len(objects), kind, index, getattr(model, kind)(index).name, body, True))
    fields = _snapshot(rows, POSE, np.float64)
    pose = dict(frame=op.frame, generation=op.generation, time=op.frame * DT, updated=np.ones(len(rows), bool))
    for name in ('xpos', 'xmat'):
        pose[name] = np.concatenate([fields[prefix + name] for prefix in ('', 'geom_', 'cam_')], axis=1)
    env, cam = np.indices((len(rows), model.ncam))
    cameras = dict(env=env, cam=cam, **{key: pose[key][env] for key in ('frame', 'generation', 'time')})
    return Capture(tuple(objects), pose, cameras, *_images(model, rows))


def _images_dict(capture):
    return dict(raster_geomid=capture.raster_geomid, raster_rgb=capture.raster_rgb)


def check_capture(actual, expected, dtype=np.float32):
    assert actual.objects == expected.objects, 'object mapping'
    maximum = 0.
    for got, want in ((actual.pose, expected.pose), (actual.cameras, expected.cameras),
                      (_images_dict(actual), _images_dict(expected))):
        assert got.keys() == want.keys()
        for name, target in want.items():
            value = got[name]
            assert value.shape == target.shape and value.dtype.kind == target.dtype.kind, name
            assert value.dtype == (dtype if target.dtype.kind == 'f' else target.dtype), name
            if name not in ('xpos', 'xmat', 'raster_rgb'):
                np.testing.assert_array_equal(value, target, err_msg=name)
                continue
            bound = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-9
            ratio = np.max(abs(value - target) / ((1 + abs(target)) * bound))
            assert ratio <= 1, (name, ratio)
            maximum = max(maximum, ratio)
    np.testing.assert_array_equal(actual.raster_rgb[expected.raster_geomid < 0], 0, err_msg='background')
    return maximum
