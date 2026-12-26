"""Reconstruct world frames from four markers, independent of engine poses."""

from dataclasses import dataclass

import numpy as np

DT = 1 / 32
RESET_STEP = 3
KINDS = {'body': '', 'geom': 'geom_', 'cam': 'cam_'}
ROOTS = (
    '''<body name="cart" pos="-.5 .25 .5"><joint name="travel" type="slide" axis="1 0 0"/>
       <geom name="wheel" pos=".25 -.125 .5" axisangle="0 1 0 .5"/></body>''',
    '''<body name="stand" pos=".75 -.5 .25" axisangle="0 1 0 -.5">
       <geom name="foot" pos=".125 .25 -.25"/><camera name="fixed" pos="0 .5 1"/></body>''',
    '''<body name="hub" pos=".25 .5 1"><joint name="turn" axis="0 0 1"/>
       <geom name="rim" pos="-.25 .5 .125"/>
       <body name="arm" pos=".5 -.25 .125"><joint name="roll" axis="1 0 0"/>
       <inertial pos="0 0 0" mass="1" diaginertia=".25 .25 .25"/>
       <geom name="tip" pos=".125 .5 -.25" axisangle="0 1 0 -.75"/>
       <camera name="rider" pos="-.25 .125 .5" axisangle="0 1 0 .25"/></body></body>''',
)


def scene(reverse=False):
    roots = ROOTS[::-1] if reverse else ROOTS
    return f'''<mujoco><compiler angle="radian"/>
      <option timestep="{DT}" gravity="0 0 0"><flag constraint="disable"/></option>
      <default><geom size=".1" mass="1"/></default>
      <worldbody>{''.join(roots)}</worldbody></mujoco>'''


def initial_state(env_ids, generation):
    phase = np.asarray(env_ids)[:, None] / 256 + generation / 4
    return (phase + [.125, -.5, .25], phase * [.5, -.25, .125] + [.75, -1.25, 1.5])


def _rotate(points, axis, angle):
    angle = np.asarray(angle)[..., None, None]
    cosine = np.cos(angle)
    return (points * cosine + np.cross(axis, points) * np.sin(angle)
            + (points @ axis)[..., None] * np.asarray(axis) * (1 - cosine))


@dataclass(frozen=True)
class Reference:
    time: np.ndarray
    generation: np.ndarray
    poses: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]


def reference(step, env_ids, reset_ids):
    """Reset replaces the endpoint at RESET_STEP; rows follow logical env_ids.

    The arm's inertia is spherical about its pivot, so its spin and the
    orthogonal hub rotation have constant, uncoupled generalized speeds.
    """
    generation = (np.isin(env_ids, reset_ids) & (step >= RESET_STEP)).astype(int)
    time = (step - generation * RESET_STEP) * DT
    qpos, qvel = initial_state(env_ids, generation[:, None])
    travel, turn, roll = (qpos + time[:, None] * qvel).T
    local = np.broadcast_to(np.vstack((np.zeros(3), np.eye(3))), (len(env_ids), 4, 3))

    def world(body, points):
        if body == 'world':
            return points
        if body == 'cart':
            return points + [-.5, .25, .5] + travel[:, None, None] * [1, 0, 0]
        if body == 'stand':
            return _rotate(points, [0, 1, 0], -.5) + [.75, -.5, .25]
        if body == 'arm':
            points = _rotate(points, [1, 0, 0], roll) + [.5, -.25, .125]
        else:
            assert body == 'hub'
        return _rotate(points, [0, 0, 1], turn) + [.25, .5, 1]

    markers = {('body', name): world(name, local) for name in ('world', 'stand', 'cart', 'arm', 'hub')}
    for kind, name, body, offset, angle in (
        ('geom', 'wheel', 'cart', [.25, -.125, .5], .5),
        ('geom', 'foot', 'stand', [.125, .25, -.25], 0),
        ('geom', 'rim', 'hub', [-.25, .5, .125], 0),
        ('geom', 'tip', 'arm', [.125, .5, -.25], -.75),
        ('cam', 'fixed', 'stand', [0, .5, 1], 0),
        ('cam', 'rider', 'arm', [-.25, .125, .5], .25),
    ):
        markers[kind, name] = world(body, _rotate(local, [0, 1, 0], angle) + offset)
    poses = {key: (points[:, 0], (points[:, 1:] - points[:, :1]).swapaxes(1, 2))
             for key, points in markers.items()}
    return Reference(time, generation, poses)
