"""Three quadratic PIC intervals: moving contacts, release, and re-entry."""

from types import SimpleNamespace

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports as ports
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.types import Data
from tests.support.cases.mpm_exchange_reference import _contact, _deposit, capture, check_interval

SHAPE = (8, 5, 5)
SOURCE = f'''<mujoco><custom>
    <numeric name="mpm_nparticle" data="3"/>
    <numeric name="mpm_grid_shape" data="{' '.join(map(str, SHAPE))}"/>
    <numeric name="mpm_nneighbor" data="27"/><numeric name="mpm_nplane" data="3"/>
    </custom><worldbody><body name="carrier"/></worldbody></mujoco>'''
BODY = ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega')
VERSIONS = ('grid_version', 'response_version', 'particle_version')
HISTORY = (*batch.STATE, *BODY, *VERSIONS)
OUTPUTS = (*HISTORY, 'grid_position', 'grid_mass', 'grid_momentum', 'free_velocity', 'grid_velocity',
           'wall_velocity', 'impulse', 'reaction', 'body_impulse', 'angular_impulse', 'particle_velocity_new')


def model():
    base = loader.put_model(mujoco.MjModel.from_xml_string(SOURCE))
    return step_extension.with_extensions(base, ports.build(base))


def _boundary(inputs, index):
    rows = np.arange(len(inputs['env_id']))[:, None]
    owners = (inputs['rigid_id'][:, None] == inputs['boundary_body_id'][..., None]).argmax(axis=2)
    quat = inputs['rigid_xquat'][rows, owners].astype(float)
    matrix = np.empty((*owners.shape, 3, 3))
    for rotation, orientation in zip(matrix.reshape(-1, 9), quat.reshape(-1, 4), strict=True):
        mujoco.mju_quat2Mat(rotation, orientation)
    arms = np.array([[1, .25, .5], [-1, .25, -.5], [2, .25, 1.5]])
    points = inputs['rigid_xpos'][rows, owners] + np.einsum('esij,sj->esi', matrix, arms)
    coords = np.array([[2, 2, 2], [3, 2, 2], [3, 2, 3]])
    coords[:, 0] += index // 2
    dtype = inputs['dt'].dtype
    return dict(inputs, point=points.astype(dtype), normal=matrix[..., 1].astype(dtype),
                boundary_node=np.broadcast_to(np.ravel_multi_index(coords.T, SHAPE), owners.shape).astype(np.int32),
                contact_version=inputs['particle_version'] + 1, enabled=np.full(owners.shape, index != 1))


def initial(nenv, seed=0, dtype=np.float32):
    base = model()
    data = launcher.bind_batch(base, Data(nenv, dtype))
    rows = np.arange(nenv, dtype=np.int32)
    data.env_id[:] = 501 + rows
    data.particle_id[:] = [31, 7, 45]
    data.dt[:] = .125
    data.grid_spacing[:] = 1
    data.grid_version[:] = data.response_version[:] = data.particle_version[:] = rows % 7
    data.particle_position[:] = [[2.125, 2.25, 2], [2.75, 2.25, 2.25], [1, 1, 1]]
    data.particle_velocity[:] = [[3.5, -1.5, .25], [4.25, -1, -.125], [7, 8, 9]]
    data.particle_mass[:] = [1, 2, 0]
    data.particle_mass[:, 0] += np.random.default_rng(seed).integers(1, 129, nenv) / 256
    data.particle_valid[:] = True
    data.deformation_gradient[:] = np.eye(3)
    data.deformation_gradient[:, 0, 0, 1] = .125
    data.affine[:, 1, 2, 0] = -.25
    data.plastic_ratio[:] = [1.25, .75, 1]
    data.volume_ratio[:] = [1, 1.125, .875]
    data.rigid_id[:] = [43, 17]
    data.rigid_xquat[..., 0] = 1
    data.rigid_xpos[:] = [[1, 1.75, 1.5], [4, 1.75, 2.5]]
    data.body_mass[:] = [8, 12]
    data.inertia[:] = np.array([32, 24])[:, None, None] * np.eye(3)
    data.body_velocity[:] = [[.5, .125, 0], [.25, -.0625, .125]]
    data.omega[:] = [[0, 0, .125], [0, 0, -.25]]
    data.boundary_id[:] = [70, 29, 13]
    data.boundary_body_id[:] = [43, 17, 43]
    data.distance[:] = .75
    data.friction[:] = [.125, .25, .0625]
    for name in (*BODY, 'rigid_id', 'body_mass', 'inertia'):
        values = getattr(data, name)
        values[1::2] = values[1::2, ::-1].copy()
    return _boundary({name: getattr(data, name) for name in ports.build(base).binding.reads}, 0)


def next_inputs(inputs, committed, index):
    """Carry only history from the actual preceding commit, never grid scratch."""
    if index not in (1, 2):
        raise ValueError('expected release (1) or re-entry (2)')
    return _boundary({name: (committed[name] if name in HISTORY else value).copy()
                      for name, value in inputs.items()}, index)


def _rotate(orientation, spin, dt):
    quat = orientation.astype(float)
    for env, body in np.ndindex(quat.shape[:2]):
        delta = np.array([1., 0., 0., 0.])
        mujoco.mju_quatIntegrate(delta, spin[env, body], dt[env])
        mujoco.mju_mulQuat(quat[env, body], delta, quat[env, body].copy())
    return quat


def reference(inputs):
    """One actual-entry replay for the two moving spherical-inertia bodies."""
    data = SimpleNamespace(**inputs)
    nodes, weights, mass, momentum = _deposit(data, SHAPE)
    free, corrected, wall, reaction, linear, angular = _contact(data, nodes, mass, momentum)
    step = data.dt[:, None, None].astype(float)
    velocity = data.body_velocity + linear / data.body_mass[..., None]
    spin = data.omega + angular / data.inertia[..., 0, :1]
    quat = _rotate(data.rigid_xquat, spin, data.dt)
    recovered = weights @ corrected
    active = data.particle_valid & (data.particle_mass > 0)
    result = dict(grid_position=nodes, grid_mass=mass, grid_momentum=momentum, free_velocity=free,
                  grid_velocity=corrected, wall_velocity=wall, impulse=mass[..., None] * (corrected - free),
                  reaction=reaction, body_impulse=linear, angular_impulse=angular, omega=spin,
                  body_velocity=velocity, rigid_xpos=data.rigid_xpos + step * velocity, rigid_xquat=quat,
                  particle_velocity_new=recovered, particle_position=data.particle_position + step * recovered,
                  particle_velocity=np.where(active[..., None], recovered, data.particle_velocity))
    outputs = {name: value.astype(data.dt.dtype) for name, value in result.items()}
    outputs.update({name: data.particle_version + 1 for name in VERSIONS})
    outputs.update({name: inputs[name].copy() for name in batch.STATE if name not in outputs})
    rules = {name: dict(kind='float' if name in result else 'exact') for name in outputs}
    return outputs, rules


def trajectory(inputs):
    """Record real exchange stages, including the pre-gather particle state."""
    base = model()
    previous = None
    for index in range(3):
        if previous is not None:
            committed = {name: getattr(previous.committed, name) for name in HISTORY}
            inputs = next_inputs(inputs, committed, index)
        data = launcher.bind_batch(base, Data(len(inputs['dt']), inputs['dt'].dtype), **inputs)
        start = 0. if previous is None else previous.stop
        previous = capture(base, data, data.env_id, data.particle_id, start, previous)
        yield previous


def check_frame(frame):
    for stage in (frame.grid, frame.response, frame.committed):
        for name in batch.STATE:
            if stage is frame.committed and name in ('particle_position', 'particle_velocity'):
                continue
            np.testing.assert_array_equal(getattr(stage, name), getattr(frame.entry, name), err_msg=name)
    for name in BODY:
        np.testing.assert_array_equal(getattr(frame.grid, name), getattr(frame.entry, name), err_msg=name)
    peak = check_interval(frame, SHAPE)
    expected = _rotate(frame.entry.rigid_xquat, frame.response.omega.astype(float), frame.entry.dt)
    error = abs(frame.response.rigid_xquat - expected)
    ratio = error / (16 * np.finfo(frame.entry.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), 'rigid_xquat'
    return np.maximum(peak, [error.max(), ratio.max()])


def cases(capability, seed):
    for count in (128, 129):
        yield dict(name=f'mpm_rigid_{count}', capability=capability, nenv=count, source=SOURCE,
                   segments=('mpm_rigid_step',), models={}, inputs=initial(count, seed), outputs=OUTPUTS,
                   reference=reference, next_inputs=next_inputs, nstep=3)
