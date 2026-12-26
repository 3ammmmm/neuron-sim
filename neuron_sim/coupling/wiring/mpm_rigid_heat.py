"""Heat exchange between MPM particles and rigid body samples after each step of the mpm-rigid link.

Environments that share a grid origin and spacing are exchanged together. In the simulator the kernel takes
specific heat per material: every particle is given its own material slot.
"""

from math import prod

import numpy as np

from neuron_sim import ops


def _reference(grid_shape, origin, spacing, dt, arrays):
    return ops.run('mpm_rigid_heat', arrays['position'], arrays['mass'], arrays['specific_heat'],
                   arrays['temperature'], arrays['valid'], origin, spacing, grid_shape, dt,
                   xpos=arrays['xpos'], xquat=arrays['xquat'], body_capacity=arrays['body_capacity'],
                   body_temperature=arrays['body_temperature'], body_id=arrays['body_id'],
                   local_point=arrays['local_point'], conductance=arrays['conductance'], device='reference')


def _simulate(grid_shape, origin, spacing, dt, arrays):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import BINDING, Grid, HeatData
    from neuron_sim.runtime import conv as _conv

    count, particles = arrays['mass'].shape
    bodies, samples, nodes = arrays['body_temperature'].shape[1], arrays['body_id'].shape[1], prod(grid_shape)
    model = Grid(particles, particles, bodies, samples, tuple(map(int, grid_shape)),
                 origin=tuple(map(float, origin)), spacing=tuple(map(float, spacing)))
    values = dict(arrays, material_id=np.broadcast_to(np.arange(particles, dtype=np.int32), (count, particles)).copy(),
                  dt=np.full(count, dt, np.float32), body_id=arrays['body_id'].astype(np.int32),
                  enabled=np.ones((count, samples), bool), fixed=np.zeros((count, bodies), bool),
                  grid_valid=np.ones((count, nodes), bool))
    for name in BINDING.writes[:6]:
        values[name] = np.zeros((count, nodes), np.float32)
    data = HeatData(count, np.float32, **values, particle_heat=np.zeros((count, particles), np.float32),
                    particle_temperature=np.zeros((count, particles), np.float32),
                    body_heat=np.zeros((count, bodies), np.float32), bad=np.zeros(count, bool))
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return result


def entry(position, mass, valid, temperature, origin, spacing, xpos, xquat, body_temperature, sim, device, *,
          specific_heat, body_capacity, body_id, local_point, conductance):
    from neuron_sim.mpm.core.mpm_batch_state import static as batch

    dtype = mass.dtype
    count, samples = len(mass), np.shape(body_id)[-1]
    grid_shape = batch.dimensions(sim._model).grid_shape
    dt = dtype.type(sim._model.opt.timestep)
    arrays = dict(position=position, mass=mass, valid=valid, temperature=temperature, xpos=xpos, xquat=xquat,
                  body_temperature=body_temperature,
                  specific_heat=np.broadcast_to(np.asarray(specific_heat, dtype), mass.shape),
                  body_capacity=np.broadcast_to(np.asarray(body_capacity, dtype), body_temperature.shape),
                  body_id=np.broadcast_to(np.asarray(body_id), (count, samples)),
                  local_point=np.broadcast_to(np.asarray(local_point, dtype), (count, samples, 3)),
                  conductance=np.broadcast_to(np.asarray(conductance, dtype), (count, samples)))
    call = _reference if device == 'reference' else _simulate
    particle, body = temperature.copy(), body_temperature.copy()
    _, group = np.unique(np.concatenate((origin, spacing), axis=1), axis=0, return_inverse=True)
    group = group.reshape(-1)
    for index in range(group.max(initial=-1) + 1):
        rows = np.flatnonzero(group == index)
        result = call(grid_shape, origin[rows[0]], spacing[rows[0]], dt,
                      {name: np.ascontiguousarray(value[rows]) for name, value in arrays.items()})
        particle[rows] = result.particle_temperature
        body[rows] = result.body_temperature
    return {'temperature_mpm': particle, 'temperature_body': body}
