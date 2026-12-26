"""``sim.tool('mpm_frame_remesh', ...)``: merge, then split, particles of the attached MPM frame in world cells.

Merge requests ``(env, request)``: xyz ``cell`` of the world grid, ``material`` and the number of
``survivors``. Split requests ``(env, request)``: ``parent_id`` (a ``particle_id``), ``count``,
``fraction`` ``(env, request, child)`` and the physical xyz ``offset``. These are the arguments of
``mpm_frame_remesh``. ``frame`` is the grid frame the particles move with, ``(origin, quat wxyz,
velocity, angular velocity)``, shared or per environment; by default the static frame at the grid's
node ``(0, 0, 0)``. ``current`` is the frame of the zero-step transfer, ``frame`` by default.
``history_valid`` ``(env, particle)`` marks the histories that may be merged; every live particle by
default. The particle material is ``material_id`` when it is attached, else 0; ``species_fraction``,
when attached, is the operator's particle fraction.

The frame stores world fields, which ``mpm_moving_grid`` (at a zero time step) expresses in
``frame`` for the operator; the operator's world result replaces the frame of the environments it
commits (whole-batch write), with its ids and the per-particle fields carried as history. The other
environments are left as they were.

Returns the ``mpm_frame_remesh`` Result.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, mpm_joint_resample

__all__ = ['run']


def _frames(value, nenv, dtype):
    Frame = ops.reference('mpm_moving_grid', 'Frame')
    return Frame(*(np.ascontiguousarray(np.broadcast_to(np.asarray(item, dtype), (nenv, width)))
                   for item, width in zip(value, (3, 4, 3, 3), strict=True)))


def _remesh(particles, particle_id, particle_fraction, history_valid, frame, current, cell, material, survivors,
            parent_id, count, fraction, offset, *, grid_shape, origin, spacing):
    valid = particles.particle_valid
    if frame is None:
        frame = _frames((origin, (1, 0, 0, 0), (0, 0, 0), (0, 0, 0)), len(valid), particles.particle_mass.dtype)
        current = frame
    local = ops.reference('mpm_moving_grid')(
        particles.particle_position, particles.particle_mass, particles.particle_velocity, particles.affine,
        valid, frame, frame, spacing, grid_shape, 0)
    particles = particles._replace(
        particle_position=np.where(valid[..., None], local.local_position, particles.particle_position),
        particle_velocity=np.where(valid[..., None], local.relative_velocity, particles.particle_velocity),
        affine=np.where(valid[..., None, None], local.relative_affine, particles.affine))
    return ops.reference('mpm_frame_remesh')(
        particles, particle_id, particle_fraction, history_valid, frame, current, cell, material, survivors,
        parent_id, count, fraction, offset, spacing, grid_shape, origin)


def _static(particles, particle_id, particle_fraction, history_valid, *requests, grid_shape, origin, spacing):
    return _remesh(particles, particle_id, particle_fraction, history_valid, None, None, *requests,
                   grid_shape=grid_shape, origin=origin, spacing=spacing)


def run(sim, cell, material, survivors, parent_id, count, fraction, offset, frame=None, current=None,
        history_valid=None):
    if frame is None and current is not None:
        raise ValueError('mpm_frame_remesh: current is given without frame')
    state = _resample.frame(sim, 'mpm_frame_remesh')
    particle_fraction, names = mpm_joint_resample.species(state)
    particles = _resample.pack(state, names)
    dtype = particles.particle_mass.dtype
    nenv = len(particles.particle_mass)
    particle_id = state.fields['particle_id']
    if history_valid is None:
        history_valid = particles.particle_valid
    batch = [particles, particle_id, particle_fraction, np.asarray(history_valid, bool)]
    requests = [np.asarray(cell, np.int64), np.asarray(material, np.int64), np.asarray(survivors, np.int64),
                np.asarray(parent_id, particle_id.dtype), np.asarray(count, np.int64), np.asarray(fraction, dtype),
                np.asarray(offset, dtype)]
    if frame is None:
        call, batch = _static, batch + requests
    else:
        moving = _frames(frame, nenv, dtype)
        call, batch = _remesh, batch + [moving, moving if current is None else _frames(current, nenv, dtype)] + requests
    result = _resample.batched(state, call, batch, grid_shape=state.layout.dimensions.grid_shape)
    fields = _resample.unpack(state, result.world, names)
    fields['particle_id'] = result.particle_id
    if 'species_fraction' in state.added:
        fields['species_fraction'] = result.particle_fraction.reshape(state.fields['species_fraction'].shape)
    kept = ~result.committed
    fields = {name: np.where(kept.reshape(-1, *(1,) * (value.ndim - 1)), state.fields[name], value)
              for name, value in fields.items()}
    _resample.write(state, **fields)
    return result
