"""Impulse exchange between MPM particles and cloth faces before each step of the joined mpm-cloth link.

``face`` (triangle, 3) names cloth node slots (as the cloth state lays them out), ``sample_face`` the triangle of
each sample and ``barycentric`` its point. The operator scatters the particles of the MPM frame to its quadratic
grid, applies the sample impulses in order and gathers the particle velocities back: those replace the MPM
``particle_velocity``, and the cloth node impulses, divided by the model timestep, join the cloth's
``cloth_applied_force`` for the coming step (the operator's own cloth velocity is not used). Fixed cloth nodes,
slots past the live count and massless nodes take no impulse.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, face, sample_face, barycentric, friction, normal_limit=np.inf):
    frame = _joined.mpm_frame(sim, 'mpm_cloth_exchange', 'particle_position', 'particle_mass', 'particle_velocity',
                              'particle_valid', 'grid_position')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'mpm_cloth_exchange')
    dtype = frame['particle_position'].dtype
    face, sample_face = np.asarray(face), np.asarray(sample_face)
    fixed = cloth['fixed'] | ~_joined.cloth_present(cloth) | (cloth['mass'] <= 0)
    mass = np.where(fixed, 0, cloth['mass']).astype(dtype)
    samples = (len(mass), len(sample_face))
    friction = _joined.real(friction, samples, dtype)
    limit = _joined.real(normal_limit, samples, dtype)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['particle_velocity'].copy()
    impulse = np.zeros_like(cloth['velocity'], dtype)
    for rows, origin, spacing in groups:
        result = ops.run('mpm_cloth_exchange', frame['particle_position'][rows], frame['particle_mass'][rows],
                         frame['particle_velocity'][rows], frame['particle_valid'][rows], origin, spacing, shape,
                         cloth['position'][rows].astype(dtype), cloth['velocity'][rows].astype(dtype), mass[rows],
                         fixed[rows], face, sample_face, np.asarray(barycentric, dtype), friction[rows], limit[rows],
                         device=device)
        particle[rows] = _joined.output(result, 'particle_velocity')
        impulse[rows] = _joined.output(result, 'node_impulse')
    sim.solver('mpm').write(particle_velocity=particle)
    force = np.where(fixed[..., None], 0, impulse / dtype.type(sim._model.opt.timestep))
    sim.solver('cloth').write(cloth_applied_force=applied + force.astype(applied.dtype))
    return {'particle_velocity': particle, 'node_impulse': impulse}
