"""Heat exchange between the MPM grid and cloth triangles after each step of the joined mpm-cloth link.

``face`` (triangle, 3) names cloth node slots (as the cloth state lays them out), each with one sample at
``barycentric`` (default the centroid). The temperatures are the MPM added field ``temperature`` and the
cloth's ``cloth_temperature``, both taken from the state after the step and both written back; the operator
forms the quadratic grid of the MPM frame from the particles. Cloth slots past the live count take capacity
zero, which disables the triangles that use them.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, face, specific_heat, cloth_capacity, conductance, face_active=True, barycentric=None):
    frame = _joined.mpm_frame(sim, 'mpm_cloth_heat', 'particle_position', 'particle_mass', 'particle_valid',
                              'grid_position', 'temperature')
    cloth = sim.solver('cloth').read('position', 'count')
    held = _joined.cloth_temperature(sim, 'mpm_cloth_heat')
    mass = frame['particle_mass']
    dtype = mass.dtype
    face = np.asarray(face)
    heat = _joined.real(specific_heat, mass.shape, dtype)
    capacity = np.where(_joined.cloth_present(cloth), _joined.real(cloth_capacity, held.shape, dtype), 0).astype(dtype)
    faces = (len(mass), len(face))
    active = _joined.mask(face_active, faces)
    rate = _joined.real(conductance, faces, dtype)
    extra = {} if barycentric is None else {'barycentric': np.asarray(barycentric, dtype)}
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    call = ops.entry('mpm_cloth_heat', 'mpm_cloth_heat', 'run')
    particle = frame['temperature'].copy()
    nodes = held.astype(dtype)
    for rows, origin, spacing in groups:
        result = call(frame['particle_position'][rows], mass[rows], heat[rows], frame['temperature'][rows],
                      frame['particle_valid'][rows], origin, spacing, shape, cloth['position'][rows].astype(dtype),
                      capacity[rows], held[rows].astype(dtype), face, active[rows], rate[rows],
                      dtype.type(sim._model.opt.timestep), device=device, **extra)
        particle[rows] = _joined.output(result, 'particle_temperature')
        nodes[rows] = _joined.output(result, 'cloth_temperature')
    sim.solver('mpm').write(temperature=particle)
    sim.solver('cloth').write(cloth_temperature=nodes.astype(held.dtype))
    return {'particle_temperature': particle, 'cloth_temperature': nodes}
