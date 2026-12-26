"""Heat exchange between the MPM grid and FEM surface samples after each step of the joined mpm-fem link.

``faces`` (triangle, 3) are FEM nodes; ``face_index`` (sample,) or (env, sample) picks the triangle of each
sample (-1 for none) and ``barycentric`` its point. The temperatures are the MPM added field ``temperature`` and
the FEM ``temperature``, both taken from the state after the step and both written back. The particle stencil
is the trilinear stencil of the MPM grid at the positions after the step; the tent of each sample has the
half width ``spacing``, by default the grid spacing.

A valid MPM particle whose position, temperature or mass is not finite does not exchange and keeps its
temperature; the other particles of its environment exchange as usual. An environment whose FEM diverged (a
non-finite position or temperature on a node of a triangle that one of its samples picks) does not exchange: its
samples pick no triangle, the operator sees a finite stand-in for its FEM, and both the MPM and the FEM
temperatures of the row stay as the step left them. When every environment is such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live


def entry(sim, device, *, specific_heat, faces, face_index, barycentric, fem_capacity, conductance, spacing=None,
          fixed=False):
    frame = _joined.mpm_frame(sim, 'mpm_fem_heat_exchange', 'particle_position', 'particle_mass',
                              'particle_valid', 'grid_position', 'temperature')
    solid = sim.solver('fem').read('position', 'temperature')
    mass = frame['particle_mass']
    dtype = mass.dtype
    nenv = len(mass)
    face_index = np.array(np.broadcast_to(face_index, (nenv, np.shape(face_index)[-1])))
    barycentric = _joined.real(barycentric, (*face_index.shape, 3), dtype)
    rate = _joined.real(conductance, face_index.shape, dtype)
    heat = _joined.real(specific_heat, mass.shape, dtype)
    capacity = _joined.real(fem_capacity, solid['temperature'].shape, dtype)
    fixed = _joined.mask(fixed, solid['temperature'].shape)
    faces = np.asarray(faces)
    bad = diverged(solid['position'], solid['temperature'], faces, face_index)
    if bad.all():
        return None
    face_index[bad] = -1
    valid = frame['particle_valid']
    mpm_live = live(valid, frame['particle_position'], frame['temperature'], mass)
    out = valid & ~mpm_live
    position, temperature = clean(frame['particle_position'], out), clean(frame['temperature'], out)
    mass = clean(mass, out)
    solid_position = _joined.stand_in(solid['position'], bad).astype(dtype)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['temperature'].copy()
    nodes = _joined.stand_in(solid['temperature'], bad).astype(dtype)
    for rows, origin, grid_spacing in groups:
        node, weight, mask = _joined.mpm_stencil(position[rows], mpm_live[rows], origin, grid_spacing, shape)
        width = np.asarray(grid_spacing if spacing is None else spacing, dtype)
        result = ops.run('mpm_fem_heat_exchange', mass[rows], heat[rows], temperature[rows], mpm_live[rows], node,
                         weight, mask, frame['grid_position'][rows], faces, face_index[rows], barycentric[rows],
                         solid_position[rows], capacity[rows], nodes[rows], width, rate[rows],
                         dtype.type(sim._model.opt.timestep), fixed=fixed[rows], device=device)
        particle[rows] = _joined.output(result, 'particle_temperature')
        nodes[rows] = _joined.output(result, 'fem_temperature')
    particle = _joined.keep(np.where(out, frame['temperature'], particle), frame['temperature'], bad)
    nodes = _joined.keep(nodes, solid['temperature'], bad)
    sim.solver('mpm').write(temperature=particle)
    sim.solver('fem').write(temperature=nodes.astype(solid['temperature'].dtype))
    return {'particle_temperature': particle, 'fem_temperature': nodes}


def diverged(position, temperature, faces, face_index):
    """(env,) bool: the rows with a non-finite FEM ``position`` (env, node, 3) or ``temperature`` (env, node) on a
    node of a triangle of ``faces`` (triangle, 3) that their ``face_index`` (env, sample) picks."""
    position, temperature = np.asarray(position), np.asarray(temperature)
    finite = np.isfinite(position).all(axis=-1) & np.isfinite(temperature)
    bad = np.zeros(len(temperature), bool)
    for env in range(len(temperature)):
        picked = face_index[env][(face_index[env] >= 0) & (face_index[env] < len(faces))]
        bad[env] = not finite[env, faces[picked]].all()
    return bad
