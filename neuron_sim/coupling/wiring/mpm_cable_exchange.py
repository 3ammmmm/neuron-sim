"""Drag exchange between MPM particles and cable segments before each step of the joined mpm-cable link.

``edges`` (edge, 2) are flat cable node slots (cable * capacity + node) of the committed snapshot; ``sample_edge``
picks the edge of each sample and ``coordinate`` its point along that edge. The operator scatters the particles
of the MPM frame to its grid without forces, applies the sample impulses in order and gathers the particle
velocities back: those replace the MPM ``particle_velocity``, and the cable node impulses, divided by the model
timestep, join the nodal loads of the cable's bound frame for the coming step (the operator's own cable velocity
is not used). The cable inverse masses are those of the bound frame; fixed nodes and empty slots take no impulse.

An environment whose cable diverged (``_joined.diverged``), or that holds a non-finite position, velocity or mass
on a valid MPM particle (a row the MPM advance let diverge), does not exchange: the operator sees a finite
stand-in for the row with every cable node held, its particles keep their velocities and its cable takes no load,
as mpm_pbd_exchange holds such a row. The other environments exchange as usual; when every environment is such a
row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows


def entry(sim, device, *, edges, sample_edge, coordinate, coefficient, sample_valid=True):
    snapshot = _joined.committed(sim)
    edges, sample_edge = np.asarray(edges), np.asarray(sample_edge)
    _joined.check_slots('mpm_cable_exchange', snapshot, edges)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    frame = _joined.mpm_frame(sim, 'mpm_cable_exchange', 'particle_position', 'particle_mass', 'particle_velocity',
                              'particle_valid', 'grid_position')
    bad = bad | ~finite_rows(frame['particle_valid'], frame['particle_position'], frame['particle_velocity'],
                             frame['particle_mass'])
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    particles = _joined.stand_in({name: frame[name] for name in ('particle_position', 'particle_mass',
                                                                 'particle_velocity', 'particle_valid')}, bad)
    dtype = frame['particle_position'].dtype
    position = _joined.flat(fed['position']).astype(dtype)
    velocity = _joined.flat(fed['velocity']).astype(dtype)
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    held = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    inverse = np.where(held, 0, inverse).astype(dtype)
    samples = (len(position), len(sample_edge))
    coordinate = _joined.real(coordinate, samples, dtype)
    coefficient = _joined.real(coefficient, samples, dtype)
    valid = _joined.mask(sample_valid, samples)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['particle_velocity'].copy()
    impulse = np.zeros_like(position)
    for rows, origin, spacing in groups:
        result = ops.run('mpm_cable_exchange', particles['particle_position'][rows], particles['particle_mass'][rows],
                         particles['particle_velocity'][rows], particles['particle_valid'][rows], position[rows],
                         velocity[rows], inverse[rows], coordinate[rows], coefficient[rows], held[rows], valid[rows],
                         origin=origin, spacing=spacing, grid_shape=shape, edges=edges, sample_edge=sample_edge,
                         device=device)
        particle[rows] = _joined.output(result, 'particle_velocity')
        impulse[rows] = _joined.output(result, 'node_impulse')
    particle = _joined.keep(particle, frame['particle_velocity'], bad)
    sim.solver('mpm').write(particle_velocity=particle)
    force = np.where(held[..., None], 0, impulse / dtype.type(sim._model.opt.timestep))
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return {'particle_velocity': particle, 'node_impulse': impulse}
