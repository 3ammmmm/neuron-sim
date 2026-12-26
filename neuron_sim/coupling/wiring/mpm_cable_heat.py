"""Heat exchange between MPM particles and cable arcs after each step of the joined mpm-cable link.

``edges`` (edge, 2) are flat cable node slots (cable * capacity + node) of the committed snapshot; ``sample_edge``
picks the edge of each sample and ``coordinate`` its point along that edge. The temperatures are the MPM added
field ``temperature`` and the cable's ``cable_node_temperature``, both taken from the state after the step and
both written back. The particle and sample stencils are the trilinear stencils of the MPM grid at the positions
after the step; slots without a cable node take capacity zero, which disables their contacts.

A valid MPM particle whose position, temperature or mass is not finite does not exchange and keeps its
temperature; the other particles of its environment exchange as usual. An environment whose cable diverged
(``_joined.diverged``) does not exchange: both its particle and its cable temperatures stay as they were.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live as mpm_live_mask


def entry(sim, device, *, specific_heat, cable_capacity, edges, sample_edge, coordinate, length_fraction, resistance,
          sample_valid=True):
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    snapshot = _joined.committed(sim)
    edges, sample_edge = np.asarray(edges), np.asarray(sample_edge)
    _joined.check_slots('mpm_cable_heat', snapshot, edges)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    frame = _joined.mpm_frame(sim, 'mpm_cable_heat', 'particle_position', 'particle_mass', 'particle_valid',
                              'grid_position', 'temperature')
    grid = _joined.node_temperature(sim, 'mpm_cable_heat')
    mass = frame['particle_mass']
    dtype = mass.dtype
    position = _joined.flat(_joined.stand_in(snapshot['position'], bad)).astype(dtype)
    live = _joined.live(snapshot)
    cable = _joined.flat(_joined.stand_in(grid, bad)).astype(dtype)
    capacity = np.where(live, _joined.real(cable_capacity, cable.shape, dtype), 0).astype(dtype)
    samples = (len(mass), len(sample_edge))
    coordinate = _joined.real(coordinate, samples, dtype)
    length_fraction = _joined.real(length_fraction, samples, dtype)
    resistance = _joined.real(resistance, samples, dtype)
    valid = _joined.mask(sample_valid, samples)
    start, end = edges[sample_edge].T
    points = position[:, start] + coordinate[..., None] * (position[:, end] - position[:, start])
    heat = _joined.real(specific_heat, mass.shape, dtype)
    # a valid particle with a non-finite position, temperature or mass sits out and keeps its temperature
    particle_valid = frame['particle_valid']
    mpm_live = mpm_live_mask(particle_valid, frame['particle_position'], frame['temperature'], mass)
    out = particle_valid & ~mpm_live
    particle_position, particle_temperature = clean(frame['particle_position'], out), clean(frame['temperature'], out)
    particle_mass = clean(mass, out)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['temperature'].copy()
    updated = cable.copy()
    for rows, origin, spacing in groups:
        node, weight, _, _ = _stencil(particle_position[rows], mpm_live[rows], origin, spacing, shape)
        sample_node, sample_weight, _, _ = _stencil(points[rows], valid[rows], origin, spacing, shape)
        result = ops.run('mpm_cable_heat', particle_mass[rows], heat[rows], particle_temperature[rows],
                         mpm_live[rows], node.astype(np.int32), weight, weight > 0, shape,
                         position[rows], capacity[rows], cable[rows], edges, sample_edge, coordinate[rows],
                         sample_node.astype(np.int32), sample_weight, sample_weight > 0, length_fraction[rows],
                         resistance[rows], dtype.type(sim._model.opt.timestep), valid[rows], device=device)
        particle[rows] = _joined.output(result, 'particle_temperature')
        updated[rows] = _joined.output(result, 'cable_temperature')
    particle = _joined.keep(np.where(out, frame['temperature'], particle), frame['temperature'], bad)
    updated = _joined.keep(updated, _joined.flat(grid), bad)
    sim.solver('mpm').write(temperature=particle)
    _joined.write_node_temperature(sim, updated.astype(grid.dtype).reshape(grid.shape))
    return {'particle_temperature': particle, 'cable_temperature': updated}
