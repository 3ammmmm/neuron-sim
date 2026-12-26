"""Heat exchange between the MPM grid and PBD material points after each step of the joined mpm-pbd link.

``bindings`` (point, B) names the PBD nodes of each material point and ``weights`` (env, point, B) its
barycentric weights; the point lies at the weighted PBD positions. The temperatures are the MPM added field
``temperature`` and the PBD carried ``thermal_temperature``, both taken from the state after the step and both
written back. The particle and point stencils are the trilinear stencils of the MPM grid at the positions after
the step. Fixed PBD nodes keep their temperature, as do the PBD nodes of an environment the PBD advance does not step
(``enabled`` false); invalid PBD nodes do not exchange.

A valid MPM particle whose position, temperature or mass is not finite does not exchange and keeps its
temperature, so it spreads no NaN; the other particles of its environment exchange as usual. An environment whose
PBD holds a non-finite temperature or position on a valid node (a row the PBD advance let diverge) does not
exchange: no point of the row is valid, the operator sees a finite stand-in for the row, and both the MPM and the
PBD temperatures of the row stay as the step left them. When every environment is such a row the term does not
run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live
from neuron_sim.pbd.wiring.common import finite_rows, merge


def entry(sim, device, *, specific_heat, pbd_capacity, bindings, weights, resistance, point_valid=True):
    frame = _joined.mpm_frame(sim, 'mpm_pbd_heat', 'particle_position', 'particle_mass', 'particle_valid',
                              'grid_position', 'temperature')
    pbd = sim.solver('pbd').read('position', 'fixed', 'valid', 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    held_fixed = pbd['fixed'] | ~enabled[:, None]
    held = _joined.pbd_temperature(sim, 'mpm_pbd_heat')
    mass = frame['particle_mass']
    dtype = mass.dtype
    bad = ~finite_rows(pbd['valid'], held, pbd['position'])
    if bad.all():
        return None
    mpm_live = live(frame['particle_valid'], frame['particle_position'], frame['temperature'], mass)
    out = frame['particle_valid'] & ~mpm_live
    particle_position, temperature = clean(frame['particle_position'], out), clean(frame['temperature'], out)
    mass = clean(mass, out)
    bindings = np.asarray(bindings)
    points = (len(mass), len(bindings))
    weights = _joined.real(weights, (*points, bindings.shape[1]), dtype)
    resistance = _joined.real(resistance, points, dtype)
    point_valid = _joined.mask(point_valid, points) & ~bad[:, None]
    fed = _joined.stand_in(held, bad).astype(dtype)
    position = (weights[..., None] * _joined.stand_in(pbd['position'], bad)[:, bindings].astype(dtype)).sum(axis=2)
    heat = _joined.real(specific_heat, mass.shape, dtype)
    capacity = _joined.real(pbd_capacity, held.shape, dtype)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['temperature'].copy()
    nodes = held.astype(dtype)
    for rows, origin, spacing in groups:
        node, weight, mask = _joined.mpm_stencil(particle_position[rows], mpm_live[rows], origin, spacing, shape)
        point_node, point_weight, point_mask = _joined.mpm_stencil(position[rows], point_valid[rows], origin,
                                                                   spacing, shape)
        result = ops.run('mpm_pbd_heat', mass[rows], heat[rows], temperature[rows], mpm_live[rows], node, weight,
                         mask, np.asarray(shape), capacity[rows], fed[rows], pbd['valid'][rows], held_fixed[rows],
                         bindings, weights[rows], point_valid[rows], point_node, point_weight, point_mask,
                         resistance[rows], dtype.type(sim._model.opt.timestep), device=device)
        particle[rows] = _joined.output(result, 'temperature')
        nodes[rows] = _joined.output(result, 'pbd_temperature')
    particle = _joined.keep(np.where(out, frame['temperature'], particle), frame['temperature'], bad)
    sim.solver('mpm').write(temperature=particle)
    sim.solver('pbd').write(thermal_temperature=merge(enabled & ~bad, held, nodes))
    return {'temperature': particle, 'pbd_temperature': nodes}
