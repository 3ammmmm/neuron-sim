"""Heat exchange between SPH particles and sampled cable segments after each step of the joined sph-cable link.

``edges`` (sample, 2) are flat cable node slots (cable * capacity + node) of the committed snapshot; each row
samples its segment at ``fraction``. The temperatures are the SPH ``temperature`` and the cable's
``cable_node_temperature``, both taken after the step and both written back; particle volumes come from the SPH
``mass`` and the density of the step. Empty cable slots do not exchange.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, edges, heat_capacity, node_heat_capacity, smoothing_length, conductance, fraction=0.5,
          arc_weight=1, edge_valid=True):
    snapshot = _joined.committed(sim)
    edges = np.asarray(edges)
    _joined.check_slots('sph_cable_heat', snapshot, edges, edge_valid)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fluid = sim.solver('sph').read('pos', 'temperature', 'mass', 'density', 'valid')
    grid = _joined.node_temperature(sim, 'sph_cable_heat')
    dtype = fluid['pos'].dtype
    result = ops.run('sph_cable_heat', fluid['pos'], fluid['temperature'], heat_capacity,
                     _joined.flat(_joined.stand_in(snapshot['position'], bad)).astype(dtype),
                     _joined.flat(_joined.stand_in(grid, bad)).astype(dtype),
                     node_heat_capacity, edges, smoothing_length, conductance, dtype.type(sim._model.opt.timestep),
                     fraction=fraction, arc_weight=arc_weight, mass=fluid['mass'], density=fluid['density'],
                     valid=fluid['valid'], node_valid=_joined.live(snapshot), edge_valid=edge_valid, device=device)
    sim.solver('sph').write(temperature=_joined.keep(np.asarray(result.temperature, fluid['temperature'].dtype),
                                                     fluid['temperature'], bad))
    updated = np.asarray(result.node_temperature, grid.dtype).reshape(grid.shape)
    _joined.write_node_temperature(sim, _joined.keep(updated, grid, bad))
    return result
