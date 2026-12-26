"""Resistive heat links between FEM tetrahedra and cable edges after each step of the joined fem-cable link.

``owner`` and ``weights`` place each link in a tetrahedron of the FEM mesh; ``edges`` (edge, 2) are flat cable
node slots (cable * capacity + node) of the committed snapshot, ``segment`` picks the edge of each link and
``fraction`` its point along that edge. The temperatures are the FEM ``temperature`` and the cable's
``cable_node_temperature``, both taken from the state after the step and both written back; ``cable_fixed`` and
the slots without a node keep theirs. An environment whose cable diverged (``_joined.diverged``) or whose FEM
temperatures are not finite keeps both its FEM and its cable temperatures.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, tets, device, *, owner, weights, edges, segment, fraction, resistance, fem_capacity, cable_capacity,
          connected=True, fem_fixed=False, cable_fixed=False):
    snapshot = _joined.committed(sim)
    edges = np.asarray(edges)
    _joined.check_slots('fem_cable_heat', snapshot, edges)
    fem = sim.solver('fem').read('temperature')['temperature']
    # an environment whose cable diverged, or whose FEM temperatures are not finite, keeps both sides' temperatures
    bad = _joined.diverged(sim) | ~np.isfinite(fem).reshape(len(fem), -1).all(axis=1)
    if bad.all():
        return None
    grid = _joined.node_temperature(sim, 'fem_cable_heat')
    dtype = fem.dtype
    temperature = _joined.flat(_joined.stand_in(grid, bad)).astype(dtype)
    held = _joined.mask(cable_fixed, temperature.shape) | ~_joined.live(snapshot) | bad[:, None]
    result = ops.run('fem_cable_heat', tets, owner, weights, edges, segment, fraction, resistance,
                     _joined.stand_in(fem, bad), fem_capacity, temperature,
                     _joined.real(cable_capacity, temperature.shape, dtype), dtype.type(sim._model.opt.timestep),
                     connected=connected, fem_fixed=fem_fixed, cable_fixed=held, device=device)
    sim.solver('fem').write(temperature=_joined.keep(np.asarray(result.fem_temperature, dtype), fem, bad))
    updated = np.asarray(result.cable_temperature, grid.dtype).reshape(grid.shape)
    _joined.write_node_temperature(sim, _joined.keep(updated, grid, bad))
    return result
