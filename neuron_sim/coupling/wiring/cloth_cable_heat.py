"""Heat exchange through cloth-cable junctions after each step of the joined cloth-cable link.

A row of ``bindings`` (link, 5) names three cloth node slots (as the cloth state lays them out) and two flat
cable node slots (cable * capacity + node) that bound one cable segment, in the order ``coordinate`` measures
from. The temperatures are the cloth's ``cloth_temperature`` and the cable's ``cable_node_temperature``, both
taken from the same state after the step and both written back.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, bindings, weights, coordinate, length, conductivity, cloth_capacity, cable_capacity,
          active=True):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5:
        raise ValueError('cloth_cable_heat: expected (link, 5) bindings')
    _joined.check_slots('cloth_cable_heat', snapshot, bindings[:, 3:], active)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    cloth = _joined.cloth_temperature(sim, 'cloth_cable_heat')
    grid = _joined.node_temperature(sim, 'cloth_cable_heat')
    dtype = cloth.dtype
    result = ops.run('cloth_cable_heat', cloth, _joined.flat(_joined.stand_in(grid, bad)).astype(dtype), bindings,
                     weights, coordinate, length, conductivity, cloth_capacity, cable_capacity,
                     dtype.type(sim._model.opt.timestep), active=active, device=device)
    sim.solver('cloth').write(cloth_temperature=_joined.keep(result.cloth.temperature, cloth, bad))
    updated = np.asarray(result.cable.temperature, grid.dtype).reshape(grid.shape)
    _joined.write_node_temperature(sim, _joined.keep(updated, grid, bad))
    return result
