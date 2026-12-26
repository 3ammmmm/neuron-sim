"""Heat exchange between cable arcs and PBD triangles after each step of the joined pbd-cable link.

The cable side is the committed cable laid out by flat node slot (cable * capacity + node): ``edges`` (S, 2)
are flat slots that follow one directed path of live nodes, and the arc ``intervals`` of each contact are
measured along that path from its first node. The temperatures are the cable's ``cable_node_temperature`` and
the PBD ``thermal_temperature``; ``cable_fixed`` and ``pbd_fixed`` mark nodes held at their temperature, and
slots without a node and invalid PBD nodes keep theirs, as do the PBD nodes of an environment the PBD advance
does not step (``enabled`` false).

An environment whose cable diverged (``_joined.diverged``), or whose PBD holds a non-finite temperature on a valid
node (a row the PBD advance let diverge), does not exchange: the operator sees a finite stand-in for the row with
every cable node held, and both the cable and the PBD temperatures of the row stay as they were. The other
environments exchange as usual; when every environment is such a row the term does not run. A non-finite
temperature on a PBD node that is not valid never exchanges and is written back as it is.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows, merge


def entry(sim, device, *, edges, faces, intervals, weights, resistance, cable_capacity, pbd_capacity,
          cable_fixed=False, pbd_fixed=False, edge_valid=True, contact_valid=True):
    from neuron_sim.coupling.deformable.cable_pbd_heat.reference import Nodes

    snapshot = _joined.committed(sim)
    _joined.check_slots('cable_pbd_heat', snapshot, np.asarray(edges)[None])
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    grid = _joined.node_temperature(sim, 'cable_pbd_heat')
    pbd = sim.solver('pbd').read('valid', 'enabled')
    present, enabled = np.asarray(pbd['valid'], bool), np.asarray(pbd['enabled'], bool)
    pbd_temperature = _joined.pbd_temperature(sim, 'cable_pbd_heat')
    bad = bad | ~finite_rows(present, pbd_temperature)
    if bad.all():
        return None
    # an invalid PBD node never exchanges (it is held below); a non-finite value there must not reach the operator
    pbd_fed = _joined.stand_in(np.where(~present & ~np.isfinite(pbd_temperature), 0, pbd_temperature), bad)
    fed = _joined.stand_in(snapshot, bad)
    position = _joined.flat(fed['position'])
    dtype = position.dtype
    temperature = _joined.flat(_joined.stand_in(grid, bad)).astype(dtype)
    held = _joined.mask(cable_fixed, temperature.shape) | ~_joined.live(fed) | bad[:, None]
    cable = Nodes(temperature, _joined.real(cable_capacity, temperature.shape, dtype), held)
    other = Nodes(pbd_fed.astype(dtype), _joined.real(pbd_capacity, pbd_temperature.shape, dtype),
                  _joined.mask(pbd_fixed, pbd_temperature.shape) | ~present | ~enabled[:, None])
    result = ops.run('cable_pbd_heat', position, np.asarray(edges), cable, other, np.asarray(faces),
                     np.asarray(intervals, dtype), np.asarray(weights, dtype), resistance,
                     dtype.type(sim._model.opt.timestep), edge_valid=edge_valid, contact_valid=contact_valid,
                     device=device)
    updated = np.asarray(result.cable.temperature, grid.dtype).reshape(grid.shape)
    _joined.write_node_temperature(sim, _joined.keep(updated, grid, bad))
    pbd_updated = np.where(present, np.asarray(result.pbd.temperature, pbd_temperature.dtype), pbd_temperature)
    sim.solver('pbd').write(thermal_temperature=merge(enabled & ~bad, pbd_temperature, pbd_updated))
    return result
