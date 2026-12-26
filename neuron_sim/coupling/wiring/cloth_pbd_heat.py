"""Heat exchange between cloth and PBD triangles after each step of the joined pbd-cloth link.

``bindings`` (C, 2, 3) name cloth node slots (as the cloth state lays them out) and PBD nodes; the per-row
``weights``, ``fraction``, ``resistance`` and ``valid`` broadcast to (env, C, ...). The face areas are those of
the cloth positions the step just advanced. The temperatures are the cloth's ``cloth_temperature`` and the
PBD ``thermal_temperature``; ``cloth_fixed`` and ``pbd_fixed`` mark nodes held at their temperature, and the PBD nodes of an environment the
PBD advance does not step (``enabled`` false) are held too. Cloth
slots past the live count and invalid PBD nodes do not exchange.

An environment whose cloth diverged (a non-finite position or temperature on a slot below the live count), or
whose PBD holds a non-finite temperature on a valid node, does not exchange: no connection of the row is
enabled, the operator sees a finite stand-in for the row, and both sides keep their temperatures; when every
environment is such a row the term does not run. The cloth advance and the PBD advance keep such a row to
themselves, and the other environments exchange as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows, merge


def entry(sim, device, *, bindings, weights, fraction, resistance, valid, cloth_capacity, pbd_capacity,
          cloth_fixed=False, pbd_fixed=False):
    from neuron_sim.coupling.deformable.cloth_pbd_heat.reference import ThermalNodes

    state = sim.solver('cloth').read('position', 'count')
    cloth_temperature = _joined.cloth_temperature(sim, 'cloth_pbd_heat')
    pbd_temperature = _joined.pbd_temperature(sim, 'cloth_pbd_heat')
    pbd_state = sim.solver('pbd').read('valid', 'enabled')
    present, enabled = pbd_state['valid'], np.asarray(pbd_state['enabled'], bool)
    position = state['position']
    dtype = position.dtype
    bindings = np.asarray(bindings)
    shape = (len(position), len(bindings))
    cloth_present = _joined.cloth_present(state)
    bad = ~(finite_rows(cloth_present, position, cloth_temperature) & finite_rows(present, pbd_temperature))
    if bad.all():
        return None
    cloth = ThermalNodes(_joined.stand_in(cloth_temperature, bad),
                         _joined.real(cloth_capacity, cloth_temperature.shape, dtype),
                         _joined.mask(cloth_fixed, cloth_temperature.shape), cloth_present)
    pbd = ThermalNodes(_joined.stand_in(pbd_temperature, bad).astype(dtype),
                       _joined.real(pbd_capacity, pbd_temperature.shape, dtype),
                       _joined.mask(pbd_fixed, pbd_temperature.shape) | ~enabled[:, None], present)
    result = ops.run('cloth_pbd_heat', dtype.type(sim._model.opt.timestep), _joined.stand_in(position, bad), cloth,
                     pbd, bindings, _joined.real(weights, (*shape, 2, 3), dtype), _joined.real(fraction, shape, dtype),
                     _joined.real(resistance, shape, dtype), _joined.mask(valid, shape) & ~bad[:, None],
                     device=device)
    sim.solver('cloth').write(cloth_temperature=_joined.keep(result.cloth.temperature, cloth_temperature, bad))
    sim.solver('pbd').write(thermal_temperature=merge(enabled & ~bad, pbd_temperature, result.pbd.temperature))
    return result
