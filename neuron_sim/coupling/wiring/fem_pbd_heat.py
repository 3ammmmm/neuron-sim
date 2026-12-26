"""Heat exchange between embedded FEM points and PBD anchors after each step of the joined pbd-fem link.

``owner`` and ``fem_weights`` place each connection in a tetrahedron of the FEM mesh, ``particles`` and
``pbd_weights`` on PBD nodes. The temperatures are the FEM ``temperature`` and the PBD ``thermal_temperature``,
both taken from the state after the step and both written back. The tetrahedron mask is the FEM ``valid``
field; PBD nodes that are not valid keep their temperature, as fixed ones do and as the PBD nodes of an
environment the PBD advance does not step (``enabled`` false) do.

``Sim.attach`` refuses the term when the PBD carries no ``thermal_temperature`` or the FEM runs
``fem_phase_enthalpy`` (which keeps the temperature in the enthalpy and refuses a temperature written alone).

An environment whose FEM holds a non-finite temperature on any node, or whose PBD holds one on a valid node (a row
one of the advances let diverge), does not exchange: no connection of the row is enabled, the operator sees a
finite stand-in for the row, and both sides keep their temperatures. The other environments exchange as usual;
when every environment is such a row the term does not run. A non-finite temperature on a PBD node that is not
valid never exchanges and is written back as it is.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows, merge


def entry(sim, tets, device, *, fem_capacity, pbd_capacity, owner, fem_weights, particles, pbd_weights, resistance,
          connection_valid, fem_fixed=False, pbd_fixed=False, fem_heat_limit=np.inf, pbd_heat_limit=np.inf):
    fem = sim.solver('fem').read('temperature', 'valid')
    pbd_temperature = _joined.pbd_temperature(sim, 'fem_pbd_heat')
    pbd = sim.solver('pbd').read('valid', 'enabled')
    present, enabled = pbd['valid'], np.asarray(pbd['enabled'], bool)
    dtype = fem['temperature'].dtype
    nenv = len(present)
    owner, particles = np.asarray(owner), np.asarray(particles)
    bad = ~(finite_rows(present, pbd_temperature) & np.isfinite(fem['temperature']).all(axis=1))
    if bad.all():
        return None
    # an invalid PBD node never exchanges (it is held below); a non-finite value there must not reach the operator
    fed = np.where(~present & ~np.isfinite(pbd_temperature), 0, pbd_temperature)
    result = ops.run('fem_pbd_heat', dtype.type(sim._model.opt.timestep), _joined.stand_in(fem['temperature'], bad),
                     fem_capacity, _joined.stand_in(fed, bad).astype(dtype), pbd_capacity, tets, fem['valid'], owner,
                     np.asarray(fem_weights, dtype), particles,
                     _joined.real(pbd_weights, (nenv, *particles.shape), dtype), resistance,
                     _joined.mask(connection_valid, (nenv, len(owner))) & ~bad[:, None], fem_fixed=fem_fixed,
                     pbd_fixed=_joined.mask(pbd_fixed, present.shape) | ~present | ~enabled[:, None],
                     fem_heat_limit=fem_heat_limit, pbd_heat_limit=pbd_heat_limit, device=device)
    sim.solver('fem').write(temperature=_joined.keep(np.asarray(result.fem_temperature, dtype), fem['temperature'],
                                                     bad))
    updated = np.where(present, np.asarray(result.pbd_temperature, pbd_temperature.dtype), pbd_temperature)
    sim.solver('pbd').write(thermal_temperature=merge(enabled & ~bad, pbd_temperature, updated))
    return result
