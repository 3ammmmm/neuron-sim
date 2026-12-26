"""Heat exchange between SPH particles and PBD nodes after each step of the joined sph-pbd link.

The temperatures are the SPH ``temperature`` and the PBD carried ``thermal_temperature``, both taken from the state
after the step and both written back; the geometry is the particle and node positions after the step. ``fixed``
marks particles and ``node_fixed`` PBD nodes held at their temperature, as are the PBD nodes of an environment the
PBD advance does not step (``enabled`` false); invalid particles and nodes do not exchange.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import merge


def entry(sim, device, *, heat_capacity, node_heat_capacity, smoothing_length, conductance, fixed=False,
          node_fixed=False):
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    pbd = sim.solver('pbd').read('position', 'valid', 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    held = _joined.pbd_temperature(sim, 'sph_pbd_heat')
    dtype = fluid['pos'].dtype
    shape = fluid['temperature'].shape
    result = ops.run('sph_pbd_heat', fluid['pos'], fluid['temperature'], _joined.real(heat_capacity, shape, dtype),
                     fluid['valid'], _joined.mask(fixed, shape), _joined.real(smoothing_length, shape, dtype),
                     pbd['position'].astype(dtype), held.astype(dtype),
                     _joined.real(node_heat_capacity, held.shape, dtype), pbd['valid'],
                     _joined.mask(node_fixed, held.shape) | ~enabled[:, None], np.asarray(conductance, dtype),
                     dtype.type(sim._model.opt.timestep), device=device)
    sim.solver('sph').write(temperature=np.asarray(_joined.output(result, 'temperature'), fluid['temperature'].dtype))
    sim.solver('pbd').write(thermal_temperature=merge(enabled, held, _joined.output(result, 'node_temperature')))
    return result
