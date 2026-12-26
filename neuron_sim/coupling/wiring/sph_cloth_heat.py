"""Heat exchange between SPH particles and cloth material points after each step of the joined sph-cloth link.

``triangles`` (F, 3) name live cloth node slots (as the cloth state lays them out), ``sample_face`` the triangle
of each material point and ``barycentric`` its point. The temperatures are the SPH ``temperature`` and the
cloth's ``cloth_temperature``, both taken from the state after the step and both written back. ``fixed`` marks
cloth nodes held at their temperature and ``particle_fixed`` particles held at theirs (with ``iterations``).

A valid particle whose position or temperature is not finite (a particle the SPH step froze) does not exchange
and keeps its temperature; the other particles of its environment exchange as usual. An environment whose cloth
diverged (a non-finite position or temperature) does not exchange, and both its sides keep their temperatures:
the operator leaves such a row out itself.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live


def entry(sim, device, *, heat_capacity, node_heat_capacity, triangles, sample_face, barycentric, resistance,
          smoothing_length, iterations=None, fixed=False, particle_fixed=False):
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    cloth = sim.solver('cloth').read('position')
    held = _joined.cloth_temperature(sim, 'sph_cloth_heat')
    dtype = fluid['pos'].dtype
    shape = fluid['temperature'].shape
    sph_live = live(fluid['valid'], fluid['pos'], fluid['temperature'])
    out = fluid['valid'] & ~sph_live
    result = ops.run('sph_cloth_heat', clean(fluid['pos'], out), clean(fluid['temperature'], out),
                     _joined.real(heat_capacity, shape, dtype), sph_live, cloth['position'].astype(dtype),
                     held.astype(dtype), _joined.real(node_heat_capacity, held.shape, dtype),
                     _joined.mask(fixed, held.shape), np.asarray(triangles), np.asarray(sample_face),
                     np.asarray(barycentric, dtype), resistance, smoothing_length, dtype.type(sim._model.opt.timestep),
                     iterations=iterations, particle_fixed=_joined.mask(particle_fixed, shape), device=device)
    temperature = np.asarray(_joined.output(result, 'temperature'), fluid['temperature'].dtype)
    sim.solver('sph').write(temperature=np.where(out, fluid['temperature'], temperature))
    sim.solver('cloth').write(cloth_temperature=np.asarray(_joined.output(result, 'node_temperature'), held.dtype))
    return result
