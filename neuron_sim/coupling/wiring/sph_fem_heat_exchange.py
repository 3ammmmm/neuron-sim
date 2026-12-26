"""Heat exchange between SPH particles and FEM surface samples after each step of the joined sph-fem link.

The SPH temperature and the FEM node temperature are the topics' own ``temperature`` fields; the samples lie on
the current FEM positions over the mesh's reference and tetrahedra. Invalid particles do not exchange, and
neither does a valid particle whose position or temperature is not finite (a particle the SPH step froze).

An environment whose FEM diverged (a non-finite position on any node, or a non-finite temperature on a node that
a sample weights) does not exchange: the operator sees a finite stand-in for the row, and both the SPH and the
FEM temperatures of the row stay as the step left them. The carried sph-fem link holds such a row the same way;
the other environments exchange as usual, and when every environment is such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def diverged(position, temperature, faces, weights):
    """(env,) bool: the rows with a non-finite FEM ``position`` (env, node, 3) on any node, or a non-finite
    ``temperature`` (env, node) on a node that a sample of ``faces`` (sample, 3) gives a positive weight."""
    position, temperature = np.asarray(position), np.asarray(temperature)
    faces, weights = np.asarray(faces), np.asarray(weights)
    used = np.zeros(temperature.shape[1], bool)
    used[faces[weights > 0]] = True
    return ~(np.isfinite(position).reshape(len(position), -1).all(axis=1)
             & (np.isfinite(temperature) | ~used).all(axis=1))


def entry(sim, opt, reference, tets, device, **constants):
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    solid = sim.solver('fem').read('position', 'temperature')
    dtype = solid['position'].dtype
    bad = diverged(solid['position'], solid['temperature'], constants['faces'], constants['weights'])
    if bad.all():
        return None
    result = ops.run('sph_fem_heat_exchange', pos=fluid['pos'], temperature=fluid['temperature'],
                     valid=fluid['valid'], reference=np.asarray(reference, dtype), tets=tets,
                     position=_joined.stand_in(solid['position'], bad),
                     node_temperature=_joined.stand_in(solid['temperature'], bad), dt=dtype.type(opt.timestep),
                     device=device, **constants)
    sim.solver('sph').write(temperature=_joined.keep(result['temperature'], fluid['temperature'], bad))
    sim.solver('fem').write(temperature=_joined.keep(result['node_temperature'], solid['temperature'], bad))
    return result
