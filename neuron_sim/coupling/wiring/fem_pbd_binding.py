"""Ties between embedded FEM points and PBD material points, projected after each step of the joined fem-pbd link.

Both topics advance in the step as they do alone; the projection then moves the predicted positions of both
and adds the realized displacement over the step to their velocities. A fixed FEM node, and a PBD node that is
fixed or not valid, takes inverse mass zero; so do the PBD nodes of an environment the PBD advance does not step
(``enabled`` false), whose PBD state is written back unchanged. The tetrahedron mask is the FEM ``valid`` field.
The FEM ``dt`` must be the model timestep: the projection recovers the velocities of both topics over it.

An environment that holds a non-finite position or velocity on any FEM node or on a valid PBD node (a row one of
the advances let diverge) is not tied: no constraint of the row is valid, the operator sees a finite stand-in for
the row, and both topics of the row keep the state their advances gave them, as the pbd_fem_interface term holds
such a row. The other environments are tied as usual; when every environment is such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows, merge
from neuron_sim.runtime import attach


def entry(sim, opt, tets, device, **constants):
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'valid', 'dt')
    pbd = sim.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid', 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    dtype = fem['position'].dtype
    timestep = dtype.type(opt.timestep)
    if np.any(fem['dt'] != timestep):
        raise ValueError('fem_pbd_binding: the FEM dt must be the model timestep, by which PBD advances')
    bad = ~(finite_rows(pbd['valid'], pbd['position'], pbd['velocity'])
            & np.isfinite(fem['position']).all(axis=(1, 2)) & np.isfinite(fem['velocity']).all(axis=(1, 2)))
    if bad.all():
        return None
    if bad.any():
        links = (len(bad), len(np.asarray(constants['owner'])))
        constants = dict(constants, constraint_valid=np.broadcast_to(constants['constraint_valid'], links)
                         & ~bad[:, None])

    def fed(value):
        return _joined.stand_in(value, bad)

    result = ops.run('fem_pbd_binding', timestep=timestep, fem_position=fed(fem['position']),
                     fem_velocity=fed(fem['velocity']),
                     fem_inv_mass=fed(np.where(fem['fixed'], 0, fem['inv_mass']).astype(dtype)),
                     pbd_position=fed(pbd['position']), pbd_velocity=fed(pbd['velocity']),
                     pbd_inv_mass=fed(np.where(pbd['valid'] & ~pbd['fixed'] & enabled[:, None], pbd['inv_mass'],
                                               0).astype(dtype)),
                     tets=tets, tet_valid=fem['valid'], device=device, **constants)
    sim.solver('fem').write(position=_joined.keep(result.fem_position, fem['position'], bad),
                            velocity=_joined.keep(result.fem_velocity, fem['velocity'], bad))
    stepped = enabled & ~bad
    attach.write_state(sim, pbd_position=merge(stepped, pbd['position'], result.pbd_position),
                       pbd_velocity=merge(stepped, pbd['velocity'], result.pbd_velocity))
    return result
