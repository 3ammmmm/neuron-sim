"""Tension-only links from FEM material points to cable nodes before each step of the joined fem-cable link.

``owner`` and ``weights`` place each link in a tetrahedron of the FEM mesh; ``cable_node`` names its cable node
by flat slot (cable * capacity + node) of the committed snapshot. Both sides are sampled before the step: the
FEM velocities the operator updates are written to the FEM state, and the cable node forces join the nodal loads
of the cable's bound frame, which the cable advance applies over the coming step (the operator's own one-step
cable motion is not used). The cable inverse masses are those of the bound frame; fixed nodes and empty slots
take no load. The FEM ``dt`` must be the model timestep, by which the cable advances.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, tets, device, *, owner, weights, cable_node, rest_length, stiffness, damping):
    snapshot = _joined.committed(sim)
    cable_node = np.asarray(cable_node)
    _joined.check_slots('fem_cable_coupling', snapshot, cable_node.reshape(-1, 1))
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'dt')
    dtype = fem['position'].dtype
    dt = dtype.type(sim._model.opt.timestep)
    if np.any(fem['dt'] != dt):
        raise ValueError('fem_cable_coupling: the FEM dt must be the model timestep, by which the cable advances')
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    held = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    result = ops.run('fem_cable_coupling', tets, owner, weights, cable_node, rest_length, stiffness, damping,
                     fem['position'], fem['velocity'], fem['inv_mass'], fem['fixed'],
                     _joined.flat(fed['position']).astype(dtype), _joined.flat(fed['velocity']).astype(dtype),
                     np.where(held, 0, inverse).astype(dtype), held, dt, device=device)
    sim.solver('fem').write(velocity=_joined.keep(np.asarray(result.fem_velocity, dtype), fem['velocity'], bad))
    force = np.where(held[..., None], 0, result.cable_force)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return result
