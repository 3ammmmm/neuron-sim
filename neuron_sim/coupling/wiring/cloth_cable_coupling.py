"""Springs and dashpots between cloth triangles and cable segments before each step of the joined cloth-cable link.

A row of ``bindings`` (link, 5) names three cloth node slots (as the cloth state lays them out) and two flat
cable node slots (cable * capacity + node) that bound one cable segment. The link forces are evaluated on the
current cloth state and the committed cable snapshot; the cloth node forces join the cloth's
``cloth_applied_force`` and the cable node forces the nodal loads of the cable's bound frame, so both topics
integrate them in the coming step with their other forces (the operator's own one-step motion under the link
forces alone is not used). Node masses come from the topics: the cloth ``mass`` and the inverse mass of the
cable's bound frame; fixed nodes, empty slots and massless nodes take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, bindings, weights, coordinate, stiffness, damping, active=True):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5:
        raise ValueError('cloth_cable_coupling: expected (link, 5) bindings')
    _joined.check_slots('cloth_cable_coupling', snapshot, bindings[:, 3:], active)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'cloth_cable_coupling')
    dtype = cloth['position'].dtype
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    cable_fixed = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    cable_mass = np.where(cable_fixed, 0, 1 / np.where(cable_fixed, 1, inverse)).astype(dtype)
    cloth_fixed = cloth['fixed'] | ~_joined.cloth_present(cloth) | (cloth['mass'] <= 0)
    result = ops.run('cloth_cable_coupling', cloth['position'], cloth['velocity'],
                     _joined.flat(fed['position']).astype(dtype), _joined.flat(fed['velocity']).astype(dtype),
                     bindings, weights, coordinate, stiffness, damping,
                     np.where(cloth_fixed, 0, cloth['mass']).astype(dtype), cable_mass,
                     dtype.type(sim._model.opt.timestep), cloth_fixed=cloth_fixed, cable_fixed=cable_fixed,
                     active=active, device=device)
    cloth_force = np.where(cloth_fixed[..., None], 0, result.cloth.node_force).astype(dtype)
    sim.solver('cloth').write(cloth_applied_force=applied + _joined.keep(cloth_force, 0, bad))
    force = np.where(cable_fixed[..., None], 0, result.cable.node_force)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return result
