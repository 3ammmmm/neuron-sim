"""Springs and dashpots between one cable and FEM surface points before each step of the joined fem-cable link.

The cable is cable slot ``cable`` of the committed snapshot: its live nodes in slot order, with the segment
reference lengths as material lengths, so ``arc_length`` is measured from its lowest live slot. ``faces``
name FEM nodes. Both sides are sampled before the step: the FEM velocities the operator updates are written
to the FEM state, and the cable node forces join the nodal loads of the cable's bound frame, which the cable
advance applies over the coming step (the cable's velocities belong to its frame). The cable inverse masses are
those of the bound frame. The FEM ``dt`` must be the model timestep, by which the cable advances.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, faces, weights, arc_length, stiffness, damping, cable=0, active=True):
    snapshot = _joined.committed(sim)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'dt')
    dtype = fem['position'].dtype
    dt = dtype.type(sim._model.opt.timestep)
    if np.any(fem['dt'] != dt):
        raise ValueError('cable_fem_attachment: the FEM dt must be the model timestep, by which the cable advances')
    slots, count = _joined.chain(fed, cable)
    nenv, capacity = slots.shape
    rows = np.arange(nenv)[:, None]
    inside = np.arange(capacity) < count[:, None]
    segment = np.arange(capacity - 1) < (count - 1)[:, None]
    nodes = (rows, int(cable), slots)
    inverse = _joined.inverse_mass(sim, fed)[nodes].astype(dtype)
    # The padded tail repeats the last live slot, which may be the last node slot and so past the segment axis.
    lower = np.where(segment, slots[:, :-1], 0)
    rest = np.where(segment, fed['reference_length'][rows, int(cable), lower], 0).astype(dtype)
    # a diverged environment (stand-in row) holds every cable node: it takes no load
    held = fed['fixed'][nodes] | ~inside | bad[:, None]
    result = ops.run('cable_fem_attachment', fed['position'][nodes].astype(dtype),
                     fed['velocity'][nodes].astype(dtype), np.where(inside, inverse, 0).astype(dtype),
                     held, fem['position'], fem['velocity'], fem['inv_mass'],
                     fem['fixed'], rest, arc_length, faces, weights, stiffness, damping, dt, active=active,
                     device=device)
    sim.solver('fem').write(velocity=_joined.keep(result.fem_velocity, fem['velocity'], bad))
    force = np.zeros(snapshot['position'].shape, np.float32)
    np.add.at(force, nodes, np.where(held[..., None], 0, result.cable_force))
    _joined.load(sim, snapshot, force)
    return result
