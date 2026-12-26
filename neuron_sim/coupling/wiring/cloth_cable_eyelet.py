"""Sliding eyelets of one cable threaded through cloth triangles before each step of the joined cloth-cable link.

The cable is cable slot ``cable`` of the committed snapshot: its live nodes in slot order, with the segment
reference lengths as material lengths. ``faces`` (ring, 3) name cloth node slots (as the cloth state lays them
out) in threading order. The material coordinate of every eyelet is the link's ``eyelet_coordinate`` state,
seeded by the constant ``coordinate`` and advanced on every step. The eyelet loads join the cloth's
``cloth_applied_force`` and the nodal loads of the cable's bound frame for the coming step; fixed nodes and
empty cloth slots take no load. Each environment
is evaluated on its own, since its cable may hold another number of live nodes. An environment whose cable
diverged (``_joined.diverged``), or whose cloth holds a non-finite position on a live node slot (a row the cloth
advance let diverge), is skipped: its coordinates, cloth and cable pass through unchanged, and it need not hold
two live cable nodes. A non-finite position on an empty cloth slot (which takes no load) never reaches the
operator.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, current, device, *, coordinate, faces, weights, stiffness, cable=0, max_slip=np.inf, iterations=32):
    snapshot = _joined.committed(sim)
    cloth = sim.solver('cloth').read('position', 'fixed', 'count')
    applied = np.array(_joined.cloth_force(sim, 'cloth_cable_eyelet'), copy=True)
    position = cloth['position']
    dtype = position.dtype
    nenv = len(position)
    faces = np.asarray(faces)
    shape = (nenv, len(faces))
    slots, count = _joined.chain(snapshot, cable)
    present = _joined.cloth_present(cloth)
    finite = np.isfinite(position).all(axis=-1)
    # an environment whose cable or cloth diverged keeps its eyelet coordinates and takes no eyelet load
    bad = _joined.diverged(sim) | ~(finite | ~present).all(axis=1)
    # an empty cloth slot is held below; a non-finite position there must not reach the operator
    position = np.where((~present & ~finite)[..., None], 0, position).astype(dtype, copy=False)
    if np.any((count < 2) & ~bad):
        raise ValueError(f'cloth_cable_eyelet: cable slot {cable} needs two live nodes in every environment')
    bary = _joined.real(weights, (*shape, 3), dtype)
    slip = _joined.real(max_slip, shape, dtype)
    spring = _joined.real(stiffness, (nenv, 1), dtype)
    cloth_fixed = cloth['fixed'] | ~present
    force = np.zeros(snapshot['position'].shape, np.float32)
    updated = np.array(current, copy=True)
    results = []
    for env in map(int, np.flatnonzero(~bad)):
        live = slots[env, :count[env]]
        row = slice(env, env + 1)
        result = ops.run('cloth_cable_eyelet', position[row],
                         snapshot['position'][row, cable, live].astype(dtype),
                         faces, bary[row], snapshot['reference_length'][env, cable, live[:-1]].astype(dtype),
                         np.asarray(current[row], dtype), spring[row], max_slip=slip[row],
                         cloth_fixed=cloth_fixed[row], cable_fixed=snapshot['fixed'][row, cable, live],
                         iterations=iterations, device=device)
        updated[env] = result.coordinate[0]
        applied[env] += np.where(cloth_fixed[env, :, None], 0, result.cloth.node_force[0]).astype(applied.dtype)
        held = snapshot['fixed'][env, cable, live]
        force[env, cable, live] += np.where(held[:, None], 0, result.cable.node_force[0])
        results.append(result)
    sim.solver('cloth').write(cloth_applied_force=applied)
    _joined.load(sim, snapshot, force)
    return {'coordinate': updated, 'results': tuple(results)}
