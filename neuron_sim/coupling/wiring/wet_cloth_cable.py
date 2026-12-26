"""Distributed seams between wet cloth edges and cable segments before each step of the joined cloth-cable link.

``faces`` (F, 3) name cloth node slots (as the cloth state lays them out) and ``reference`` holds their dry UVs
(per node slot or per face corner). A row of ``bindings`` (link, 5) is a face, two of its local corners and two flat
cable node slots (cable * capacity + node) that bound one cable segment. The seam forces are evaluated on the
current cloth state and the committed cable snapshot; the cloth seam forces (``cloth_attachment``) join the cloth's
``cloth_applied_force`` and the cable node forces the nodal loads of the cable's bound frame, so both topics
integrate them in the coming step. The swollen membrane force of the operator (``internal_force``) is not added:
the cloth's own membrane acts in its step (``ns.cloth.Options(membrane='hygrostrain')`` for the swelling one).
``moisture`` (F,) or (env, F) and the material constants decide which faces carry seams. Fixed nodes and empty
slots take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, reference, faces, bindings, moisture, alpha_warp, alpha_weft, warp, weft, shear,
          cloth_interval, cable_interval, stiffness, damping, enabled=True, active=True):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5:
        raise ValueError('wet_cloth_cable: expected (link, 5) bindings')
    _joined.check_slots('wet_cloth_cable', snapshot, bindings[:, 3:], active)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    cloth = sim.solver('cloth').read('position', 'velocity', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'wet_cloth_cable')
    dtype = cloth['position'].dtype
    faces = np.asarray(faces)
    cloth_fixed = cloth['fixed'] | ~_joined.cloth_present(cloth)
    cable_fixed = _joined.flat(snapshot['fixed']) | ~_joined.live(snapshot) | bad[:, None]
    result = ops.run('wet_cloth_cable', np.asarray(reference, dtype), faces, bindings, cloth['position'],
                     cloth['velocity'], _joined.flat(fed['position']).astype(dtype),
                     _joined.flat(fed['velocity']).astype(dtype),
                     _joined.real(moisture, (len(cloth['position']), len(faces)), dtype), alpha_warp, alpha_weft, warp,
                     weft, shear, cloth_interval, cable_interval, stiffness, damping, enabled=enabled, active=active,
                     device=device)
    attachment = _joined.keep(np.where(cloth_fixed[..., None], 0, _joined.output(result, 'cloth_attachment')), 0, bad)
    sim.solver('cloth').write(cloth_applied_force=applied + attachment.astype(applied.dtype))
    force = np.where(cable_fixed[..., None], 0, _joined.output(result, 'cable_force'))
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return result
