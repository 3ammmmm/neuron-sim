"""Sum external body wrenches from recorded spatial tendon paths."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice

OPERATOR = Operator(
    name="multi_tendon_wrench",
    summary="Sum external body wrenches from recorded spatial tendon paths.",
    reference=("multi_tendon_wrench",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def multi_tendon_wrench(m, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
    """Return (env, body, torque:force) without writing to the source snapshots."""
    nenv, ntendon = ten_frc.shape
    total = np.zeros((nenv, m.nbody, 6), dtype=ten_frc.dtype)
    for tendon in range(ntendon):
        column = slice(tendon, tendon + 1)
        single = SimpleNamespace(nbody=m.nbody, body_rootid=m.body_rootid, site_bodyid=m.site_bodyid,
                                 geom_bodyid=m.geom_bodyid, wrap_type=m.wrap_type, wrap_objid=m.wrap_objid,
                                 wrap_prm=m.wrap_prm, tendon_adr=m.tendon_adr[column],
                                 tendon_num=m.tendon_num[column], tendon_type=m.tendon_type[column])
        count = ten_wrapnum[:, column]
        capacity = count.max(initial=0)
        objects = np.zeros((nenv, capacity), dtype=wrap_obj.dtype)
        points = np.zeros((nenv, capacity, 3), dtype=wrap_xpos.dtype)
        for env in range(nenv):
            end = count[env, 0]
            objects[env, :end], points[env, :end] = tendon_path_slice(
                ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, env, tendon)
        total += spatial_tendon_body_force(single, np.zeros_like(count), count, objects, points,
                                           ten_frc[:, column], subtree_com)
    return total
