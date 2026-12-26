# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched addTendon/addExternal.
"""External body wrenches from explicit spatial tendon paths."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import TendonType, WrapType

OPERATOR = Operator(
    name="spatial_tendon_body_force",
    summary="External body wrenches from explicit spatial tendon paths.",
    reference=("spatial_tendon_body_force",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def spatial_tendon_body_force(m, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
    """Return (env, body, torque:force) about each body's root subtree COM.

    Addresses and counts index points, not wrap objects. Buffers may be packed
    as in MjData or shaped (env, point) and (env, point, 3). ten_frc is the
    signed total load per (env, tendon), before branch divisors.
    """
    nenv = ten_frc.shape[0]
    result = np.zeros((nenv, m.nbody, 6), dtype=ten_frc.dtype)
    if not wrap_obj.size:
        return result
    wrap_obj = wrap_obj.reshape(nenv, -1)
    wrap_xpos = wrap_xpos.reshape(nenv, -1, 3)
    for tendon, (adr, num) in enumerate(zip(m.tendon_adr, m.tendon_num, strict=True)):
        if m.tendon_type[tendon] == TendonType.FIXED:
            continue
        cursor = ten_wrapadr[:, tendon].copy()
        end = cursor + ten_wrapnum[:, tendon]
        divisor = 1
        prevbody = np.full(nenv, -1, dtype=np.int32)
        prevpnt = np.zeros((nenv, 3), dtype=wrap_xpos.dtype)
        for wrap in range(adr, adr + num):
            kind, objid = m.wrap_type[wrap], m.wrap_objid[wrap]
            if kind == WrapType.PULLEY:
                divisor = ten_frc.dtype.type(m.wrap_prm[wrap])
                prevbody.fill(-1)
                cursor += 1
                continue
            rows = np.flatnonzero((cursor < end) & (ten_frc[:, tendon] != 0))
            if kind == WrapType.SITE:
                body, count = m.site_bodyid[objid], 1
            else:
                body, count = m.geom_bodyid[objid], 2
                rows = rows[(wrap_obj[rows, cursor[rows]] == objid) & (cursor[rows] + 1 < end[rows])]
            for _ in range(count):
                point = wrap_xpos[rows, cursor[rows]]
                segment = (prevbody[rows] >= 0) & (prevbody[rows] != body)
                env = rows[segment]
                delta = point[segment] - prevpnt[env]
                length = np.linalg.norm(delta, axis=1)
                valid = length >= 1e-15
                env = env[valid]
                force = delta[valid] / length[valid, None] * (ten_frc[env, tendon, None] / divisor)
                for bodies, points, sign in ((np.full_like(env, body), point[segment][valid], 1),
                                             (prevbody[env], prevpnt[env], -1)):
                    moving = bodies != 0
                    batch, ids = env[moving], bodies[moving]
                    arm = points[moving] - subtree_com[batch, m.body_rootid[ids]]
                    result[batch, ids, :3] += sign * np.cross(arm, force[moving])
                    result[batch, ids, 3:] += sign * force[moving]
                prevpnt[rows], prevbody[rows] = point, body
                cursor[rows] += 1
    return result
