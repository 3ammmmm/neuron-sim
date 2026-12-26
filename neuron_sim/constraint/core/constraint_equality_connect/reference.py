# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: batch environments and connect rows.
"""Construct the three translational rows of each connect equality."""

import numpy as np

from neuron_sim.constraint.core.constraint_equality_connect.static import BINDING, connect_table
from neuron_sim.primitives.support import reference as _support

__all__ = ["BINDING", "run"]


def run(m, d):
    m = m.cast(d.dtype)
    table = connect_table(m)
    if table is None:
        return d
    rows, ids, sites, ends, weight, solref, solimp = table

    def endpoint(bodies, anchors, site_ids):
        pos = d.xpos[:, bodies] + np.einsum("ebij,bj->ebi", d.xmat[:, bodies], anchors)
        pos[:, sites] = d.site_xpos[:, site_ids]
        return pos, _support.jac(m, d, pos, bodies)[0]

    pos1, jac1 = endpoint(*ends[0])
    pos2, jac2 = endpoint(*ends[1])
    pos = pos1 - pos2
    active = d.eq_active[:, ids, None]
    fields = {
        "efc_J": (jac1 - jac2).swapaxes(-1, -2) * active[..., None],
        "efc_pos": pos * active,
        "efc_margin": 0,
        "efc_frictionloss": 0,
        "efc_active": active,
        "efc_pos_imp": np.linalg.norm(pos, axis=-1, keepdims=True) * active,
        "efc_invweight": weight[:, None] * active,
        "efc_solref": solref[:, None, :] * active[..., None],
        "efc_solimp": solimp[:, None, :] * active[..., None],
    }
    updates = {}
    for name, value in fields.items():
        updates[name] = getattr(d, name).copy()
        updates[name][:, rows] = value
    return d.replace(**updates)
