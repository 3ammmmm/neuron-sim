# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Batched lower and upper tendon limit rows."""

import numpy as np

from neuron_sim.constraint.core.constraint_limit_tendon.static import BINDING as BINDING
from neuron_sim.constraint.core.constraint_limit_tendon.static import row_table
from neuron_sim.types import Data, EnableBit, Model


def run(m: Model, d: Data) -> Data:
    table = row_table(m)
    if table is None:
        return d
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("tendon limits with SLEEP")
    rows, ids, sign, bound, has_columns = table
    jac = d.ten_J[:, ids]
    distance = (d.ten_length[:, ids] - bound) * sign
    margin = m.tendon_margin[ids]
    active = (distance < margin) & (np.any(jac, axis=-1) if has_columns is None else has_columns)
    values = dict(efc_J=jac * sign[:, None], efc_pos=distance, efc_margin=margin,
                  efc_frictionloss=0, efc_active=True, efc_pos_imp=distance - margin,
                  efc_invweight=m.tendon_invweight0[ids], efc_solref=m.tendon_solref_lim[ids],
                  efc_solimp=m.tendon_solimp_lim[ids])
    updates = {}
    for name, value in values.items():
        field = getattr(d, name).copy()
        field[:, rows] = np.where(active[..., None] if field.ndim == 3 else active, value, 0)
        updates[name] = field
    return d.replace(**updates)
