# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: batched rows, C empty-row test.
"""Build the fixed-layout rows coupling one or two tendon lengths."""

import numpy as np

from neuron_sim.constraint.core.constraint_equality_tendon.static import BINDING, tables
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    table = tables(m)
    if table is None:
        return d
    rows, ids, first, second, paired, invweight, nonempty = table
    constant, linear, quadratic, cubic, quartic = m.eq_data[ids, :5].T
    delta = (d.ten_length[:, second] - m.tendon_length0[second]) * paired
    pos = (d.ten_length[:, first] - m.tendon_length0[first] - constant
           - delta * (linear + delta * (quadratic + delta * (cubic + delta * quartic))))
    deriv = paired * (linear + delta * (2 * quadratic + delta * (3 * cubic + delta * 4 * quartic)))
    jac = d.ten_J[:, first] - deriv[..., None] * d.ten_J[:, second]
    active = d.eq_active[:, ids] & (np.any(jac != 0, axis=-1) if nonempty is None else nonempty)
    pos = pos * active
    values = dict(efc_J=jac * active[..., None], efc_pos=pos, efc_pos_imp=pos, efc_active=active,
                  efc_margin=0, efc_frictionloss=0, efc_invweight=invweight * active,
                  efc_solref=m.eq_solref[ids] * active[..., None], efc_solimp=m.eq_solimp[ids] * active[..., None])
    outputs = {name: getattr(d, name).copy() for name in BINDING.writes}
    for name, value in values.items():
        outputs[name][:, rows] = value
    return d.replace(**outputs)
