# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""One masked normal constraint per frictionless contact slot."""

import numpy as np

from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.static import BINDING as BINDING
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.static import tables
from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row
from neuron_sim.primitives.support.reference import jac
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    m = m.cast(d.dtype)
    table = tables(m)
    if table is None:
        return d
    rows, slots, candidates, first_geom, bodies, weight, movable = table
    selected = d.contact_cand[:, slots]
    points = d.contact_pos[:, slots]
    capped = slots.size < candidates.size
    if capped:
        local = np.searchsorted(candidates, selected)
        env = np.arange(d.nenv)[:, None]
        expanded = np.zeros((d.nenv, candidates.size + 1, 3), dtype=d.dtype)
        expanded[env, np.where(selected >= 0, local, -1)] = points
        points = expanded[:, :-1]
    first, _ = jac(m, d, points, bodies[:, 0])
    second, _ = jac(m, d, points, bodies[:, 1])
    if capped:
        first, second = first[env, local], second[env, local]
        first_geom, weight, movable = first_geom[local], weight[local], movable[local]
    normal = d.contact_frame[:, slots, 0]
    aligned = d.contact_geom[:, slots, 0] == first_geom
    jacobian = frictionless_normal_row(first, second, np.where(aligned[..., None], normal, -normal))
    dist, margin = d.contact_dist[:, slots], d.contact_includemargin[:, slots]
    pos_imp = dist - margin
    active = (selected >= 0) & movable & (pos_imp < 0)
    out = {name: getattr(d, name).copy() for name in BINDING.writes}
    out['efc_active'][:, rows] = active
    out['efc_frictionloss'][:, rows] = 0
    for name, value in (('efc_pos', dist), ('efc_pos_imp', pos_imp), ('efc_margin', margin),
                        ('efc_invweight', weight)):
        out[name][:, rows] = np.where(active, value, 0)
    for name, value in (('efc_J', jacobian), ('efc_solref', d.contact_solref[:, slots]),
                        ('efc_solimp', d.contact_solimp[:, slots])):
        out[name][:, rows] = np.where(active[..., None], value, 0)
    return d.replace(**out)
