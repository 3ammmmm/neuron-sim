# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: explicit environment axis.
"""Assemble DOF and tendon friction-loss rows into the public layout."""

from neuron_sim.constraint.core.constraint_friction.static import BINDING, tables


def run(m, d):
    groups = tables(m)
    if not groups:
        return d

    out = {name: getattr(d, name).copy() for name in BINDING.writes}
    for family, rows, indices, ids in groups:
        if family == "friction_dof":
            out["efc_J"][:, rows] = 0
            out["efc_J"][:, indices, ids] = 1
            loss, weight = m.dof_frictionloss, m.dof_invweight0
            ref, imp = m.dof_solref, m.dof_solimp
        else:
            out["efc_J"][:, rows] = d.ten_J[:, ids]
            loss, weight = m.tendon_frictionloss, m.tendon_invweight0
            ref, imp = m.tendon_solref_fri, m.tendon_solimp_fri
        out["efc_frictionloss"][:, rows] = loss[ids]
        out["efc_invweight"][:, rows] = weight[ids]
        out["efc_solref"][:, rows] = ref[ids]
        out["efc_solimp"][:, rows] = imp[ids]
        out["efc_active"][:, rows] = True
        for name in ("efc_pos", "efc_margin", "efc_pos_imp"):
            out[name][:, rows] = 0
    return d.replace(**out)
