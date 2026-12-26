# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: gather both bodies per environment.
"""Frictionless row fields from already populated fixed contact slots."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row
from neuron_sim.constraint.contact_rows.frictionless_position import frictionless_position

OPERATOR = Operator(
    name="frictionless_slot_row",
    summary="Frictionless row fields from already populated fixed contact slots.",
    reference=("frictionless_slot_row",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def frictionless_slot_row(model, data, slot):
    """Read one active condim-1 slot per environment; return (efc_J, efc_pos, efc_margin)."""
    env = np.arange(data.nenv)
    index = (env, slot)
    bodies = model.geom_bodyid[data.contact_geom[index]]
    offset = data.contact_pos[index][:, None] - data.subtree_com[env[:, None], model.body_rootid[bodies]]
    jacp = data.cdof[:, None, :, 3:] + np.cross(data.cdof[:, None, :, :3], offset[:, :, None])
    jacp *= body_dof_mask(model)[bodies, :, None]
    efc_J = frictionless_normal_row(jacp[:, 0], jacp[:, 1], data.contact_frame[index][:, 0])
    efc_pos, efc_margin = frictionless_position(data.contact_dist[index], data.contact_includemargin[index])
    return efc_J, efc_pos, efc_margin
