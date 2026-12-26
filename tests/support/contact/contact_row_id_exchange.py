# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: per-environment id lookup.
"""Translate contact row identities without moving constraint rows."""

import numpy as np

from neuron_sim.types import ConstraintType


def contact_row_id_exchange(efc_type, efc_id, contact_id_map):
    """Translate [env, row] ids using record_to_slot or slot_to_record for each env.

    Rows stay in input order. Unmapped contacts have id -1 in either space.
    """
    result = efc_id.copy()
    contact = (efc_type >= ConstraintType.CONTACT_FRICTIONLESS) & (efc_type <= ConstraintType.CONTACT_ELLIPTIC)
    env, row = np.nonzero(contact & (efc_id >= 0))
    result[env, row] = contact_id_map[env, efc_id[env, row]]
    return result
