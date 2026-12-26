# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: cache fixed limit slots by joint type.
"""Shared indices for the joint-limit family in the constraint layout."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding, JointType

STAGES = ()
BINDING = Binding(
    segment='constraint_limit_joint', reads=('qpos',),
    writes=('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_active',
            'efc_pos_imp', 'efc_invweight', 'efc_solref', 'efc_solimp'),
)


@dataclass(frozen=True)
class LimitSlots:
    rows: slice
    joint: np.ndarray
    ball: np.ndarray
    ball_qpos: np.ndarray
    ball_dof: np.ndarray
    scalar: np.ndarray
    scalar_qpos: np.ndarray
    scalar_dof: np.ndarray
    side: np.ndarray


def _build(m):
    layout = make_constraint_layout(m)
    rows = next((family.rows for family in layout.families if family.name == 'limit_joint'), None)
    if rows is None:
        return None
    joint = layout.efc_id[rows]
    kind = m.jnt_type[joint]
    ball = np.flatnonzero(kind == JointType.BALL)
    scalar = np.flatnonzero(np.isin(kind, (JointType.HINGE, JointType.SLIDE)))
    if ball.size + scalar.size != joint.size:
        raise NotImplementedError('joint limit on a non-ball/slide/hinge joint')
    return LimitSlots(rows, joint, ball, m.jnt_qposadr[joint[ball], None] + np.arange(4),
                      m.jnt_dofadr[joint[ball], None] + np.arange(3), scalar,
                      m.jnt_qposadr[joint[scalar]], m.jnt_dofadr[joint[scalar]], np.arange(scalar.size) % 2)


def slots(m):
    return m.cache('constraint_limit_joint.slots', lambda: _build(m))
