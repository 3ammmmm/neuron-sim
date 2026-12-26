# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Cached transmission groups, joint addresses and relative-site DoF masks."""

import numpy as np

from neuron_sim.runtime.tree import type_groups
from neuron_sim.types import Binding, JointType, TrnType

BINDING = Binding(
    "transmission",
    ("qpos", "ten_length", "ten_J", "site_xpos", "site_xmat", "xquat", "cdof", "subtree_com"),
    ("actuator_length", "actuator_moment"),
)


def _readonly(values):
    values.flags.writeable = False
    return values


def _site_dof_mask(m):
    mask = np.ones((m.nu, m.nv), dtype=bool)
    relative = (m.actuator_trntype == TrnType.SITE) & (m.actuator_trnid[:, 1] >= 0)
    for actuator in np.flatnonzero(relative):
        bodies = m.body_weldid[m.site_bodyid[m.actuator_trnid[actuator]]]
        first, second = m.body_dofadr[bodies] + m.body_dofnum[bodies] - 1
        if first < 0 or second < 0:
            continue
        while first != second and first >= 0 and second >= 0:
            if first < second:
                second = m.dof_parentid[second]
            else:
                first = m.dof_parentid[first]
        if first != second:
            continue
        while first >= 0:
            mask[actuator, first] = False
            first = m.dof_parentid[first]
    return _readonly(mask)


def tables(m):
    """Return immutable group indices and masks shared with kernel builds."""
    def build():
        supported = (TrnType.JOINT, TrnType.JOINTINPARENT, TrnType.TENDON, TrnType.SITE)
        unsupported = np.setdiff1d(m.actuator_trntype, supported)
        if unsupported.size:
            raise NotImplementedError(f"transmission: unsupported actuator_trntype {unsupported.tolist()}")
        groups = []
        for key, ids in type_groups(m, "u").items():
            transmission, joint_type, no_refsite = key[3:6]
            targets = _readonly(m.actuator_trnid[ids, 0])
            qids = dofs = None
            if transmission in (TrnType.JOINT, TrnType.JOINTINPARENT):
                widths = {JointType.FREE: (7, 6), JointType.BALL: (4, 3),
                          JointType.SLIDE: (1, 1), JointType.HINGE: (1, 1)}
                if joint_type not in widths:
                    raise NotImplementedError(f"transmission: unsupported jnt_type {joint_type}")
                nq, nv = widths[joint_type]
                qids = _readonly(m.jnt_qposadr[targets, None] + np.arange(nq))
                dofs = _readonly(m.jnt_dofadr[targets, None] + np.arange(nv))
            groups.append((transmission, joint_type, no_refsite, ids, targets, qids, dofs))
        return tuple(groups), _site_dof_mask(m)

    return m.cache(("transmission", "tables"), build)
