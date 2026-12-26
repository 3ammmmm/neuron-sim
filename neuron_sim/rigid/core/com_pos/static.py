"""Cached joint-to-body and DoF tables shared with future com_pos kernels."""

import numpy as np

from neuron_sim.runtime.tree import type_groups
from neuron_sim.types import Binding, JointType

BINDING = Binding(
    segment="com_pos",
    reads=("xpos", "xipos", "ximat", "xmat", "xanchor", "xaxis"),
    writes=("subtree_com", "cinert", "cdof"),
)


def leaves(m):
    """Bodies whose subtree consists of the body itself."""
    def build():
        result = np.setdiff1d(np.arange(m.nbody, dtype=np.int32), m.body_parentid[1:])
        result.flags.writeable = False
        return result

    return m.cache(("com_pos", "leaves"), build)


def tables(m):
    """Return joint type, joint ids, body ids, root ids and grouped DoF ids."""
    def build():
        groups = []
        for kind, joints in type_groups(m, "joint").items():
            if kind not in (JointType.FREE, JointType.BALL, JointType.SLIDE, JointType.HINGE):
                raise NotImplementedError(f"com_pos: joint type {kind}")
            width = 6 if kind == JointType.FREE else 3 if kind == JointType.BALL else 1
            bodies = m.jnt_bodyid[joints]
            roots = m.body_rootid[bodies]
            dofs = m.jnt_dofadr[joints, None] + np.arange(width, dtype=np.int32)
            for array in (bodies, roots, dofs):
                array.flags.writeable = False
            groups.append((kind, joints, bodies, roots, dofs))
        return tuple(groups)

    return m.cache(("com_pos", "tables"), build)
