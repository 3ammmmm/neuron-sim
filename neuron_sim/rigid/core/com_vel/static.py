"""Cached body-level groups and joint DoF indices shared with kernel builds."""

import numpy as np

from neuron_sim.runtime.tree import body_groups, body_levels
from neuron_sim.types import Binding, JointType

BINDING = Binding(segment="com_vel", reads=("qvel", "cdof"), writes=("cvel", "cdof_dot"))


def _indices(values):
    result = np.asarray(values, dtype=np.int32)
    result.flags.writeable = False
    return result


def velocity_groups(m):
    """Map each level's first body id to (local body ids, joint blocks) groups."""

    def build():
        widths = {JointType.FREE: 6, JointType.BALL: 3, JointType.SLIDE: 1, JointType.HINGE: 1}
        levels = {}
        for level, groups in zip(body_levels(m), body_groups(m), strict=True):
            entries = []
            for types, bodies in groups.items():
                joints = []
                for offset, joint_type in enumerate(types):
                    if joint_type not in widths:
                        raise NotImplementedError(f"com_vel joint type {joint_type}")
                    addresses = m.jnt_dofadr[m.body_jntadr[bodies] + offset]
                    dofs = _indices(addresses[:, None] + np.arange(widths[joint_type]))
                    joints.append((joint_type, dofs))
                entries.append((_indices(np.searchsorted(level, bodies)), tuple(joints)))
            levels[int(level[0])] = tuple(entries)
        return levels

    return m.cache(("com_vel", "velocity_groups"), build)
