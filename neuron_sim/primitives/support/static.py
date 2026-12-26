"""Read-only, model-cached support tables shared by the reference functions and kernel builds."""

import numpy as np

from neuron_sim.types import JointType


def _readonly(values, dtype=np.int32):
    result = np.asarray(values, dtype=dtype)
    result.flags.writeable = False
    return result


def body_dof_mask(m):
    """Boolean (nbody, nv) table: DoF belongs to this body's ancestor chain."""
    def build():
        mask = np.zeros((m.nbody, m.nv), dtype=bool)
        for body in range(1, m.nbody):
            mask[body] = mask[m.body_parentid[body]]
            mask[body, m.dof_bodyid == body] = True
        return _readonly(mask, bool)

    return m.cache(("support", "body_dof_mask"), build)


def mass_indices(m):
    """CSR rows, columns, diagonal addresses and strict-lower addresses."""
    def build():
        rows = np.repeat(np.arange(m.nv, dtype=np.int32), m.M_rownnz)
        cols = m.M_colind.copy()
        diag = m.M_rowadr + m.M_rownnz - 1
        lower = np.flatnonzero(rows != cols)
        return tuple(_readonly(values) for values in (rows, cols, diag, lower))

    return m.cache(("support", "mass_indices"), build)


def quaternion_dofs(m):
    """Boolean (nv,) mask selecting ball and free-joint rotational DoFs."""
    def build():
        types = m.jnt_type[m.dof_jntid]
        starts = m.jnt_dofadr[m.dof_jntid]
        return _readonly(
            (types == JointType.BALL) | ((types == JointType.FREE) & (np.arange(m.nv) >= starts + 3)), bool
        )

    return m.cache(("support", "quaternion_dofs"), build)
