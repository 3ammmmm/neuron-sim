"""Project merged rigid-side reaction impulses without committing a step."""

import numpy as np

from neuron_sim.coupling.exchange.coupling_generalized_load.static import BINDING as BINDING
from neuron_sim.coupling.exchange.coupling_generalized_load.static import Projection
from neuron_sim.primitives.support.static import body_dof_mask


def run(model, cdof, subtree_com, body_id, source_id, linear_impulse, angular_impulse,
        reference_point, dt, valid, fixed=False, kinematic=False):
    """Use entry cdof (E,V,6) and subtree_com (E,B,3) from com_pos.

    Each valid (E,S) slot names one distinct body per environment and a
    nonnegative source. World vectors (E,S,3) give the impulse on that body
    and its moment about reference_point. dt is the common interval length
    per environment (scalar or E). Fixed/kinematic masks are slot-local.
    Validity denotes a response path, even for zero or cancelling loads.
    Unprojected slot IDs are -1. No user force is read or written.
    """
    nenv, slots = body_id.shape
    shape = (nenv, slots)
    if body_id.dtype.kind != 'i' or source_id.dtype.kind != 'i' or source_id.shape != shape:
        raise ValueError('expected integer body_id and source_id per slot')
    if valid.shape != shape or valid.dtype != np.bool_:
        raise ValueError('expected boolean valid per slot')
    if cdof.shape != (nenv, model.nv, 6) or subtree_com.shape != (nenv, model.nbody, 3):
        raise ValueError('invalid kinematic snapshot shape')
    vectors = (linear_impulse, angular_impulse, reference_point)
    if any(vector.shape != (*shape, 3) for vector in vectors):
        raise ValueError('expected xyz per slot')
    dtype = cdof.dtype
    if dtype not in (np.float32, np.float64) or any(array.dtype != dtype for array in (*vectors, subtree_com)):
        raise TypeError('use one floating precision for kinematics and impulses')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('dt must be finite and positive')
    bodies = body_id[valid]
    if np.any((bodies < 0) | (bodies >= model.nbody)) or np.any(source_id[valid] < 0):
        raise ValueError('invalid body or source identity')
    chains = body_dof_mask(model)
    seen = np.zeros((nenv, model.nbody), dtype=bool)
    seen[np.nonzero(valid)[0], bodies] = True
    if seen.sum() != bodies.size:
        raise ValueError('merge impulses by body before projection')

    projected = valid.copy()
    projected &= ~np.asarray(fixed, dtype=bool)
    projected &= ~np.asarray(kinematic, dtype=bool)
    projected[valid] &= chains.any(axis=1)[bodies]
    env, slot = np.nonzero(projected)
    root = model.body_rootid[body_id[env, slot]]
    arm = reference_point[env, slot] - subtree_com[env, root]
    impulse = linear_impulse[env, slot]
    moment = angular_impulse[env, slot] + np.cross(arm, impulse)
    row, dof = np.nonzero(chains[body_id[env, slot]])
    env = env[row]
    axis = cdof[env, dof]
    work = (axis[:, :3] * moment[row] + axis[:, 3:] * impulse[row]).sum(axis=1)
    generalized = np.zeros((nenv, model.nv), dtype=dtype)
    np.add.at(generalized, (env, dof), work)
    dof_valid = np.zeros_like(generalized, dtype=bool)
    dof_valid[env, dof] = True
    return Projection(generalized / dt[:, None], dof_valid, projected,
                      np.where(projected, body_id, -1), np.where(projected, source_id, -1))
