"""Binds hinge and slide joints of the model to tgs_joint_motor_budget and updates qvel."""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates


def run(sim, qpos, qvel, qLD, qLDiagInv, *, joints, target_pos, target_speed, kp, kd, max_force, substeps,
        iterations):
    """Drive the joints ``joints`` (one motor each, ``(M,)`` joint ids) before the step, writing only ``qvel``.

    The operator's coordinates are the driven joints; its inverse mass is the block of ``M^-1`` on
    those degrees of freedom, from the factored mass matrix of the last computed positions (``qLD``,
    ``qLDiagInv``), so driven joints of one chain stay coupled. Stops are the joint ranges of limited
    joints. Motor parameters broadcast to ``(nenv, M)``. The step advances the positions, so the
    operator's positions are not written. Returns the new ``qvel`` with the operator's
    ``JointMotorStep``.
    """
    dtype = qvel.dtype
    model = sim._model.cast(dtype)
    joints = np.asarray(joints)
    used = np.unique(joints)
    qpos_address, dof_address = _coordinates.scalar_joints(model, used, 'tgs_joint_motor_budget')
    jacobian = np.zeros((len(joints), len(used)), dtype)
    jacobian[np.arange(len(joints)), np.searchsorted(used, joints)] = 1
    limited = np.asarray(model.jnt_limited, bool)[joints]
    limits = np.where(limited[:, None], model.jnt_range[joints], np.array([-np.inf, np.inf], dtype))
    inv_mass = _coordinates.inverse_mass(model, qLD, qLDiagInv, dof_address, 'tgs_joint_motor_budget',
                                         sim)
    result = ops.reference('tgs_joint_motor_budget')(
        qpos[:, qpos_address], qvel[:, dof_address], inv_mass, jacobian,
        target_pos, target_speed, kp, kd, max_force, limits, model.opt.timestep, int(substeps), int(iterations))
    velocity = qvel.copy()
    velocity[:, dof_address] = result.qvel
    return {'qvel': velocity, 'step': result}
