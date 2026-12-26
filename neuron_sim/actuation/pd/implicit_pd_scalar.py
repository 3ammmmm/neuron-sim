"""One uncoupled, contact-free DoF with unsaturated implicit PD feedback."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_scalar",
    summary="One uncoupled, contact-free DoF with unsaturated implicit PD feedback.",
    reference=("step",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep):
    """Return (next_qpos, next_qvel, actuator_force) for scalars or broadcast batches.

    Both feedback errors use the end-of-step state, with targets held fixed.
    Positive qfrc_applied adds to actuator_force in the momentum balance;
    the returned actuator_force excludes that external load. Eliminating
    both states from the force equation avoids amplifying rounded end-state
    errors by large gains.
    """
    if np.any(np.asarray(inertia) <= 0) or np.any(np.asarray(timestep) <= 0):
        raise ValueError("inertia and timestep must be positive")
    if np.any(np.asarray(kp) < 0) or np.any(np.asarray(kd) < 0):
        raise ValueError("kp and kd must be nonnegative")

    effective_damping = kd + timestep * kp
    denominator = inertia + timestep * effective_damping
    position_error = target_qpos - qpos
    drive = kp * position_error + kd * target_qvel
    next_qvel = (inertia * qvel + timestep * (drive + qfrc_applied)) / denominator
    next_qpos = qpos + timestep * next_qvel

    free_feedback = kp * (position_error - timestep * qvel) + kd * (target_qvel - qvel)
    actuator_force = (inertia * free_feedback - timestep * effective_damping * qfrc_applied) / denominator
    return next_qpos, next_qvel, actuator_force
