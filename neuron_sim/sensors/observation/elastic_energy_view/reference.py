"""Batched linear spring energy and engaged damper losses."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import DisableBit, JointType


class ElasticEnergyView(NamedTuple):
    extension: np.ndarray
    elastic_force: np.ndarray
    energy: np.ndarray
    dissipation_rate: np.ndarray
    dissipated: np.ndarray
    group_energy: np.ndarray
    group_dissipation_rate: np.ndarray
    group_dissipated: np.ndarray


def elastic_energy_view(model, data, dt, *, side=0, group_ids=None, history=None, reset=None):
    """Sample scalar joints in model order followed by tendons in tendon order.

    Joint rest intervals collapse to qpos_spring. Side is scalar or per
    element: 0 bilateral, +1 tension only, -1 compression only. The closed
    slack interval and excluded side disengage both spring and damper.
    Forces are restoring forces in length coordinates, not generalized forces.

    Pass the previous (nenv, nelement) dissipated array as history. A boolean
    reset vector clears selected histories before integrating the current
    rate over scalar or per-environment dt. Group IDs are dense from zero;
    by default all elements share one group. No inputs are modified.
    """
    dtype = data.dtype
    joints = np.flatnonzero(np.isin(model.jnt_type, (JointType.HINGE, JointType.SLIDE)))
    positions = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    length = np.concatenate((data.qpos[:, positions], data.ten_length), axis=1)
    velocity = np.concatenate((data.qvel[:, dofs], data.ten_velocity), axis=1)
    nenv, count = length.shape
    reference = model.qpos_spring[positions]
    lower, upper = model.tendon_lengthspring.T
    lower = np.concatenate((reference, lower), dtype=dtype)
    upper = np.concatenate((reference, upper), dtype=dtype)
    stiffness = np.concatenate((model.jnt_stiffness[joints], model.tendon_stiffness), dtype=dtype)
    damping = np.concatenate((model.dof_damping[dofs], model.tendon_damping), dtype=dtype)
    if model.opt.disableflags & DisableBit.SPRING:
        stiffness.fill(0)
    if model.opt.disableflags & DisableBit.DAMPER:
        damping.fill(0)

    side = np.broadcast_to(side, (count,))
    if not np.all(np.isin(side, (-1, 0, 1))):
        raise ValueError('side must be -1, 0 or 1')
    groups = np.zeros(count, dtype=np.intp) if group_ids is None else np.asarray(group_ids)
    unique = np.unique(groups)
    if groups.shape != (count,) or groups.dtype.kind not in 'iu' or not np.array_equal(unique, np.arange(unique.size)):
        raise ValueError('expected one dense zero-based group ID per element')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('dt must be finite and nonnegative')
    previous = np.zeros_like(length) if history is None else np.asarray(history)
    if previous.shape != length.shape or previous.dtype != dtype:
        raise ValueError('history must match element shape and precision')
    if reset is not None:
        reset = np.asarray(reset)
        if reset.shape != (nenv,) or reset.dtype != np.bool_:
            raise ValueError('reset must be a boolean vector over environments')
        previous = np.where(reset[:, None], 0, previous)

    extension = np.where((length > upper) & (side >= 0), length - upper, 0)
    extension = np.where((length < lower) & (side <= 0), length - lower, extension)
    engaged = extension != 0
    force = np.where(engaged & (stiffness != 0), -stiffness * extension, 0)
    energy = 0.5 * stiffness * extension * extension
    speed = np.where(engaged & (damping != 0), velocity, 0)
    rate = damping * speed * speed
    dissipated = previous + rate * step[:, None]

    def aggregate(values):
        totals = np.zeros((nenv, unique.size), dtype=dtype)
        np.add.at(totals.T, groups, values.T)
        return totals

    return ElasticEnergyView(extension, force, energy, rate, dissipated,
                             aggregate(energy), aggregate(rate), aggregate(dissipated))
