"""Static preload for linear series-elastic transmissions."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.pd_actuator_allocation.reference import _allocate


class PreloadState(NamedTuple):
    rotor_position: np.ndarray
    rotor_velocity: np.ndarray
    deflection: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    unbalanced: np.ndarray
    energy: np.ndarray


def drive_preload_balance(state, qpos, target, actuator_moment, stiffness, *, force_min=0,
                          force_max=np.inf, env_ids=None):
    """Return a new PreloadState and (E,) commit mask, without changing inputs.

    qpos and desired drive load target are (E, nv). Signed linear transmission
    J broadcasts to (E, nu, nv); stiffness and force bounds to (E, nu).
    Default drives pull only. Zero stiffness implies zero force and stretch.
    The first four state fields are (E, nu), the next two (E, nv), energy (E,).
    At rest rotor_position = J qpos + deflection, rotor_velocity = 0.

    Use the bounded PD allocator's 4*nu+1 face iterations to minimize the
    norm of target - J.T force, then stored energy sum(force**2 / (2*k)).
    None selects all environments; duplicate ids commit once.
    """
    if qpos.ndim != 2 or qpos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 qpos of shape (E, nv)')
    nenv, nv = qpos.shape
    dtype = qpos.dtype
    drive_shape = state.actuator_force.shape
    if len(drive_shape) != 2 or drive_shape[0] != nenv:
        raise ValueError('expected (E, nu) actuator_force')
    shapes = (drive_shape,) * 4 + (qpos.shape,) * 2 + ((nenv,),)
    for field, shape in zip(state, shapes, strict=True):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError(f'expected {dtype} state field of shape {shape}')
    if target.shape != qpos.shape or target.dtype != dtype:
        raise ValueError('target must match qpos')

    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError('expected a one-dimensional integer sequence')
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError('env_ids out of range')
    selected = np.zeros(nenv, dtype=bool)
    selected[ids.astype(np.intp, copy=False)] = True
    result = PreloadState(*(field.copy() for field in state))
    if not selected.any():
        return result, selected

    moment = np.broadcast_to(np.asarray(actuator_moment, dtype), (*drive_shape, nv))[selected]
    spring, lower, upper = (
        np.broadcast_to(np.asarray(value, dtype), drive_shape)[selected]
        for value in (stiffness, force_min, force_max)
    )
    position, load = qpos[selected], target[selected]
    if not all(np.isfinite(field).all() for field in (moment, position, load, spring)) or np.any(spring < 0):
        raise ValueError('expected finite inputs and nonnegative stiffness')
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError('invalid force bounds')
    passive = spring == 0
    if np.any(passive & ((lower > 0) | (upper < 0))):
        raise ValueError('zero stiffness requires zero to be admissible')
    lower[passive] = upper[passive] = 0
    compliance = 1 / np.where(passive, 1, spring)
    force = _allocate(moment, load, compliance, lower, upper)
    stretch = force * compliance
    actual = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    result.rotor_position[selected] = (moment @ position[..., None])[..., 0] + stretch
    result.rotor_velocity[selected] = 0
    result.deflection[selected] = stretch
    result.actuator_force[selected] = force
    result.qfrc_actuator[selected] = actual
    result.unbalanced[selected] = load - actual
    result.energy[selected] = (force * stretch).sum(axis=1) / 2
    return result, selected
