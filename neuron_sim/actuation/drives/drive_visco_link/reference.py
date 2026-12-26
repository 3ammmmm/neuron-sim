"""Bilateral generalized Maxwell transmissions with prescribed endpoint motion."""

from typing import NamedTuple

import numpy as np


class ViscoLinkResult(NamedTuple):
    branch_strain: np.ndarray
    drive_force: np.ndarray
    load_force: np.ndarray
    stored_energy: np.ndarray
    dissipated_energy: np.ndarray


def step(drive_position, load_position, drive_velocity, load_velocity, stiffness, branch_stiffness,
         relaxation_time, timestep, branch_strain=None, *, enabled=True, reset=False) -> ViscoLinkResult:
    """Advance from start positions at constant velocities for one scalar timestep.

    Endpoints are (nenv, nu); equilibrium stiffness broadcasts to (nu,),
    branch stiffness is (nu, nbranch), and times broadcast to that shape.
    Use the drive position precision. Feed back branch_strain (nenv, nu, nbranch),
    the signed elastic extension of each Maxwell spring, in position units.
    None or a per-environment reset preloads all springs with drive minus load
    position (zero dashpot extension); pass explicit zeros for relaxed branches.
    Disabled or zero-stiffness branches freeze after initialization and contribute
    nothing. enabled broadcasts to the state shape. Only active times must be positive.

    Each strain obeys dz/dt = drive_velocity - load_velocity - z/tau.
    Forces and stored energy are end values; dissipation integrates k*z²/tau
    over this step, excluding any change from resetting or switching branches.
    Completing the square gives loss/k = (1-exp(-2r))/2 * (z0+p*target)²
    + (r-2p)*target², where r=dt/tau and p=tanh(r/2). The cubic residual
    uses its small-r expansion to avoid subtracting nearly equal terms.
    """
    dtype = drive_position.dtype
    if drive_position.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 drive positions')
    nenv, nu = drive_position.shape
    if any(field.shape != drive_position.shape or field.dtype != dtype
           for field in (load_position, drive_velocity, load_velocity)):
        raise ValueError('endpoint shapes and dtypes must match')
    spring = np.broadcast_to(np.asarray(stiffness, dtype=dtype), (nu,))
    branch = np.asarray(branch_stiffness, dtype=dtype)
    if branch.ndim != 2 or branch.shape[0] != nu:
        raise ValueError('expected (nu, nbranch) branch stiffness')
    if any(np.any(value < 0) or not np.isfinite(value).all() for value in (spring, branch)):
        raise ValueError('expected finite nonnegative stiffness')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    shape = (nenv, *branch.shape)
    enabled = np.broadcast_to(enabled, shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset masks')
    active = enabled & (branch > 0)
    times = np.broadcast_to(np.asarray(relaxation_time, dtype=dtype), branch.shape)
    tau = np.where(active, times, 1)
    if np.any(tau <= 0) or not np.isfinite(tau).all():
        raise ValueError('active branches require finite positive relaxation times')

    stretch = drive_position - load_position
    velocity = drive_velocity - load_velocity
    preload = np.broadcast_to(stretch[..., None], shape)
    if branch_strain is None:
        start = preload
    else:
        if branch_strain.shape != shape or branch_strain.dtype != dtype:
            raise ValueError('expected matching (nenv, nu, nbranch) branch strain')
        start = np.where(reset[:, None, None], preload, branch_strain)
    initial = np.where(active, start, 0)
    target = np.where(active, velocity[..., None] * tau, 0)
    ratio = dt / tau
    end = initial * np.exp(-ratio) - target * np.expm1(-ratio)
    state = np.where(active & (dt > 0), end, start)
    extension = stretch + dt * velocity
    force = spring * extension + np.sum(branch * end, axis=-1)
    stored = 0.5 * (spring * extension**2 + np.sum(branch * end**2, axis=-1))

    half_decay = np.tanh(0.5 * ratio)
    weight = -0.5 * np.expm1(-2 * ratio)
    residual = ratio - 2 * half_decay
    small = np.minimum(ratio, 0.05)
    square = small**2
    series = small**3 * (1/12 + square * (-1/120 + square * (17/20160 - square * 31/362880)))
    residual = np.where(ratio < 0.05, series, residual)
    loss = weight * (initial + half_decay * target)**2 + residual * target**2
    return ViscoLinkResult(state, -force, force, stored, np.sum(branch * loss, axis=-1))
