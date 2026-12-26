"""Fixed-budget adaptive elastic stepping on a shared reference mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core.fem_budgeted_substeps.static import BINDING as BINDING
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_stable_step.reference import fem_stable_step


class FemBudgetedSubsteps(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    external_impulse: np.ndarray
    substeps: np.ndarray
    actual_dt: np.ndarray
    remaining_dt: np.ndarray
    insufficient_budget: np.ndarray
    blocked: np.ndarray
    complete: np.ndarray


def fem_budgeted_substeps(
    reference, tets, position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed,
    dt, max_substeps, safety=1.0,
) -> FemBudgetedSubsteps:
    """Take at most max_substeps rounds, recomputing the wave limit at each entry.

    Mesh, Lamé coefficients and viscosities are shared as in fem_elastic_step.
    Density and valid broadcast to (env, tet), fixed to (env, node), dt to
    (env,). Continuous acceleration is held constant; external_impulse integrates
    its consistent nodal load, including fixed supports, before reactions.
    Empty, degenerate or invalid active sets block pending work. Resume with
    the returned position, velocity and remaining_dt; diagnostics are per call.
    """
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)) or max_substeps < 0:
        raise ValueError('expected a nonnegative integer substep budget')
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1:] != reference.shape:
        raise ValueError('expected position (env, node, 3) and reference (node, 3)')
    if velocity.shape != position.shape or acceleration.shape != position.shape:
        raise ValueError('expected matching position, velocity and acceleration')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        value.dtype != dtype for value in (reference, velocity, acceleration, lame_lambda, lame_mu, bulk, shear)
    ):
        raise TypeError('coordinates, velocities, accelerations and materials must share float32 or float64 dtype')
    if any(value.shape != (len(tets),) for value in (lame_lambda, lame_mu, bulk, shear)):
        raise ValueError('expected one material coefficient per tetrahedron')
    nenv = len(position)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    valid = np.broadcast_to(valid, (nenv, len(tets)))
    if fixed.dtype != np.bool_ or valid.dtype != np.bool_:
        raise TypeError('expected boolean fixed and valid masks')
    density = np.broadcast_to(np.asarray(density, dtype=dtype), valid.shape)
    requested = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    remaining = requested.copy()
    safety = np.asarray(safety, dtype=dtype)
    if safety.ndim or not 0 < safety <= 1 or not np.all(np.isfinite(remaining) & (remaining >= 0)):
        raise ValueError('expected safety in (0, 1] and finite nonnegative dt')

    position, velocity = position.copy(), velocity.copy()
    impulse = np.zeros_like(position)
    elapsed = np.zeros_like(remaining)
    count = np.zeros(nenv, dtype=np.int64)
    blocked = np.zeros(nenv, dtype=bool)
    for _ in range(max_substeps):
        pending = (remaining > 0) & ~blocked
        if not pending.any():
            break
        plan = fem_stable_step(
            position, tets, density, lame_lambda, lame_mu, valid & pending[:, None], remaining, 1, safety,
        )
        step = plan.actual_dt
        blocked |= pending & (step == 0)
        moving = step > 0
        if not moving.any():
            break
        duration = step[moving, None]
        result = fem_elastic_step(
            reference, tets, position[moving], velocity[moving], lame_lambda, lame_mu, bulk, shear,
            density[moving], acceleration[moving], valid[moving], fixed[moving], duration,
        )
        position[moving] = result.nodal.position
        velocity[moving] = result.nodal.velocity
        impulse[moving] += result.mass_load.nodal_load * duration[..., None]
        count += moving
        elapsed += step
        remaining -= step
        finished = (remaining == 0) | (elapsed >= requested)
        remaining[finished] = 0
        elapsed[finished] = requested[finished]

    complete = remaining == 0
    return FemBudgetedSubsteps(
        position, velocity, impulse, count, elapsed, remaining, ~complete & ~blocked, blocked, complete,
    )
