"""Fixed-sweep TGS for polynomial equalities between scalar joints."""

from typing import NamedTuple

import numpy as np


class PolynomialJointTrace(NamedTuple):
    error: np.ndarray
    derivative: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray


def tgs_polynomial_joint(qpos, qvel, inv_mass, joint_ids, polycoef, timestep, substeps, iterations,
                         max_impulse=np.inf, eq_active=True, qpos0=0) -> PolynomialJointTrace:
    """Solve (q1-ref1) - P(q2-ref2) = 0, sweeping rows in input order.

    States are (env, dof); diagonal inverse masses and references broadcast
    to that shape. joint_ids is (row, 2); ascending coefficients broadcast
    to (env, row, 5), caps and enable flags to (env, row).

    Histories append a substep axis. Row error, P' and J M^-1 J^T are
    sampled at entry, signed impulse and both states at exit. Disabled rows
    report zeros. Each substep starts with zero accumulated impulse.
    """
    dtype = qpos.dtype
    if qpos.ndim != 2 or qvel.shape != qpos.shape or qvel.dtype != dtype or dtype not in (np.float32, np.float64):
        raise ValueError('expected matching (env, dof) float32 or float64 states')
    pairs = np.asarray(joint_ids)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer joint pairs')
    first, second = pairs.T
    if np.any((pairs < 0) | (pairs >= qpos.shape[1])) or np.any(first == second):
        raise ValueError('each row needs distinct in-range joints')
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substep and sweep counts')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    shape = (len(qpos), len(pairs))
    mass_inv = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), qpos.shape)
    reference = np.broadcast_to(np.asarray(qpos0, dtype=dtype), qpos.shape)
    cap = np.broadcast_to(np.asarray(max_impulse, dtype=dtype), shape)
    active = np.broadcast_to(np.asarray(eq_active, dtype=bool), shape)
    if not np.all(np.isfinite(mass_inv) & (mass_inv >= 0)) or not np.all(cap >= 0):
        raise ValueError('expected finite nonnegative inverse masses and nonnegative impulse caps')
    coeff = np.broadcast_to(np.asarray(polycoef, dtype=dtype), (*shape, 5))
    constant, linear, quadratic, cubic, quartic = np.moveaxis(coeff, -1, 0)
    weight1, weight2 = mass_inv[:, first], mass_inv[:, second]
    position, velocity = qpos.copy(), qvel.copy()
    errors, derivatives, responses, impulses = (np.empty((*shape, substeps), dtype=dtype) for _ in range(4))
    positions, velocities = (np.empty((*qpos.shape, substeps), dtype=dtype) for _ in range(2))
    for step in range(substeps):
        offset = position - reference
        argument = offset[:, second]
        value = constant + argument * (linear + argument * (quadratic + argument * (cubic + argument * quartic)))
        slope = linear + argument * (2 * quadratic + argument * (3 * cubic + argument * 4 * quartic))
        error = np.where(active, offset[:, first] - value, 0)
        slope = np.where(active, slope, 0)
        direction2 = -weight2 * slope
        response = np.where(active, weight1 - slope * direction2, 0)
        target = -error / duration
        total = np.zeros_like(error)
        for _ in range(iterations):
            for row, (left, right) in enumerate(pairs):
                speed = velocity[:, left] - slope[:, row] * velocity[:, right]
                diagonal = response[:, row]
                delta = np.divide(target[:, row] - speed, diagonal, out=np.zeros_like(speed), where=diagonal > 0)
                previous = total[:, row]
                updated = np.clip(previous + delta, -cap[:, row], cap[:, row])
                change = updated - previous
                velocity[:, left] += weight1[:, row] * change
                velocity[:, right] += direction2[:, row] * change
                total[:, row] = updated
        position += duration * velocity
        errors[..., step], derivatives[..., step] = error, slope
        responses[..., step], impulses[..., step] = response, total
        positions[..., step], velocities[..., step] = position, velocity
    return PolynomialJointTrace(errors, derivatives, responses, impulses, positions, velocities)
