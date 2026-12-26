"""Fixed-budget TGS length limits on shared generalized velocities."""

from typing import NamedTuple

import numpy as np


class TransmissionLimitTrace(NamedTuple):
    actuator_length: np.ndarray
    actuator_velocity: np.ndarray
    qvel: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray


def tgs_transmission_limit(actuator_length, actuator_moment, qvel, inv_mass, lower, upper,
                           timestep, substeps, iterations, max_impulse=np.inf) -> TransmissionLimitTrace:
    """Sweep rows in input order, integrating once with each substep's exit velocity.

    Length (env, row), moment J (env, row, dof) and qvel (env, dof) share
    precision. Diagonal inverse masses broadcast to qvel; bounds and the
    nonnegative substep impulse cap broadcast to length. J is frozen for
    this call. Zero inverse mass preserves prescribed motion.

    Histories append a substep axis to each state. Response J M^-1 J^T
    (diagonal only) is constant, shape (env, row). Signed impulse starts
    at zero each substep: positive pushes at lower, negative at upper.
    Delta appends a further sweep axis and includes releases. Only these
    differences are applied, immediately, to the shared velocity.
    """
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64) or actuator_length.dtype != dtype or actuator_moment.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states and moments')
    if (qvel.ndim != 2 or actuator_length.ndim != 2 or len(qvel) != len(actuator_length)
            or actuator_moment.shape != (*actuator_length.shape, qvel.shape[1])):
        raise ValueError('incompatible length, moment and velocity shapes')
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer substep and iteration counts')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected finite positive scalar timestep')
    weights = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), qvel.shape)
    lower, upper, cap = (np.broadcast_to(np.asarray(value, dtype=dtype), actuator_length.shape)
                         for value in (lower, upper, max_impulse))
    if not np.all(np.isfinite(weights) & (weights >= 0)) or not np.all((lower <= upper) & (cap >= 0)):
        raise ValueError('expected ordered limits, nonnegative impulse caps and finite nonnegative inverse masses')

    direction = actuator_moment * weights[:, None, :]
    response = np.sum(actuator_moment * direction, axis=-1)
    effective = np.divide(1, response, out=np.zeros_like(response), where=response > 0)
    length, velocity = actuator_length.copy(), qvel.copy()
    shape = (*length.shape, substeps)
    lengths, speeds, impulse = (np.empty(shape, dtype=dtype) for _ in range(3))
    velocities = np.empty((*velocity.shape, substeps), dtype=dtype)
    delta = np.empty((*shape, iterations), dtype=dtype)
    for step in range(substeps):
        minimum = (lower - length) / duration
        maximum = (upper - length) / duration
        total = np.zeros_like(length)
        for sweep in range(iterations):
            for row in range(length.shape[1]):
                speed = np.sum(actuator_moment[:, row] * velocity, axis=-1)
                previous = total[:, row]
                free = speed - response[:, row] * previous
                correction = np.clip(free, minimum[:, row], maximum[:, row]) - free
                updated = np.clip(correction * effective[:, row], -cap[:, row], cap[:, row])
                change = updated - previous
                velocity += direction[:, row] * change[:, None]
                total[:, row] = updated
                delta[:, row, step, sweep] = change
        speed = np.sum(actuator_moment * velocity[:, None, :], axis=-1)
        length += duration * speed
        lengths[..., step], speeds[..., step] = length, speed
        velocities[..., step], impulse[..., step] = velocity, total
    return TransmissionLimitTrace(lengths, speeds, velocities, response, impulse, delta)
