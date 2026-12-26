"""Per-environment SPH stability bounds and uniform substep allocation."""

import numpy as np


def sph_step_budget(smoothing_length, sound_speed, relative_speed, acceleration,
                    kinematic_viscosity, valid, dt, max_substeps):
    """Plan a full interval without relaxing the stability limit to meet a budget.

    Smoothing length (E,N) sets precision. Speeds, acceleration magnitude and
    kinematic viscosity broadcast to (E,N); valid has that exact shape. The
    three particle bounds use safety factors 1/4, 1/4 and 1/8 respectively.
    Disabled particles and zero denominators impose no bound (+inf).

    dt is scalar or (E,). An empty environment takes no steps; an active
    unconstrained one takes a single step for positive dt. All steps have
    duration substep_dt. max_substeps is advisory, not a truncation cap.
    """
    length = np.asarray(smoothing_length)
    valid = np.asarray(valid, dtype=bool)
    if length.ndim != 2 or length.shape != valid.shape or length.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 smoothing_length and matching valid (E,N)')
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)) or max_substeps < 0:
        raise ValueError('max_substeps must be a nonnegative integer')
    dtype = length.dtype
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), length.shape[:1])
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('dt must be finite and nonnegative')

    def magnitude(field):
        values = np.broadcast_to(np.asarray(field, dtype=dtype), length.shape)
        values = np.where(valid, values, 0)
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('active particle inputs must be finite and nonnegative')
        return values

    length = magnitude(length)
    if np.any(valid & (length == 0)):
        raise ValueError('active smoothing lengths must be positive')

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full_like(length, np.inf), where=denominator > 0)

    acoustic = 0.25 * ratio(length, magnitude(sound_speed) + magnitude(relative_speed))
    force = 0.25 * np.sqrt(ratio(length, magnitude(acceleration)))
    viscous = 0.125 * ratio(length * length, magnitude(kinematic_viscosity))
    limit = np.minimum(np.minimum(acoustic, force), viscous).min(axis=1, initial=np.inf)
    active = valid.any(axis=1)
    requested = np.where(active, dt, 0)
    count = np.ceil(requested / limit)
    if np.any(count >= 2**63):
        raise OverflowError('substep count exceeds int64')
    count = np.maximum(count.astype(np.int64), requested > 0)
    duration = requested / np.maximum(count, 1).astype(dtype)
    too_long = duration > limit
    count[too_long] += 1
    duration[too_long] = requested[too_long] / count[too_long].astype(dtype)
    return dict(acoustic_dt=acoustic, acceleration_dt=force, viscous_dt=viscous,
                dt_limit=limit, has_particles=active, substeps=count, substep_dt=duration,
                over_budget=count > max_substeps)
