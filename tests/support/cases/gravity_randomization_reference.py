"""Indexed gravity sampling from independent uniform variates."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import make_frame


def gravity_randomization(gravity0, *, samples=None, cone_angle=0, magnitude_range=None,
                          reference_axis=None, current=None, env_ids=None, restore=False):
    """Return gravity (E,3) and the boolean selection (E,), without modifying inputs.

    gravity0, current and samples are float32 or float64 (E,3) arrays of the
    same precision. Sample columns are cap area from the pole, azimuth in
    turns from make_frame's second row, and absolute magnitude quantile.
    cone_angle in radians, magnitude_range and reference_axis may be shared
    or per row. Only zero baselines need a nonzero reference_axis.

    None selects all environments; duplicates select once. Unselected rows
    retain current (default gravity0). Restore copies selected baselines
    exactly and does not require sampling parameters.
    """
    gravity0 = np.asarray(gravity0)
    dtype = gravity0.dtype
    if gravity0.ndim != 2 or gravity0.shape[1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 gravity0 of shape (E,3)')
    nenv = len(gravity0)
    current = gravity0 if current is None else np.asarray(current)
    if current.shape != gravity0.shape or current.dtype != dtype:
        raise ValueError('current must match gravity0')
    rows = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise TypeError('env_ids must be a one-dimensional integer sequence')
    if np.any(rows < 0) or np.any(rows >= nenv):
        raise IndexError('env_ids out of range')
    selected = np.zeros(nenv, dtype=bool)
    selected[rows.astype(np.intp, copy=False)] = True
    result = current.copy()
    base = gravity0[selected]
    if not np.isfinite(base).all():
        raise ValueError('nonfinite selected gravity0')
    if restore or not selected.any():
        result[selected] = base
        return result, selected

    samples = np.asarray(samples)
    if samples.shape != gravity0.shape or samples.dtype != dtype:
        raise ValueError('samples must match gravity0')
    unit = samples[selected]
    if not np.all((unit >= 0) & (unit <= 1)):
        raise ValueError('selected samples must be in [0,1]')
    area, turn, strength = unit.T
    angle = np.broadcast_to(np.asarray(cone_angle, dtype=dtype), (nenv,))[selected]
    pi = dtype.type(np.pi)
    if not np.all((angle >= 0) & (angle <= pi)):
        raise ValueError('cone_angle must be in [0,pi]')
    bounds = np.asarray(magnitude_range, dtype=dtype)
    if bounds.shape not in ((2,), (nenv, 2)):
        raise ValueError('expected magnitude_range of shape (2,) or (E,2)')
    bounds = np.broadcast_to(bounds, (nenv, 2))[selected]
    low, high = bounds.T
    if not np.isfinite(bounds).all() or np.any(low < 0) or np.any(low > high):
        raise ValueError('expected finite ordered nonnegative magnitude bounds')

    zero = ~np.any(base, axis=1)
    if zero.any():
        if reference_axis is None:
            raise ValueError('zero gravity requires reference_axis')
        reference = np.asarray(reference_axis, dtype=dtype)
        if reference.shape not in ((3,), gravity0.shape):
            raise ValueError('expected reference_axis of shape (3,) or (E,3)')
        reference = np.broadcast_to(reference, gravity0.shape)
        base[zero] = reference[selected][zero]
        if not np.isfinite(base).all() or not np.all(np.any(base, axis=1)):
            raise ValueError('expected finite nonzero reference_axis')
    frame = make_frame(base / np.max(np.abs(base), axis=1, keepdims=True))
    axis, first, second = frame.transpose(1, 0, 2)

    cap_height = 2 * np.sin(angle / 2) ** 2
    height = area * cap_height
    opposite = np.where(angle == pi, 0, 2 * np.cos(angle / 2) ** 2)
    radius = np.sqrt(height * (2 * (1 - area) + area * opposite))
    phi = (2 * pi) * np.where(turn > 0.5, turn - 1, turn)
    tangent = np.cos(phi)[:, None] * first + np.sin(phi)[:, None] * second
    direction = (1 - height)[:, None] * axis + radius[:, None] * tangent
    magnitude = np.where(strength == 1, high, low + strength * (high - low))
    result[selected] = magnitude[:, None] * direction
    return result, selected
