"""Box-constrained redistribution of mass in independent rigid-body groups."""

import numpy as np


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _walk(matrix, lower, upper, point, target=None):
    """Minimize constraint residual first, then distance on the feasible faces."""
    size = point.shape[1]
    axes = np.arange(size)
    fixed = lower == upper
    active = fixed.copy()
    done = np.zeros((len(point), 1), dtype=bool)
    eps = 8 * np.finfo(point.dtype).eps
    for _ in range(8 * size + 1):
        if done.all():
            break
        free = matrix * (~active[:, None, :])
        inverse = np.linalg.pinv(free, rcond=eps)
        origin = point if target is None else np.where(active, point, target)
        correction = _mv(inverse, _mv(matrix, origin))
        trial = np.where(active, point, origin - correction)
        clipped = np.clip(trial, lower, upper)
        outside = (abs(trial - clipped) > eps * (1 + abs(clipped))) & ~done
        fraction = np.full_like(point, np.inf)
        np.divide(clipped - point, trial - point, out=fraction, where=outside)
        hit = outside.any(axis=1, keepdims=True)
        block = hit & (axes == fraction.argmin(axis=1, keepdims=True))
        step = np.minimum(1, fraction.min(axis=1, keepdims=True))
        moved = np.clip(point + step * (trial - point), lower, upper)
        point = np.where(done, point, np.where(hit & ~block, moved, clipped))

        if target is None:
            gradient = _mv(matrix.T, _mv(matrix, point))
        else:
            dual = _mv(inverse.swapaxes(1, 2), correction)
            gradient = point - target + _mv(matrix.T, dual)
        gain = np.where(point == lower, -gradient, gradient)
        improving = gain > eps * (1 + abs(point))
        score = np.where(active & ~fixed & ~hit & ~done & improving, gain, 0)
        release = (score > 0) & (axes == score.argmax(axis=1, keepdims=True))
        active = (active | block) & ~release
        done |= ~hit & ~release.any(axis=1, keepdims=True)
    return point, done[:, 0]


def _project(mass, positions, axes, delta, lower, upper):
    coordinates = positions[:, axes].T
    offsets = coordinates - coordinates[:, :1]
    scale = np.max(abs(offsets), axis=1, keepdims=True)
    matrix = np.vstack((np.ones_like(mass), offsets / np.where(scale > 0, scale, 1)))
    low, high = lower - mass, upper - mass
    start = np.clip(np.zeros_like(delta), low, high)
    feasible = (low.sum(axis=1) <= 0) & (high.sum(axis=1) >= 0)
    if start.any():
        start, converged = _walk(matrix, low, high, start)
        feasible &= converged
    change, done = _walk(matrix, low, high, start, delta)
    result = np.clip(mass + change, lower, upper)
    result = np.where(change == low, lower, np.where(change == high, upper, result))
    residual = abs(_mv(matrix, result - mass))
    bound = 16 * np.finfo(mass.dtype).eps * (1 + _mv(abs(matrix), result + mass))
    return result, feasible & done & (residual <= bound).all(axis=1)


def body_mass_redistribution(body_mass, body_ipos, body_inertia, *, group, mass_delta, lower, upper,
                             preserve_com=False, selected=None, current=None):
    """Return (parameters, bad) for independent resets from a shared baseline.

    group (B,) indexes groups 0..G-1. Positions (B,3) share a frame within
    each group. preserve_com is a bool, (G,) or (G,3) mask of first moments.
    Project additive mass_delta (E,B) in Euclidean norm, preserving group mass
    with absolute mass bounds (B,) or (E,B). Equal bounds pin a mass; zero
    baseline masses must stay zero. Inertia is central, (B,3) or (B,3,3).

    Real inputs share float32 or float64 precision. Unselected and rejected
    environments retain current (batched body_mass and body_inertia), or the
    baseline if omitted. Positions are unchanged and not returned.
    """
    dtype = body_mass.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    nbody = len(body_mass)
    nenv = len(mass_delta)
    batch = (nenv, nbody)
    if (body_mass.shape != (nbody,) or body_ipos.shape != (nbody, 3)
            or body_inertia.shape not in ((nbody, 3), (nbody, 3, 3)) or mass_delta.shape != batch
            or any(value.shape not in ((nbody,), batch) for value in (lower, upper))
            or any(value.dtype != dtype for value in (body_ipos, body_inertia, mass_delta, lower, upper))):
        raise ValueError('invalid real array shape or dtype')
    if (not all(np.isfinite(value).all() for value in (body_mass, body_ipos, body_inertia))
            or (body_mass < 0).any() or body_inertia[body_mass == 0].any()):
        raise ValueError('invalid shared inertial parameters')
    if group.shape != (nbody,) or group.dtype.kind not in 'iu' or (group < 0).any():
        raise ValueError('expected nonnegative integer group ids')
    groups = np.unique(group)
    if not np.array_equal(groups, np.arange(len(groups))):
        raise ValueError('group ids must be contiguous from zero')
    preserve = np.asarray(preserve_com)
    if preserve.dtype != bool or preserve.shape not in ((), groups.shape, (len(groups), 3)):
        raise ValueError('invalid preserve_com mask')
    axes = np.broadcast_to(preserve[:, None] if preserve.ndim == 1 else preserve, (len(groups), 3))
    if selected is None:
        selected = np.ones(nenv, dtype=bool)
    if selected.shape != (nenv,) or selected.dtype != bool:
        raise ValueError('expected boolean selected mask')

    lower, upper = np.broadcast_to(lower, batch), np.broadcast_to(upper, batch)
    valid = np.isfinite(mass_delta) & np.isfinite(lower) & np.isfinite(upper) & (lower >= 0) & (lower <= upper)
    valid &= (body_mass > 0) | (lower == 0)
    ok = selected & valid.all(axis=1)
    mass = np.broadcast_to(body_mass, batch).copy()
    with np.errstate(over='ignore', invalid='ignore'):
        for index in groups:
            members = group == index
            slot = np.ix_(ok, members)
            base = body_mass[members]
            values, feasible = _project(base, body_ipos[members], axes[index], mass_delta[slot],
                                        lower[slot], np.where(base == 0, 0, upper[slot]))
            mass[slot] = values
            ok[ok] = feasible
        ratio = np.divide(mass, body_mass, out=np.ones_like(mass), where=body_mass > 0)
        inertia = body_inertia * ratio.reshape(batch + (1,) * (body_inertia.ndim - 1))
        ok &= np.isfinite(inertia).all(axis=tuple(range(1, inertia.ndim)))
    result = {}
    for name, base, value in (('body_mass', body_mass, mass), ('body_inertia', body_inertia, inertia)):
        source = np.broadcast_to(base, value.shape) if current is None else current[name]
        if source.shape != value.shape or source.dtype != dtype:
            raise ValueError(f'invalid current {name}')
        result[name] = source.copy()
        result[name][ok] = value[ok]
    return result, selected & ~ok
