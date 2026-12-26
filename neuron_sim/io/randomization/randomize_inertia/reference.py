"""Per-environment inertial parameters from shared central tensors."""

import numpy as np


def _shift(mass, com, inertia, reference):
    offset = com - reference
    outer = offset[..., :, None] * offset[..., None, :]
    squared = np.sum(offset * offset, axis=-1)
    return inertia + mass[..., None, None] * (squared[..., None, None] * np.eye(3, dtype=mass.dtype) - outer)


def randomize_inertia(body_mass, body_ipos, body_inertia, *, mass_scale, shape_scale, com_offset,
                      rotation, reference, selected, fixed=None, current=None):
    """Return (parameters, bad) for a reset from immutable baseline arrays.

    Baseline shapes are (B,), (B,3), (B,3,3); inertia is the full tensor
    about the COM in body axes, not a vector of principal moments. Reference
    points (B,3) and COM offsets are in body coordinates. For each (env,body)
    transform centered material points by rotation @ diag(shape_scale), then
    place their center at body_ipos + com_offset. Mass scales independently.

    Samples have leading (E,B) axes and trailing (), (3,), (3,), (3,3).
    All real arrays have the same float32/64 dtype. selected (E,) and fixed
    (B,) are boolean; zero mass is always fixed. Outputs have an extra E axis
    and include reference_inertia. Pass the previous parameter dict as current
    with the same baseline/reference to retain untouched entries. Invalid
    active samples reject the entire row, preserving current or the baseline.
    """
    dtype = body_mass.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    nbody, nenv = len(body_mass), len(selected)
    batch = (nenv, nbody)
    if fixed is None:
        fixed = np.zeros(nbody, dtype=bool)
    if selected.shape != (nenv,) or fixed.shape != (nbody,) or selected.dtype != bool or fixed.dtype != bool:
        raise ValueError('expected boolean environment and body masks')

    def check(array, shape):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f'expected {dtype} array of shape {shape}')

    check(body_mass, (nbody,))
    check(body_ipos, (nbody, 3))
    check(body_inertia, (nbody, 3, 3))
    check(reference, (nbody, 3))
    check(mass_scale, batch)
    check(shape_scale, (*batch, 3))
    check(com_offset, (*batch, 3))
    check(rotation, (*batch, 3, 3))

    baseline = dict(body_mass=body_mass, body_ipos=body_ipos, body_inertia=body_inertia,
                    reference_inertia=_shift(body_mass, body_ipos, body_inertia, reference))
    if not all(np.isfinite(value).all() for value in baseline.values()) or np.any(body_mass < 0):
        raise ValueError('invalid baseline mass parameters')
    eye = np.eye(3, dtype=dtype)
    tolerance = 32 * np.finfo(dtype).eps
    bound = tolerance * np.max(np.abs(body_inertia), axis=(-2, -1))
    transpose = body_inertia.swapaxes(-1, -2)
    moment = (np.trace(body_inertia, axis1=-2, axis2=-1) * 0.5)[:, None, None] * eye - body_inertia
    if (np.any(np.abs(body_inertia - transpose) > bound[:, None, None])
            or np.any(np.linalg.eigvalsh(moment)[:, 0] < -bound) or np.any(body_inertia[body_mass == 0])):
        raise ValueError('unrealizable central inertia')

    rows, bodies = np.nonzero(selected[:, None] & ~fixed & (body_mass > 0))
    factor = mass_scale[rows, bodies]
    scale = shape_scale[rows, bodies]
    frame = rotation[rows, bodies]
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        gram = frame.swapaxes(-1, -2) @ frame
        valid = (np.abs(gram - eye) <= tolerance).all(axis=(-2, -1)) & (np.linalg.det(frame) > 0)
        mass = body_mass[bodies] * factor
        com = body_ipos[bodies] + com_offset[rows, bodies]
        valid &= (mass > 0) & (scale > 0).all(axis=-1)
        transform = frame * scale[:, None, :]
        second = (transform @ moment[bodies] @ transform.swapaxes(-1, -2)) * factor[:, None, None]
        second = 0.5 * second + 0.5 * second.swapaxes(-1, -2)
        inertia = np.trace(second, axis1=-2, axis2=-1)[:, None, None] * eye - second
        shifted = _shift(mass, com, inertia, reference[bodies])

    updates = dict(body_mass=mass, body_ipos=com, body_inertia=inertia, reference_inertia=shifted)
    for value in updates.values():
        valid &= np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    bad = np.zeros(nenv, dtype=bool)
    bad[rows[~valid]] = True
    keep = ~bad[rows]
    result = {}
    for name, base in baseline.items():
        shape = (nenv, *base.shape)
        source = np.broadcast_to(base, shape) if current is None else current[name]
        check(source, shape)
        result[name] = source.copy()
        result[name][rows[keep], bodies[keep]] = updates[name][keep]
    return result, bad
