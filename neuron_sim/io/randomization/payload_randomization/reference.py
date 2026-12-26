"""Compose mounted payloads from immutable body parameters."""

import numpy as np


def _physical(tensor, tol):
    finite = np.isfinite(tensor).all(axis=(-2, -1))
    clean = np.where(finite[:, None, None], tensor, 0)
    scale = np.max(np.abs(clean), axis=(-2, -1), keepdims=True)
    unit = clean / np.where(scale > 0, scale, 1)
    symmetric = (np.abs(unit - unit.swapaxes(-1, -2)) <= tol).all(axis=(-2, -1))
    moments = np.linalg.eigvalsh(unit)
    return finite & symmetric & (moments[:, 2] <= moments[:, 0] + moments[:, 1] + tol)


def _parallel_axis(mass, offset):
    product = -offset[:, :, None] * offset[:, None, :]
    squared = offset * offset
    axes = np.arange(3)
    product[:, axes, axes] = squared[:, [1, 2, 0]] + squared[:, [2, 0, 1]]
    return mass[:, None, None] * product


def payload_randomization(body_mass, body_ipos, body_inertia, *, payload_mass, mount_pos, mount_mat,
                          payload_ipos, payload_inertia, installed, selected, current=None):
    """Return (body parameter dict, bad environments) for a complete installation snapshot.

    Shared mass, COM and full central inertia have shapes (B,), (B,3), (B,3,3).
    Payload fields have leading (environment, body, slot) axes. mount_pos and
    mount_mat map local points to body axes by translation + rotation @ point.
    Payload inertia is about payload_ipos in local axes. All reals share one
    float32/64 dtype. Boolean installed selects slots; selected selects rows.

    Each selected row starts from the shared baseline, including unloaded bodies.
    Invalid installed slots or nonfinite results reject the entire row. Rejected
    and unselected rows retain current (previous output) or the broadcast baseline.
    """
    dtype = body_mass.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    if body_mass.ndim != 1 or selected.ndim != 1 or installed.ndim != 3:
        raise ValueError('expected body, environment and slot axes')
    batch = (len(selected), len(body_mass))
    if installed.shape[:2] != batch or installed.dtype != bool or selected.dtype != bool:
        raise ValueError('invalid installation or selection mask')

    def check(value, shape):
        if value.dtype != dtype or value.shape != shape:
            raise ValueError(f'expected {dtype} array of shape {shape}')

    check(body_ipos, (len(body_mass), 3))
    check(body_inertia, (len(body_mass), 3, 3))
    check(payload_mass, installed.shape)
    check(mount_pos, (*installed.shape, 3))
    check(mount_mat, (*installed.shape, 3, 3))
    check(payload_ipos, (*installed.shape, 3))
    check(payload_inertia, (*installed.shape, 3, 3))
    tol = 32 * np.finfo(dtype).eps
    if (not np.isfinite(body_mass).all() or np.any(body_mass < 0) or not np.isfinite(body_ipos).all()
            or not _physical(body_inertia, tol).all() or np.any(body_inertia[body_mass == 0])):
        raise ValueError('invalid baseline mass parameters')

    active = installed & selected[:, None, None]
    slots = np.nonzero(active)
    targets = slots[:2]
    loaded = np.nonzero(active.any(axis=2))
    mass = payload_mass[slots]
    frame = mount_mat[slots]
    tensor = payload_inertia[slots]
    valid = np.isfinite(mass) & (mass > 0) & _physical(tensor, tol)
    transpose = frame.swapaxes(-1, -2)
    total = np.broadcast_to(body_mass, batch).copy()
    center = np.broadcast_to(body_ipos, (*batch, 3)).copy()
    inertia = np.broadcast_to(body_inertia, (*batch, 3, 3)).copy()
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        valid &= (np.abs(transpose @ frame - np.eye(3, dtype=dtype)) <= tol).all(axis=(-2, -1))
        valid &= np.linalg.det(frame) > 0
        position = mount_pos[slots] + (frame @ payload_ipos[slots][..., None])[..., 0]
        rotated = frame @ tensor @ transpose
        np.add.at(total, targets, mass)
        center[loaded] *= body_mass[loaded[1], None]
        np.add.at(center, targets, mass[:, None] * position)
        center[loaded] /= total[loaded][:, None]
        inertia[loaded] += _parallel_axis(body_mass[loaded[1]], body_ipos[loaded[1]] - center[loaded])
        np.add.at(inertia, targets, rotated + _parallel_axis(mass, position - center[targets]))
        combined = inertia[loaded]
        inertia[loaded] = 0.5 * combined + 0.5 * combined.swapaxes(-1, -2)

    result = dict(body_mass=total, body_ipos=center, body_inertia=inertia)
    bad = np.zeros(len(selected), dtype=bool)
    bad[slots[0][~valid]] = True
    for value in result.values():
        bad |= ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    retain = bad | ~selected
    baseline = dict(body_mass=body_mass, body_ipos=body_ipos, body_inertia=body_inertia)
    for name, value in result.items():
        source = np.broadcast_to(baseline[name], value.shape) if current is None else current[name]
        check(source, value.shape)
        value[retain] = source[retain]
    return result, bad
