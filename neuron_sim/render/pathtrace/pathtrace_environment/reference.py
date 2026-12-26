# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/light/background.h, intern/cycles/scene/light.cpp (background CDF).
# Changes: NumPy forms batched over rays; row then column inversion of the cumulative tables with a linear position
#   inside the chosen texel; nearest-texel lookup for evaluation; equirectangular frame with +z up and a rotation
#   about +z; no portals and no multiple importance weighting here (the light stage weights the samples).
"""Sampling and evaluation of the environment light, in NumPy (device "reference", on the host).

Equirectangular mapping: a direction ``d = (x, y, z)`` of the environment frame has ``phi = atan2(y, x)`` and
``theta = acos(z)``, and sits at ``u = (phi + pi) / (2 pi)`` in [0, 1), ``v = theta / pi`` in [0, 1]. Row 0 of the
image is ``v = 0`` (straight up), column 0 is ``phi = -pi``. The environment frame is the world turned about +z by
the rotation of the setting: a world direction ``d`` is looked up at ``table.axes.T @ d``.

``sample`` turns two uniforms into a direction: the first picks a row from ``row_cdf`` and a position inside it,
the second a column from that row's ``col_cdf`` and a position inside it (the inverse of each cumulative step is
linear, so the position is uniform inside the texel). The solid-angle pdf of the direction is
``density / (2 pi^2 sin(theta))`` and 0 where ``sin(theta) <= 0``. ``evaluate`` returns the radiance of the nearest
texel of a direction and the same pdf, so ``evaluate`` at a sampled direction repeats the pdf of the sample (up to
texel edges).

Arrays are batched over any leading shape with a matching ``valid`` mask; invalid lanes give zeros. Inputs may be
float32 or float64; results have the input dtype. The kernel role computes the same results with NKI kernels for
the "simulator" and "trainium" devices.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_environment.static import EnvironmentTable

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


def _table(table, function):
    if not isinstance(table, EnvironmentTable):
        raise TypeError(f'{function}: table must be an EnvironmentTable, got {type(table).__name__}')
    rows, cols = table.density.shape
    if (table.image.shape != (rows, cols, 3) or table.axes.shape != (3, 3) or table.row_cdf.shape != (rows + 1,)
            or table.col_cdf.shape != (rows, cols + 1)):
        raise ValueError(f'{function}: the arrays of the table do not agree in shape')
    return rows, cols


def _float(value, name, function, width):
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: {name} must be float32 or float64, got {array.dtype}')
    if array.ndim < 1 or array.shape[-1] != width:
        raise ValueError(f'{function}: {name} must have a last axis of {width}, got shape {array.shape}')
    return array


def _valid(valid, shape, function):
    mask = np.asarray(valid)
    if mask.dtype != np.bool_:
        raise TypeError(f'{function}: valid must be bool, got {mask.dtype}')
    if mask.shape != shape:
        raise ValueError(f'{function}: valid must have shape {shape}, got {mask.shape}')
    return mask


def direction_of(table, u, v):
    """World direction ``(..., 3)`` of image coordinates ``u, v`` (equal shapes; the dtype of ``u``)."""
    _table(table, 'direction_of')
    u = np.asarray(u)
    dtype = u.dtype if u.dtype in _FLOATS else np.dtype(np.float64)
    phi = 2. * np.pi * np.asarray(u, np.float64) - np.pi
    theta = np.pi * np.asarray(v, np.float64)
    local = np.stack(np.broadcast_arrays(np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)),
                     axis=-1)
    return (local @ table.axes.T).astype(dtype)


def uv_of(table, direction):
    """Image coordinates ``(u, v)`` of world directions ``(..., 3)``, each ``(...)`` in the dtype of ``direction``.

    ``u`` is in [0, 1) (``phi = pi`` wraps to 0), ``v`` in [0, 1].
    """
    _table(table, 'uv_of')
    direction = np.asarray(direction)
    dtype = direction.dtype if direction.dtype in _FLOATS else np.dtype(np.float64)
    u, v = _uv(np.asarray(direction, np.float64) @ table.axes)
    return u.astype(dtype), v.astype(dtype)


def _uv(local):
    """Float64 ``(u, v)`` of directions ``(..., 3)`` in the environment frame."""
    phi = np.arctan2(local[..., 1], local[..., 0])
    theta = np.arccos(np.clip(local[..., 2], -1., 1.))
    u = (phi + np.pi) / (2. * np.pi)
    return np.where(u >= 1., u - 1., u), theta / np.pi


def _pdf(table, row, col, sine):
    """Solid-angle pdf ``density / (2 pi^2 sin(theta))`` of texel ``(row, col)``, 0 where ``sin(theta) <= 0``."""
    positive = sine > 0
    return np.where(positive, table.density[row, col] / (2. * np.pi ** 2 * np.where(positive, sine, 1.)), 0.)


def _inside(u, low, high):
    """Position of ``u`` inside the cumulative step ``[low, high)``, clipped to [0, 1] (0.5 for an empty step)."""
    width = high - low
    filled = width > 0
    return np.clip(np.where(filled, (u - low) / np.where(filled, width, 1.), 0.5), 0., 1.)


def sample(table, u, valid):
    """Sample the environment with two uniforms per lane.

    ``u (..., 2)`` float32 or float64, ``valid (...)`` bool. Returns ``(direction (..., 3), radiance (..., 3),
    pdf (...))`` in the dtype of ``u``: a world direction, the radiance of its texel and the solid-angle pdf.
    Row ``r = searchsorted(row_cdf, u0, 'right') - 1`` and column ``c = searchsorted(col_cdf[r], u1, 'right') - 1``,
    both clipped to the image. Invalid lanes are zero.
    """
    rows, cols = _table(table, 'sample')
    u = _float(u, 'u', 'sample', 2)
    valid = _valid(valid, u.shape[:-1], 'sample')
    dtype = u.dtype
    u0 = np.where(valid, u[..., 0].astype(np.float64), 0.)
    u1 = np.where(valid, u[..., 1].astype(np.float64), 0.)
    row = np.clip(np.searchsorted(table.row_cdf, u0, side='right') - 1, 0, rows - 1)
    v = (row + _inside(u0, table.row_cdf[row], table.row_cdf[row + 1])) / rows
    steps = table.col_cdf[row]
    # The count of steps[1:] <= u1 equals searchsorted(steps, u1, 'right') - 1 per lane, as steps[0] = 0.
    col = np.clip(np.count_nonzero(steps[..., 1:] <= u1[..., None], axis=-1), 0, cols - 1)
    low = np.take_along_axis(steps, col[..., None], axis=-1)[..., 0]
    high = np.take_along_axis(steps, col[..., None] + 1, axis=-1)[..., 0]
    position = (col + _inside(u1, low, high)) / cols
    direction = direction_of(table, position, v).astype(np.float64)
    radiance = table.image[row, col].astype(np.float64)
    pdf = _pdf(table, row, col, np.sin(np.pi * v))
    return (np.where(valid[..., None], direction, 0.).astype(dtype),
            np.where(valid[..., None], radiance, 0.).astype(dtype),
            np.where(valid, pdf, 0.).astype(dtype))


def evaluate(table, direction, valid):
    """Radiance and solid-angle pdf of the environment in world directions.

    ``direction (..., 3)`` unit, float32 or float64, ``valid (...)`` bool. Returns ``(radiance (..., 3), pdf (...))``
    in the dtype of ``direction``: the nearest texel of ``uv_of`` (``c = floor(u W)``, ``r = floor(v H)``, clipped)
    and ``density[r, c] / (2 pi^2 sin(theta))`` with ``sin(theta) = sqrt(x^2 + y^2)`` of the direction in the
    environment frame (0 where ``sin(theta) <= 0``, so 0 straight up and straight down). Invalid lanes are zero.
    """
    _table(table, 'evaluate')
    direction = _float(direction, 'direction', 'evaluate', 3)
    valid = _valid(valid, direction.shape[:-1], 'evaluate')
    local = np.where(valid[..., None], direction.astype(np.float64), 0.) @ table.axes
    return _evaluate_local(table, local, valid, direction.dtype)


def _evaluate_local(table, local, valid, dtype):
    """``evaluate`` of float64 directions ``local (..., 3)`` already in the environment frame (``table.axes`` is not
    applied); results in ``dtype``. For callers that turn directions with per-environment axes themselves.
    """
    rows, cols = _table(table, 'evaluate')
    local = np.asarray(local, np.float64)
    u, v = _uv(local)
    col = np.clip(np.floor(u * cols).astype(np.int64), 0, cols - 1)
    row = np.clip(np.floor(v * rows).astype(np.int64), 0, rows - 1)
    radiance = table.image[row, col].astype(np.float64)
    pdf = _pdf(table, row, col, np.hypot(local[..., 0], local[..., 1]))
    return (np.where(valid[..., None], radiance, 0.).astype(dtype),
            np.where(valid, pdf, 0.).astype(dtype))
