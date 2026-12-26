# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/scene/light.cpp (background CDF), intern/cycles/kernel/light/background.h.
# Changes: NumPy tables built once per environment setting; the image is box-filtered by halving to a texel budget
#   and repeated up to a minimum size; texel weights are luminance times sin(theta) of the row centre plus a small
#   floor; a mean-one density table is stored next to the two cumulative tables; no portals, no map resolution
#   setting.
"""Build the importance table of an environment light on the host (every device).

``table(environment)`` turns a ``PathEnvironment`` setting into an ``EnvironmentTable``:

1. The image. Without one, the environment is the constant ``color``. A uint8 image is divided by 255 and decoded
   from sRGB to linear when its ``srgb`` flag is set; a float image is linear radiance as given. One channel is
   replicated to three, a fourth (alpha) channel is dropped.
2. Box filtering. While ``H * W`` exceeds ``texels``, the image is halved in both directions by averaging 2 x 2
   blocks (an odd last row or column is duplicated first).
3. Minimum size. Rows and columns are repeated (nearest) by whole factors until the image has at least
   ``MIN_ROWS`` rows and ``MIN_COLS`` columns. Repeating does not change the image the renderer sees; it lets the
   tables follow the ``sin(theta)`` weight of the sphere.
4. The radiance is ``color * strength * image``, stored as float32.
5. Importance. Texel ``(r, c)`` weighs ``f = luminance * sin(theta_r)`` with ``theta_r = pi (r + 0.5) / H``, plus a
   floor of ``1e-6 * mean(f)`` so dark texels stay reachable. The row table follows the row sums, each column table
   the texels of its row; both end exactly at 1. ``density = f / mean(f)``. A black environment is sampled by
   ``sin(theta)`` alone (uniform over the sphere).

The rotation gives ``axes = R_z(rotation)`` (degrees about +z). Only the fields ``color``, ``image``, ``strength``,
``rotation`` and ``texels`` of the setting are read, and only ``pixels`` and ``srgb`` of the image.
"""

from math import cos, isfinite, radians, sin

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_environment.static import MIN_COLS, MIN_ROWS, EnvironmentTable
from neuron_sim.render.pathtrace.pathtrace_math.reference import luminance

_FLOOR = 1e-6


def table(environment):
    """The ``EnvironmentTable`` of a ``PathEnvironment`` setting (host, every device).

    Raises ValueError for a colour that is not three finite values >= 0, a strength that is not finite and >= 0, a
    rotation that is not finite, a texel budget that is not an integer >= 1, or an image that is not ``(H, W)`` or
    ``(H, W, C)`` with C in {1, 3, 4} and finite values >= 0. TypeError for an image that is neither uint8 nor
    floating.
    """
    color = _color(environment.color)
    strength = _number(environment.strength, 'strength', low=0.)
    rotation = _number(environment.rotation, 'rotation')
    texels = environment.texels
    if isinstance(texels, bool) or not isinstance(texels, (int, np.integer)) or texels < 1:
        raise ValueError(f'PathEnvironment: texels must be an integer >= 1, got {texels!r}')
    if environment.image is None:
        pixels = np.ones((1, 1, 3), np.float64)
    else:
        pixels = _linear(environment.image)
    pixels = _grow(_shrink(pixels, int(texels)))
    radiance = pixels * (color * strength)
    image = np.ascontiguousarray(radiance, dtype=np.float32)
    row_cdf, col_cdf, density = _importance(radiance)
    return EnvironmentTable(image, _axes(rotation), row_cdf, col_cdf, density)


def _color(value):
    color = np.asarray(value, dtype=np.float64)
    if color.shape != (3,) or not np.all(np.isfinite(color)) or np.any(color < 0):
        raise ValueError(f'PathEnvironment: color must be three finite values >= 0, got {value!r}')
    return color


def _number(value, name, low=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'PathEnvironment: {name} must be a number, got {value!r}')
    value = float(value)
    if not isfinite(value) or (low is not None and value < low):
        bound = '' if low is None else f' and >= {low}'
        raise ValueError(f'PathEnvironment: {name} must be finite{bound}, got {value!r}')
    return value


def _linear(image):
    """Linear RGB ``(H, W, 3)`` float64 of an image setting."""
    pixels = np.asarray(image.pixels)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    if pixels.ndim != 3 or pixels.shape[2] not in (1, 3, 4) or not pixels.shape[0] or not pixels.shape[1]:
        raise ValueError(f'PathEnvironment: image must be (H, W) or (H, W, C) with C in 1, 3, 4, got {pixels.shape}')
    if pixels.dtype == np.uint8:
        values = pixels.astype(np.float64) / 255.
        if image.srgb:
            # Imported here: the scene tables import this module, so a top-level import would be circular.
            from neuron_sim.render.pathtrace.pathtrace_scene.host import decode_srgb
            values = decode_srgb(values)
    elif pixels.dtype.kind == 'f':
        values = pixels.astype(np.float64)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError('PathEnvironment: image values must be finite and >= 0')
    else:
        raise TypeError(f'PathEnvironment: image pixels must be uint8 or floating, got {pixels.dtype}')
    if values.shape[2] == 1:
        return np.repeat(values, 3, axis=2)
    return np.ascontiguousarray(values[:, :, :3])


def _shrink(pixels, texels):
    """Halve by 2 x 2 averages (odd edges duplicated) until ``H * W <= texels``."""
    while pixels.shape[0] * pixels.shape[1] > texels:
        if pixels.shape[0] % 2:
            pixels = np.concatenate([pixels, pixels[-1:]], axis=0)
        if pixels.shape[1] % 2:
            pixels = np.concatenate([pixels, pixels[:, -1:]], axis=1)
        rows, cols = pixels.shape[0] // 2, pixels.shape[1] // 2
        pixels = pixels.reshape(rows, 2, cols, 2, 3).mean(axis=(1, 3))
    return pixels


def _grow(pixels):
    """Repeat rows and columns by whole factors up to at least ``MIN_ROWS x MIN_COLS``."""
    rows, cols = pixels.shape[:2]
    if rows < MIN_ROWS:
        pixels = np.repeat(pixels, -(-MIN_ROWS // rows), axis=0)
    if cols < MIN_COLS:
        pixels = np.repeat(pixels, -(-MIN_COLS // cols), axis=1)
    return pixels


def _importance(radiance):
    """``(row_cdf, col_cdf, density)`` of a linear radiance image ``(H, W, 3)``, float64."""
    rows, cols = radiance.shape[:2]
    theta = np.pi * (np.arange(rows, dtype=np.float64) + 0.5) / rows
    weight = np.maximum(luminance(radiance), 0.) * np.sin(theta)[:, None]
    mean = float(weight.mean())
    if not mean > 0 or not isfinite(mean):
        weight = np.broadcast_to(np.sin(theta)[:, None], (rows, cols)).copy()
        mean = float(weight.mean())
    weight = weight + _FLOOR * mean
    density = weight / weight.mean()
    row_sum = weight.sum(axis=1)
    row_cdf = np.zeros(rows + 1, np.float64)
    row_cdf[1:] = np.cumsum(row_sum) / row_sum.sum()
    row_cdf[-1] = 1.
    col_cdf = np.zeros((rows, cols + 1), np.float64)
    col_cdf[:, 1:] = np.cumsum(weight, axis=1) / row_sum[:, None]
    col_cdf[:, -1] = 1.
    return row_cdf, col_cdf, density


def _axes(rotation):
    """``R_z(rotation)`` (degrees); its columns are the environment axes in world space."""
    angle = radians(rotation)
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], np.float64)
