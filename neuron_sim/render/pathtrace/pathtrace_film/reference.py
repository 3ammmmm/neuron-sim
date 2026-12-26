"""Film of the path tracer in NumPy (device "reference", on the host).

``accumulate`` adds one sample per pixel lane to the running sums, ``resolve`` turns the sums into linear radiance
and ``encode_srgb`` turns linear radiance into 8-bit sRGB. Pixel lanes are batches ``(nenv, nray, 3)`` with a
``(nenv, nray)`` mask.

The auxiliary outputs (AOVs) of a pixel are summed the same way: ``accumulate_aov`` adds the albedo, the shading
normal, the depth and a count of 1 for every sample whose camera ray hit a surface, and ``resolve_aov`` turns the
sums into the mean albedo, the unit mean normal and the mean depth (-1 where no sample hit). ``tonemap`` maps linear
radiance to display radiance before the sRGB encoding: ``'none'`` is the identity, ``'filmic'`` the rational fit of
the ACES filmic curve by Narkowicz (2015).

``encode_srgb`` and ``resolve_aov`` run on the host for every device; the other functions also have kernels.
"""

from math import isfinite

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_film.static import AOV_WIDTH
from neuron_sim.render.pathtrace.pathtrace_scene.static import TONEMAPS

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_SRGB_KNEE = 0.0031308
_CURVES = TONEMAPS
# Filmic curve x (A x + B) / (x (C x + D) + E) of Narkowicz (2015).
_FILMIC = (2.51, 0.03, 2.43, 0.59, 0.14)
# The curve rises monotonically and is above 1 for every x > 7.25, so capping x at 16 changes no clipped result
# while it keeps x^2 finite (an infinite input gives 1, not inf / inf).
_FILMIC_CAP = 16.0


def _float(value, name, function):
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: {name} must be float32 or float64, got {array.dtype}')
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f'{function}: {name} must have shape (nenv, nray, 3), got {array.shape}')
    return array


def _accumulate_inputs(total, value, valid):
    """Checked ``(total, value, valid)``, the arrays unchanged."""
    total = _float(total, 'total', 'accumulate')
    value = _float(value, 'value', 'accumulate')
    if value.shape != total.shape:
        raise ValueError(f'accumulate: value must have shape {total.shape}, got {value.shape}')
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'accumulate: valid must be boolean, got {valid.dtype}')
    if valid.shape != total.shape[:-1]:
        raise ValueError(f'accumulate: valid must have shape {total.shape[:-1]}, got {valid.shape}')
    return total, value, valid


def _scale(count, exposure):
    """``exposure / count`` as a Python float, after checking ``count > 0`` and ``exposure >= 0`` (finite)."""
    for value, name in ((count, 'count'), (exposure, 'exposure')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f'resolve: {name} must be a real number, got {type(value).__name__}')
        if not isfinite(float(value)):
            raise ValueError(f'resolve: {name} must be finite, got {value}')
    if float(count) <= 0:
        raise ValueError(f'resolve: count must be > 0, got {count}')
    if float(exposure) < 0:
        raise ValueError(f'resolve: exposure must be >= 0, got {exposure}')
    return float(exposure) / float(count)


def accumulate(total, value, valid):
    """Return ``total + where(valid, value, 0)``: the running sums ``(nenv, nray, 3)`` after one more sample.

    total, value ``(nenv, nray, 3)`` float32 or float64; valid ``(nenv, nray)`` bool. Invalid lanes keep their sums.
    The result has the common dtype of ``total`` and ``value``.
    """
    total, value, valid = _accumulate_inputs(total, value, valid)
    dtype = np.result_type(total, value)
    added = np.where(valid[..., None], value.astype(dtype, copy=False), 0)
    return (total.astype(dtype, copy=False) + added).astype(dtype, copy=False)


def resolve(total, count, exposure):
    """Return the linear image ``total * (exposure / count)`` with the dtype of ``total``.

    total ``(nenv, nray, 3)`` float32 or float64: the sums of ``count`` samples per lane. count: a real number
    > 0 (the samples per pixel). exposure: a finite linear gain >= 0. The factor is rounded to the dtype of
    ``total`` once, then multiplied in.
    """
    total = _float(total, 'total', 'resolve')
    factor = np.asarray(_scale(count, exposure), total.dtype)
    return (total * factor).astype(total.dtype, copy=False)


def encode_srgb(linear):
    """Encode linear radiance as 8-bit sRGB; returns uint8 of the input shape.

    Each value is clipped to [0, 1] (NaN counts as 0, +inf as 1), mapped with ``12.92 x`` below 0.0031308 and
    ``1.055 x^(1/2.4) - 0.055`` from there on, and rounded to the nearest of ``0 .. 255`` (ties to even). Computed
    in float64 on the host for every device.
    """
    array = np.asarray(linear)
    if array.dtype == np.bool_ or array.dtype.kind not in 'fiu':
        raise TypeError(f'encode_srgb: linear must hold real numbers, got {array.dtype}')
    x = np.clip(np.nan_to_num(array.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    y = np.where(x < _SRGB_KNEE, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(255.0 * y, 0.0, 255.0)).astype(np.uint8)


def _aov_total(total, function):
    """A float32 or float64 AOV total ``(..., AOV_WIDTH)``, unchanged."""
    array = np.asarray(total)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: total must be float32 or float64, got {array.dtype}')
    if array.ndim < 1 or array.shape[-1] != AOV_WIDTH:
        raise ValueError(f'{function}: total must have shape (..., {AOV_WIDTH}), got {array.shape}')
    return array


def _aov_inputs(total, albedo, normal, depth, hit, valid):
    """Checked ``(total, albedo, normal, depth, hit, valid)`` of ``accumulate_aov``, the arrays unchanged."""
    total = _aov_total(total, 'accumulate_aov')
    if total.ndim != 3:
        raise ValueError(f'accumulate_aov: total must have shape (nenv, nray, {AOV_WIDTH}), got {total.shape}')
    lanes = total.shape[:-1]
    floats = []
    for name, value, shape in (('albedo', albedo, (*lanes, 3)), ('normal', normal, (*lanes, 3)),
                               ('depth', depth, lanes)):
        array = np.asarray(value)
        if array.dtype not in _FLOATS:
            raise TypeError(f'accumulate_aov: {name} must be float32 or float64, got {array.dtype}')
        if array.shape != shape:
            raise ValueError(f'accumulate_aov: {name} must have shape {shape}, got {array.shape}')
        floats.append(array)
    masks = []
    for name, value in (('hit', hit), ('valid', valid)):
        array = np.asarray(value)
        if array.dtype != np.bool_:
            raise TypeError(f'accumulate_aov: {name} must be boolean, got {array.dtype}')
        if array.shape != lanes:
            raise ValueError(f'accumulate_aov: {name} must have shape {lanes}, got {array.shape}')
        masks.append(array)
    return (total, *floats, *masks)


def _curve(curve, function):
    """The name of a tone curve, one of ``'none'`` and ``'filmic'``."""
    if not isinstance(curve, str):
        raise TypeError(f'{function}: curve must be a string, got {type(curve).__name__}')
    if curve not in _CURVES:
        raise ValueError(f'{function}: curve must be one of {_CURVES}, got {curve!r}')
    return curve


def _linear(linear, function):
    """A float32 or float64 image ``(..., 3)`` of linear radiance, unchanged."""
    array = np.asarray(linear)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: linear must be float32 or float64, got {array.dtype}')
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError(f'{function}: linear must have shape (..., 3), got {array.shape}')
    return array


def accumulate_aov(total, albedo, normal, depth, hit, valid):
    """Return the AOV sums after one more sample: ``total + [albedo, normal, depth, 1]`` where ``valid & hit``.

    total ``(nenv, nray, 8)`` float32 or float64: the running sums, columns albedo (3), normal (3), depth and the
    number of hit samples. albedo, normal ``(nenv, nray, 3)``: the surface albedo and the unit shading normal at the
    first hit of each camera ray. depth ``(nenv, nray)``: the axial distance of that hit. hit, valid
    ``(nenv, nray)`` bool. Lanes that are not ``valid & hit`` keep their sums, whatever their inputs hold. The
    result has the common dtype of the float inputs. Host only; ``kernel.accumulate_aov`` is the device form.
    """
    total, albedo, normal, depth, hit, valid = _aov_inputs(total, albedo, normal, depth, hit, valid)
    dtype = np.result_type(total, albedo, normal, depth)
    sample = np.concatenate((albedo.astype(dtype, copy=False), normal.astype(dtype, copy=False),
                             depth.astype(dtype, copy=False)[..., None], np.ones((*depth.shape, 1), dtype)), axis=-1)
    added = np.where((valid & hit)[..., None], sample, 0)
    return (total.astype(dtype, copy=False) + added).astype(dtype, copy=False)


def resolve_aov(total):
    """Return ``(albedo (..., 3), normal (..., 3), depth (...))``: the means of the AOV sums ``total (..., 8)``.

    The albedo and the depth are the sums over the hit samples divided by their number; the normal is the summed
    normal scaled to unit length (0 where it sums to zero). A pixel that no sample hit has albedo 0, normal 0 and
    depth -1. Results have the dtype of ``total`` (float32 or float64). Runs on the host for every device.
    """
    total = _aov_total(total, 'resolve_aov')
    count = total[..., 7]
    found = count > 0
    safe = np.where(found, count, 1).astype(total.dtype, copy=False)
    albedo = np.where(found[..., None], total[..., :3] / safe[..., None], 0).astype(total.dtype, copy=False)
    depth = np.where(found, total[..., 6] / safe, -1).astype(total.dtype, copy=False)
    summed = total[..., 3:6]
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        length = np.sqrt(np.sum(summed * summed, axis=-1))
    unit = found & (length > 0) & np.isfinite(length)
    normal = np.where(unit[..., None], summed / np.where(unit, length, 1)[..., None], 0).astype(total.dtype,
                                                                                               copy=False)
    return albedo, normal, depth


def tonemap(linear, curve):
    """Map linear radiance ``(..., 3)`` to display radiance with the tone curve ``curve``.

    ``'none'``: returns ``linear`` itself, unchanged (``encode_srgb`` clips to [0, 1] as before). ``'filmic'``: per
    channel ``clip(x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14), 0, 1)`` with ``x = max(linear, 0)``, the fit of
    Narkowicz (2015); ``x`` is also capped at 16, where the curve is already above 1, so no finite input changes
    and +inf maps to 1. linear: float32 or float64; the result has its dtype. Host only; ``kernel.tonemap`` is the
    device form.
    """
    curve = _curve(curve, 'tonemap')
    linear = _linear(linear, 'tonemap')
    if curve == 'none':
        return linear
    a, b, c, d, e = _FILMIC
    x = np.clip(linear, 0.0, _FILMIC_CAP)
    numerator = x * (a * x + b)
    denominator = x * (c * x + d) + e
    return np.clip(numerator / denominator, 0.0, 1.0).astype(linear.dtype, copy=False)
