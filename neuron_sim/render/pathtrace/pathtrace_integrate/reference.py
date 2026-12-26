# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/integrator/shade_surface.h, intern/cycles/kernel/integrator/shade_background.h,
#   intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/light/common.h (power heuristic).
# Changes: NumPy forms batched over rays; a constant or per-ray background; one light sample per vertex; Russian
#   roulette on the largest throughput component without the path-length terms; a fixed-epsilon ray offset; a
#   component clamp.
"""Path-tracing integrator steps in NumPy (device "reference", on the host).

Three steps per bounce, each per ray over batches ``(nenv, nray, ...)``:

- ``emission``: add the light a path ray found. On a hit it is the surface's emitted radiance, weighted by the
  power heuristic against light sampling unless the ray came from the camera or a delta lobe; on a miss it is the
  background, weight 1: three numbers for every ray, or an array of per-ray radiance (the light of rays that leave
  the scene, already weighted against light sampling by its caller).
- ``direct``: add one light sample through the surface response, ``bsdf value * light radiance / light pdf``,
  weighted by the power heuristic against BSDF sampling unless the light is a delta light.
- ``advance``: multiply the throughput by the BSDF sample weight, play Russian roulette from bounce ``rr_depth``
  on, and set the next ray.

Every output on an invalid lane (``valid`` False) is zero; ``advance`` also zeroes every lane whose path ends.
Float inputs are float32 or float64 and the results have their common dtype. A positive ``clamp`` scales each
added contribution so that its largest component is at most ``clamp`` (firefly control).
"""

from math import isfinite

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_math.reference import offset_origin, power_heuristic
from neuron_sim.render.pathtrace.pathtrace_integrate.static import PathUpdate

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


def _valid(valid, function):
    """The boolean ``(nenv, nray)`` lane mask."""
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'{function}: valid must be boolean, got {valid.dtype}')
    if valid.ndim != 2:
        raise ValueError(f'{function}: valid must have shape (nenv, nray), got {valid.shape}')
    return valid


def _arrays(function, valid, specs):
    """Check per-ray arrays against the lane mask; return ``(fields, valid)`` with the arrays unchanged.

    ``specs`` are ``(name, value, kind)`` with kind ``'vector'`` (float ``(nenv, nray, 3)``), ``'scalar'`` (float
    ``(nenv, nray)``) or ``'mask'`` (bool ``(nenv, nray)``). ``fields`` maps names to arrays in the given order.
    """
    valid = _valid(valid, function)
    fields = {}
    for name, value, kind in specs:
        array = np.asarray(value)
        expected = (*valid.shape, 3) if kind == 'vector' else valid.shape
        if kind == 'mask':
            if array.dtype != np.bool_:
                raise TypeError(f'{function}: {name} must be boolean, got {array.dtype}')
        elif array.dtype not in _FLOATS:
            raise TypeError(f'{function}: {name} must be float32 or float64, got {array.dtype}')
        if array.shape != expected:
            raise ValueError(f'{function}: {name} must have shape {expected}, got {array.shape}')
        fields[name] = array
    return fields, valid


def _cast(fields):
    """The common float dtype of the float arrays and every float array cast to it (masks unchanged)."""
    dtype = np.result_type(*(array for array in fields.values() if array.dtype != np.bool_))
    return dtype, {name: array if array.dtype == np.bool_ else array.astype(dtype, copy=False)
                   for name, array in fields.items()}


def _number(value, name, function, *, positive=False):
    """A finite real number >= 0 (> 0 when ``positive``) as a Python float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f'{function}: {name} must be a real number, got {type(value).__name__}')
    value = float(value)
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f'{function}: {name} must be finite and {"> 0" if positive else ">= 0"}, got {value}')
    return value


def _count(value, name, function):
    """A non-negative integer as a Python int."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{function}: {name} must be an integer, got {type(value).__name__}')
    if value < 0:
        raise ValueError(f'{function}: {name} must be >= 0, got {value}')
    return int(value)


def _flag(value, name, function):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{function}: {name} must be a bool, got {type(value).__name__}')
    return bool(value)


def _background(value, function='emission'):
    """The background radiance as a tuple of three finite floats >= 0."""
    try:
        parts = tuple(value)
    except TypeError:
        raise TypeError(f'{function}: background must be three numbers, got {type(value).__name__}') from None
    if len(parts) != 3:
        raise ValueError(f'{function}: background must be three numbers, got {len(parts)}')
    return tuple(_number(part, 'background', function) for part in parts)


def _per_ray(background):
    """True when ``background`` is an array of per-ray radiance rather than three numbers.

    Only a NumPy array with other than one dimension counts; anything else is read as three numbers, as before.
    """
    return isinstance(background, np.ndarray) and background.ndim != 1


def _background_rays(background, shape, function='emission'):
    """The per-ray background: a float32 or float64 array ``(*shape, 3)``, unchanged."""
    array = np.asarray(background)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: a background array must be float32 or float64, got {array.dtype}')
    if array.shape != (*shape, 3):
        raise ValueError(f'{function}: a background array must have shape {(*shape, 3)}, got {array.shape}')
    return array


def _weights(function, mis, clamp):
    """Normalised ``mis`` and ``clamp`` options of ``emission`` and ``direct``."""
    return _flag(mis, 'mis', function), _number(clamp, 'clamp', function)


def _roulette(rr_depth, epsilon, bounce, function='advance'):
    """Normalised ``rr_depth``, ``epsilon`` and ``bounce`` of ``advance``."""
    return (_count(rr_depth, 'rr_depth', function), _number(epsilon, 'epsilon', function),
            _count(bounce, 'bounce', function))


def _emission_inputs(throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid):
    return _arrays('emission', valid, (('throughput', throughput, 'vector'), ('radiance', radiance, 'vector'),
                                       ('hit', hit, 'mask'), ('emitted', emitted, 'vector'),
                                       ('bsdf_pdf', bsdf_pdf, 'scalar'), ('delta', delta, 'mask'),
                                       ('light_pdf', light_pdf, 'scalar')))


def _direct_inputs(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta, bsdf_value, bsdf_pdf,
                   valid):
    return _arrays('direct', valid, (('throughput', throughput, 'vector'), ('radiance', radiance, 'vector'),
                                     ('unoccluded', unoccluded, 'mask'), ('light_radiance', light_radiance, 'vector'),
                                     ('light_pdf', light_pdf, 'scalar'), ('light_delta', light_delta, 'mask'),
                                     ('bsdf_value', bsdf_value, 'vector'), ('bsdf_pdf', bsdf_pdf, 'scalar')))


def _advance_inputs(throughput, position, normal, wi, weight, pdf, delta, hit, rr, valid):
    return _arrays('advance', valid, (('throughput', throughput, 'vector'), ('position', position, 'vector'),
                                      ('normal', normal, 'vector'), ('wi', wi, 'vector'), ('weight', weight, 'vector'),
                                      ('pdf', pdf, 'scalar'), ('delta', delta, 'mask'), ('hit', hit, 'mask'),
                                      ('rr', rr, 'scalar')))


def _clamp(term, clamp):
    """Scale each contribution ``(..., 3)`` so that its largest component is at most ``clamp`` (0: unchanged)."""
    if clamp <= 0:
        return term
    largest = term.max(axis=-1)
    over = largest > clamp
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        scale = np.where(over, np.asarray(clamp, term.dtype) / np.where(over, largest, 1), 1)
    return (term * scale[..., None].astype(term.dtype, copy=False)).astype(term.dtype, copy=False)


def _add(radiance, term, valid):
    """``radiance + term`` on valid lanes, zero elsewhere."""
    return np.where(valid[..., None], radiance + term, 0).astype(radiance.dtype, copy=False)


def emission(throughput, radiance, hit, emitted, background, bsdf_pdf, delta, light_pdf, valid, *, mis=True,
             clamp=0.):
    """Add the light found by the current path rays to their radiance; returns the new radiance ``(nenv, nray, 3)``.

    throughput ``(nenv, nray, 3)``, radiance ``(nenv, nray, 3)``: the path state before the ray was traced.
    hit ``(nenv, nray)`` bool: the ray hit a surface. emitted ``(nenv, nray, 3)``: the radiance the hit surface emits
    toward the ray. background: the linear radiance seen by rays that miss, either three numbers for every ray or
    an array ``(nenv, nray, 3)`` (float32 or float64) per ray, for example the light of an environment already
    weighted against light sampling.
    bsdf_pdf ``(nenv, nray)``: solid-angle pdf with which the previous vertex sampled this ray.
    delta ``(nenv, nray)`` bool: the ray came from the camera or from a delta lobe.
    light_pdf ``(nenv, nray)``: the pdf with which light sampling at the previous vertex would have chosen the hit
    point (0 when the surface is not a sampled light or light sampling is off). valid ``(nenv, nray)`` bool.

    On a hit the weight is 1 when ``delta``, when ``mis`` is False or when ``light_pdf <= 0``, else
    ``power_heuristic(bsdf_pdf, light_pdf)``; on a miss the background is added with weight 1. The added term
    ``throughput * weight * light`` is clamped when ``clamp > 0``. Invalid lanes are zero; a per-ray background is
    read only on valid lanes that missed. The result has the common dtype of the float arrays (a background array
    included).
    """
    mis, clamp = _weights('emission', mis, clamp)
    per_ray = _per_ray(background)
    if not per_ray:
        background = _background(background)
    fields, valid = _emission_inputs(throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid)
    if per_ray:
        fields['background'] = _background_rays(background, valid.shape)
    dtype, f = _cast(fields)
    hit, delta, light_pdf = f['hit'], f['delta'], f['light_pdf']
    if mis:
        unweighted = delta | (light_pdf <= 0)
        weight = np.where(unweighted | ~hit, 1, power_heuristic(f['bsdf_pdf'], light_pdf)).astype(dtype)
    else:
        weight = np.ones(hit.shape, dtype)
    light = np.where(hit[..., None], f['emitted'], f['background'] if per_ray else np.asarray(background, dtype))
    term = (f['throughput'] * weight[..., None]) * light
    return _add(f['radiance'], _clamp(term, clamp), valid)


def direct(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta, bsdf_value, bsdf_pdf, valid, *,
           mis=True, clamp=0.):
    """Add one light sample per ray to the path radiance; returns the new radiance ``(nenv, nray, 3)``.

    throughput, radiance ``(nenv, nray, 3)``: the path state at the shaded vertex.
    unoccluded ``(nenv, nray)`` bool: the shadow ray reached the light. light_radiance ``(nenv, nray, 3)``: the
    radiance (or irradiance of a delta light) arriving along the sampled direction. light_pdf ``(nenv, nray)``: its
    solid-angle pdf (the selection probability for delta lights). light_delta ``(nenv, nray)`` bool: a point, spot
    or directional light. bsdf_value ``(nenv, nray, 3)``: the BSDF times ``|cos|`` toward the light. bsdf_pdf
    ``(nenv, nray)``: the pdf with which BSDF sampling would choose that direction. valid ``(nenv, nray)`` bool.

    The light is ``bsdf_value * light_radiance / light_pdf`` where ``unoccluded`` and ``light_pdf > 0``, else 0.
    Its weight is 1 for delta lights or when ``mis`` is False, else ``power_heuristic(light_pdf, bsdf_pdf)``. The
    added term ``throughput * weight * light`` is clamped when ``clamp > 0``. Invalid lanes are zero.
    """
    mis, clamp = _weights('direct', mis, clamp)
    fields, valid = _direct_inputs(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta,
                                   bsdf_value, bsdf_pdf, valid)
    dtype, f = _cast(fields)
    light_pdf = f['light_pdf']
    reached = f['unoccluded'] & (light_pdf > 0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        light = np.where(reached[..., None],
                         (f['bsdf_value'] * f['light_radiance']) / np.where(reached, light_pdf, 1)[..., None], 0)
    if mis:
        weight = np.where(f['light_delta'], 1, power_heuristic(light_pdf, f['bsdf_pdf'])).astype(dtype)
    else:
        weight = np.ones(light_pdf.shape, dtype)
    term = (f['throughput'] * weight[..., None]) * light.astype(dtype, copy=False)
    return _add(f['radiance'], _clamp(term, clamp), valid)


def advance(throughput, position, normal, wi, weight, pdf, delta, hit, rr, bounce, valid, *, rr_depth, epsilon):
    """Advance every path past one scattering event; returns a ``PathUpdate``.

    throughput ``(nenv, nray, 3)``: the path weight so far. position ``(nenv, nray, 3)``: the hit point.
    normal ``(nenv, nray, 3)``: the unit geometric normal there. wi ``(nenv, nray, 3)``: the sampled unit direction.
    weight ``(nenv, nray, 3)``: the BSDF sample weight ``f |cos| / pdf``. pdf ``(nenv, nray)``: its pdf.
    delta ``(nenv, nray)`` bool: it came from a delta lobe. hit ``(nenv, nray)`` bool: the ray hit a surface.
    rr ``(nenv, nray)``: a uniform in [0, 1) for Russian roulette. bounce: the index of this bounce, an int >= 0.
    valid ``(nenv, nray)`` bool. rr_depth: Russian roulette runs when ``bounce >= rr_depth``. epsilon: the absolute
    ray offset.

    ``alive = valid & hit & (max(weight) > 0)`` and ``throughput *= weight``. With Russian roulette,
    ``q = min(max component of throughput, 1)``, a path survives when ``rr < q`` and its throughput is divided by
    ``q``, which keeps the expectation. The next ray starts at ``offset_origin(position, normal, wi, epsilon)``
    along ``wi``; ``pdf`` and ``delta`` are carried. Every output of a lane that is not alive is zero.
    """
    rr_depth, epsilon, bounce = _roulette(rr_depth, epsilon, bounce)
    fields, valid = _advance_inputs(throughput, position, normal, wi, weight, pdf, delta, hit, rr, valid)
    dtype, f = _cast(fields)
    weight = f['weight']
    alive = valid & f['hit'] & (weight.max(axis=-1) > 0)
    throughput = f['throughput'] * weight
    if bounce >= rr_depth:
        q = np.minimum(throughput.max(axis=-1), 1)
        alive &= f['rr'] < q
        positive = q > 0
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            throughput = np.where(positive[..., None], throughput / np.where(positive, q, 1)[..., None], throughput)
    origin = offset_origin(f['position'], f['normal'], f['wi'], epsilon)
    keep = alive[..., None]
    return PathUpdate(throughput=np.where(keep, throughput, 0).astype(dtype, copy=False),
                      origin=np.where(keep, origin, 0).astype(dtype, copy=False),
                      direction=np.where(keep, f['wi'], 0).astype(dtype, copy=False),
                      pdf=np.where(alive, f['pdf'], 0).astype(dtype, copy=False),
                      delta=f['delta'] & alive,
                      alive=alive)
