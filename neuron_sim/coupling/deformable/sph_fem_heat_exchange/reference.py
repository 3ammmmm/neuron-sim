"""Conservative SPH to tetrahedral surface heat exchange."""

import numpy as np

from neuron_sim.coupling.deformable.sph_fem_coupling.reference import _samples


def _side(temperature, capacity, fixed, coordinates):
    shape = coordinates.shape[:2]
    temperature = np.asarray(temperature, dtype=coordinates.dtype)
    if temperature.shape != shape:
        raise ValueError('temperature must match coordinates')
    capacity = np.broadcast_to(np.asarray(capacity, dtype=coordinates.dtype), shape)
    fixed = np.broadcast_to(np.asarray(fixed, dtype=bool), shape)
    active = np.isfinite(temperature) & np.isfinite(capacity) & (capacity > 0)
    inverse = np.divide(1, capacity, out=np.zeros_like(temperature), where=active & ~fixed)
    return temperature, inverse, fixed, active


def _advance(temperature, inverse, fixed, heat):
    updated = temperature.copy()
    moving = (inverse != 0) & (heat != 0)
    updated[moving] += heat[moving] * inverse[moving]
    return updated, np.where(fixed, heat, 0)


def sph_fem_heat_exchange(pos, temperature, heat_capacity, valid, reference, tets, position,
                          node_temperature, node_capacity, faces, weights, smoothing_length,
                          conductance, dt, *, fixed=False, node_fixed=False, max_heat_rate=np.inf):
    """Exchange heat at ordered face samples (B,3) from one common snapshot.

    pos (E,N,3) and position (E,V,3) share precision. Temperatures match
    their first two axes; total capacities (J/K) and fixed masks broadcast.
    Invalid particles are excluded; a bad positive-weight node disables its
    sample. Fixed sites hold their input temperature and absorb fixed_heat.

    Each sample couples a normalized poly6 fluid average to a barycentric
    solid average. Scattering with the same weights gives each average an
    inverse capacity sum(w**2/C), omitting reservoirs. Integrate this isolated
    two-capacity mode exactly, then cap its step-average power. Conductance
    (W/K, zero for insulation) and max_heat_rate (W) broadcast to (E,B).
    dt is scalar or (E,). Shared samples add simultaneously, not as a joint
    implicit solve; large steps with overlapping supports can overshoot.

    fluid_weights is (E,B,N); sample_heat (J) is positive into the fluid.
    boundary_heat (E,) is net energy supplied by both sets of reservoirs.
    """
    pos, position = np.asarray(pos), np.asarray(position)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    if position.ndim != 3 or len(position) != len(pos) or position.dtype != dtype:
        raise ValueError('expected matching node environments and precision')
    radius = np.asarray(smoothing_length, dtype=dtype)
    step = np.asarray(dt, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (len(pos),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    step = np.broadcast_to(step, (len(pos),))[:, None]

    temperature, inverse, fixed, active = _side(temperature, heat_capacity, fixed, pos)
    active &= np.asarray(valid, dtype=bool) & np.isfinite(pos).all(axis=-1)
    node_temperature, node_inverse, node_fixed, usable = _side(node_temperature, node_capacity, node_fixed, position)
    faces = np.asarray(faces)
    weights = np.asarray(weights, dtype=dtype)
    field = np.where(usable, node_temperature, 0)[..., None]
    enabled, point, surface = _samples(reference, tets, position, field, faces, weights)
    enabled &= np.all(usable[:, faces] | (weights == 0), axis=-1)
    solid_temp = np.where(enabled, surface[..., 0], 0)
    gain = np.broadcast_to(np.asarray(conductance, dtype=dtype), enabled.shape)
    limit = np.broadcast_to(np.asarray(max_heat_rate, dtype=dtype), enabled.shape)
    if not np.all(np.isfinite(gain) & (gain >= 0) & (limit >= 0)):
        raise ValueError('expected finite nonnegative conductance and nonnegative max_heat_rate')

    delta = np.where(active[..., None], pos, 0)[:, None] - point[:, :, None]
    kernel = np.maximum(1 - np.sum(delta * delta, axis=-1) / (radius * radius), 0) ** 3
    kernel = np.where(enabled[..., None] & active[:, None], kernel, 0)
    total = kernel.sum(axis=-1, keepdims=True)
    fluid = np.divide(kernel, total, out=np.zeros_like(kernel), where=total > 0)
    fluid_temp = np.sum(fluid * np.where(active, temperature, 0)[:, None], axis=-1)
    response = np.sum(fluid**2 * inverse[:, None], axis=-1)
    response += np.sum(weights**2 * node_inverse[:, faces], axis=-1)
    exposure = gain * step
    factor = np.divide(-np.expm1(-exposure * response), response, out=exposure.copy(), where=response > 0)
    requested = np.where(total[..., 0] > 0, factor * (solid_temp - fluid_temp), 0)
    bound = np.multiply(limit, step, out=np.zeros_like(limit), where=step > 0)
    actual = np.clip(requested, -bound, bound)
    heat = np.sum(fluid * actual[..., None], axis=1)
    node_heat = np.zeros_like(node_temperature)
    np.add.at(node_heat, (np.arange(len(pos))[:, None, None], faces), -actual[..., None] * weights)
    updated, fixed_heat = _advance(temperature, inverse, fixed, heat)
    nodes, node_fixed_heat = _advance(node_temperature, node_inverse, node_fixed, node_heat)
    return dict(boundary_valid=enabled, boundary_pos=point, fluid_weights=fluid,
                fluid_temperature=fluid_temp, surface_temperature=solid_temp,
                requested_heat=requested, sample_heat=actual, heat=heat, node_heat=node_heat,
                temperature=updated, node_temperature=nodes, fixed_heat=fixed_heat,
                node_fixed_heat=node_fixed_heat, boundary_heat=-fixed_heat.sum(axis=1) - node_fixed_heat.sum(axis=1))
