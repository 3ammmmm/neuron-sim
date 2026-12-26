"""Double-acting fluid drives with fixed-step pressure integration."""

from typing import NamedTuple

import numpy as np


class DualChamberResult(NamedTuple):
    pressure: np.ndarray
    volume: np.ndarray
    supply_flow: np.ndarray
    return_flow: np.ndarray
    leakage: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    valid_volume: np.ndarray


def run(pressure, ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity,
        actuator_moment, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange,
        timestep, substeps, *, enabled=True) -> DualChamberResult:
    """Advance (nenv, nu, 2) pressures; pass the result pressure into the next call.

    Pairs are A/B. area and volumes at zero length are (nu, 2), as are
    lower/upper force bounds. Material and flow coefficients are (nu,).
    Moment is (nenv, nu, nv); other data and boolean enabled broadcast to
    (nenv, nu). Positive motion expands A and compresses B at constant speed.

    Positive ctrl supplies A and drains B; negative swaps ports. Openings
    saturate at unity and ports block reverse flow. Leakage is signed A to B.
    Returns initial volumes, rates used by the last forward Euler substep,
    and force from final pressures. Disabled drives or nonpositive/nonfinite
    volumes anywhere in the step hold pressure and produce zero rates and force.
    """
    dtype = pressure.dtype
    if pressure.ndim != 3 or pressure.shape[-1] != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu, 2) float pressures')
    shape = pressure.shape[:2]
    nu = shape[1]
    if actuator_moment.ndim != 3 or actuator_moment.shape[:2] != shape or actuator_moment.dtype != dtype:
        raise ValueError('expected (nenv, nu, nv) moment in pressure precision')
    pairs = area, volume0, forcerange
    coefficients = bulk_modulus, valve_coef, leak_coef
    for params, expected in ((pairs, (nu, 2)), (coefficients, (nu,))):
        for param in params:
            if param.shape != expected or param.dtype != dtype or not np.isfinite(param).all():
                raise ValueError('invalid drive parameter shape, precision or value')
    if (np.any(area <= 0) or np.any(bulk_modulus <= 0) or np.any(valve_coef < 0)
            or np.any(leak_coef < 0) or np.any(forcerange[:, 0] > forcerange[:, 1])):
        raise ValueError('invalid drive coefficients or force range')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected a finite nonnegative timestep')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected a positive integer substep count')
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    ctrl, supply, tank, length, velocity = (
        np.broadcast_to(np.asarray(field, dtype=dtype), shape)
        for field in (ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity)
    )

    signed_area = area * np.array([1, -1], dtype=dtype)
    volume = volume0 + length[..., None] * signed_area
    swept = velocity[..., None] * signed_area
    end = volume + dt * swept
    valid = np.all(np.isfinite(volume) & np.isfinite(end) & (volume > 0) & (end > 0), axis=-1)
    active = enabled & valid
    mask = active[..., None]
    start = np.where(mask, volume, 1)
    swept = np.where(mask, swept, 0)
    state = np.where(mask, pressure, 0)
    supply = np.where(active, supply, 0)[..., None]
    tank = np.where(active, tank, 0)[..., None]
    opening = np.clip(np.where(active, ctrl, 0), -1, 1)
    inlet = valve_coef[:, None] * np.stack((np.maximum(opening, 0), np.maximum(-opening, 0)), axis=-1)
    outlet = inlet[..., ::-1]
    step = dt / int(substeps)
    for index in range(substeps):
        inflow = inlet * np.sqrt(np.maximum(supply - state, 0))
        outflow = outlet * np.sqrt(np.maximum(state - tank, 0))
        leakage = leak_coef * (state[..., 0] - state[..., 1])
        net = inflow - outflow - swept + np.stack((-leakage, leakage), axis=-1)
        state = state + step * bulk_modulus[:, None] * net / (start + index * step * swept)

    raw = np.sum(signed_area * state, axis=-1)
    force = np.where(active, np.clip(raw, *forcerange.T), 0)
    load = np.einsum('euv,eu->ev', np.where(mask, actuator_moment, 0), force)
    return DualChamberResult(np.where(mask, state, pressure), volume, inflow, outflow, leakage, force, load, valid)
