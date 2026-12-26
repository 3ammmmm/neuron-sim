"""Independent mechanical and convection clocks on a shared tetrahedral mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_thermal_clock.static import BINDING as BINDING
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.thermal.fem_surface_convection.reference import fem_surface_convection


class FemThermalClock(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    temperature: np.ndarray
    time: np.ndarray
    pending_heat: np.ndarray
    pending_dt: np.ndarray
    next_thermal_time: np.ndarray
    remaining_dt: np.ndarray
    advanced_dt: np.ndarray
    substeps: np.ndarray
    updates: np.ndarray
    last_thermal_time: np.ndarray
    committed_heat: np.ndarray
    support_heat: np.ndarray


def fem_thermal_clock(
    position, velocity, temperature, time, pending_heat, pending_dt, next_thermal_time, remaining_dt,
    dt, mechanical_dt, thermal_period, max_substeps, acceleration, fixed, capacity, ambient, coefficient,
    thermal_fixed=False, insulated=False, *, reference, tets, faces, lame_lambda, lame_mu, bulk, shear, density,
) -> FemThermalClock:
    """Advance up to max_substeps per environment, adding dt to outstanding work.

    Pass the first eight outputs back as state (dt=0 drains backlog). Clocks
    are (env,), heat and temperature (env,node), motion (env,node,3). Mesh
    and material are shared. Supply a positive mechanical step limit, e.g.
    from fem_stable_step; the last mechanical step may be short.

    Hold the entry surface until mechanical commit. Split its heat integral
    at every thermal deadline, using the latest committed temperature. At a
    tie install motion first, then consume the old surface's accumulated heat.
    Per-call committed_heat includes support_heat; last_thermal_time is zero
    if updates is zero. The next deadline must be strictly in the future.
    Compare absolute endpoints in state precision without rounding a future
    deadline into the frame. Integrate durations relative to frame entry.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape:
        raise ValueError('expected (env,node,3) motion')
    if temperature.shape != position.shape[:2] or pending_heat.shape != temperature.shape:
        raise ValueError('expected (env,node) thermal state')
    nenv = len(position)
    clocks = time, pending_dt, next_thermal_time, remaining_dt
    if any(value.shape != (nenv,) for value in clocks):
        raise ValueError('expected (env,) clocks')
    if dtype not in (np.float32, np.float64) or any(
        value.dtype != dtype for value in (velocity, temperature, pending_heat, *clocks)
    ):
        raise TypeError('state must share float32 or float64 precision')
    dt, limit, period = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,))
                         for value in (dt, mechanical_dt, thermal_period))
    budget = np.broadcast_to(max_substeps, (nenv,))
    if budget.dtype.kind not in 'iu' or np.any(budget < 0) or np.any(budget > np.iinfo(np.int32).max):
        raise ValueError('expected nonnegative int32 substep budgets')
    if not np.isfinite((*clocks, dt, limit, period)).all() or np.any(
        (pending_dt < 0) | (remaining_dt < 0) | (dt < 0) | (limit <= 0) | (period <= 0) | (next_thermal_time <= time)
    ):
        raise ValueError('invalid clock or duration')
    capacity = np.broadcast_to(np.asarray(capacity, dtype=dtype), temperature.shape)
    thermal_fixed = np.broadcast_to(thermal_fixed, temperature.shape)
    if thermal_fixed.dtype != np.bool_ or not np.all(capacity[~thermal_fixed] > 0):
        raise ValueError('expected boolean thermal constraints and positive free capacity')

    position, velocity, temperature, heat = (value.copy() for value in (position, velocity, temperature, pending_heat))
    cursor, elapsed, deadline = (value.copy() for value in clocks[:3])
    requested = remaining_dt + dt
    if not np.isfinite(requested).all():
        raise FloatingPointError('unrepresentable duration')
    advanced = np.zeros_like(time)
    substeps = np.zeros(nenv, dtype=np.int32)
    updates = np.zeros_like(substeps)
    last = np.zeros_like(time)
    committed = np.zeros_like(heat)
    while np.any(moving := (advanced < requested) & (substeps < budget)):
        substeps[moving] += 1
        target = np.minimum(requested, substeps.astype(dtype) * limit)
        step = np.where(moving, target - advanced, 0)
        end = np.where(moving, time + target, cursor)
        if np.any(moving & ((end <= cursor) | ~np.isfinite(end))):
            raise FloatingPointError('mechanical clock cannot advance')
        motion = fem_elastic_step(
            reference, tets, position, velocity, lame_lambda, lame_mu, bulk, shear, density,
            acceleration, True, fixed, step[:, None],
        ).nodal
        offset = advanced.copy()
        while np.any(active := cursor < end):
            stop = np.minimum(end, deadline)
            finish = active & (stop == end)
            endpoint = np.where(stop == end, target, stop - time)
            span = endpoint - offset
            offset = endpoint
            exchange = fem_surface_convection(
                tets, faces, position, temperature, capacity, ambient, coefficient, span, True, insulated,
            )
            heat[active] += exchange.nodal_heat[active]
            elapsed[active] += span[active]
            cursor = stop
            position[finish] = motion.position[finish]
            velocity[finish] = motion.velocity[finish]
            due = active & (cursor == deadline)
            free = due[:, None] & ~thermal_fixed & (heat != 0)
            temperature[free] += heat[free] / capacity[free]
            committed[due] += heat[due]
            heat[due] = 0
            elapsed[due] = 0
            updates[due] += 1
            last[due] = deadline[due]
            deadline[due] = next_thermal_time[due] + updates[due].astype(dtype) * period[due]
            if np.any(due & ((deadline <= cursor) | ~np.isfinite(deadline))):
                raise FloatingPointError('thermal clock cannot advance')
        advanced[moving] = target[moving]
    return FemThermalClock(
        position, velocity, temperature, cursor, heat, elapsed, deadline, requested - advanced,
        advanced, substeps, updates, last, committed, np.where(thermal_fixed, committed, 0),
    )
