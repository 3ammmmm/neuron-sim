"""Backward Euler heat exchange between PBD material points and rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class RigidHeat(NamedTuple):
    temperature: np.ndarray
    body_temperature: np.ndarray
    material_temperature: np.ndarray
    heat: np.ndarray
    node_heat: np.ndarray
    body_heat: np.ndarray
    fixed_heat: np.ndarray
    body_fixed_heat: np.ndarray
    active: np.ndarray


def pbd_rigid_heat(timestep, temperature, capacity, fixed, valid,
                   body_temperature, body_capacity, body_fixed, body_valid,
                   bindings, weights, body_id, resistance, constraint_valid) -> RigidHeat:
    """Advance one step without changing inputs. Node/body fields are (E,P)/(E,B).

    Shared bindings (C,N) and body_id (C,) select endpoints. Weights (E,C,N)
    interpolate step-start material_temperature. Positive heat (E,C) goes
    to the body, driven by the end-of-step temperature drop across resistance.
    Endpoint heats are signed gains, split into stored and fixed-reservoir
    fields. Disabled or padded links have zero diagnostics.
    """
    dtype = temperature.dtype
    if temperature.ndim != 2 or body_temperature.ndim != 2 or len(body_temperature) != len(temperature):
        raise ValueError('expected node and body temperature batches')
    if bindings.ndim != 2 or not bindings.shape[1] or body_id.shape != (len(bindings),):
        raise ValueError('expected (C,N) bindings and (C,) body_id')
    nenv, nodes = temperature.shape
    bodies = body_temperature.shape[1]
    links = (nenv, len(bindings))
    for indices, size in ((bindings, nodes), (body_id, bodies)):
        if indices.dtype.kind not in 'iu' or np.any((indices < 0) | (indices >= size)):
            raise ValueError('expected in-range integer indices')
    for shape, fields, masks in (
        (temperature.shape, (temperature, capacity), (fixed, valid)),
        (body_temperature.shape, (body_temperature, body_capacity), (body_fixed, body_valid)),
        (links, (resistance,), (constraint_valid,)),
        ((*links, bindings.shape[1]), (weights,), ()),
    ):
        if any(field.shape != shape for field in (*fields, *masks)):
            raise ValueError(f'expected shape {shape}')
        if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
            raise TypeError('expected matching float32 or float64 fields')
        if any(mask.dtype != np.bool_ for mask in masks):
            raise TypeError('expected boolean masks')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    active = constraint_valid & valid[:, bindings].all(axis=-1) & body_valid[:, body_id]
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=-1) - 1) > bindings.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected normalized nonnegative weights')
    if np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=1) == 0):
        raise ValueError('expected distinct nodes within each binding')
    if not np.isfinite(resistance[active]).all() or np.any(resistance[active] <= 0):
        raise ValueError('expected positive finite resistance')

    incidence = np.zeros((*links, nodes + bodies), dtype)
    env, row = np.nonzero(active)
    incidence[env[:, None], row[:, None], bindings[row]] = bary
    incidence[env, row, nodes + body_id[row].astype(np.intp)] = -1
    initial = np.concatenate((temperature, body_temperature), axis=1)
    capacities = np.concatenate((capacity, body_capacity), axis=1)
    held = np.concatenate((fixed, body_fixed), axis=1)
    selected = incidence.any(axis=1)
    free = selected & ~held
    if not np.isfinite(initial[selected]).all():
        raise ValueError('expected finite endpoint temperatures')
    if not np.isfinite(capacities[free]).all() or np.any(capacities[free] <= 0):
        raise ValueError('expected positive finite free capacities')
    inverse = np.zeros_like(initial)
    inverse[free] = 1 / capacities[free]
    material = np.zeros(links, dtype)
    samples = temperature[env[:, None], bindings[row]]
    material[active] = (bary * np.where(bary > 0, samples, 0)).sum(axis=-1)
    drop = material.copy()
    drop[active] -= body_temperature[env, body_id[row]]
    transpose = incidence.swapaxes(1, 2)
    system = (incidence * inverse[:, None]) @ transpose
    diagonal = np.arange(len(bindings))
    system[:, diagonal, diagonal] += np.where(active, resistance, dt) / dt
    lower, failed = _chol.factor(system)
    if failed.any():
        raise ValueError('heat network lost positive definiteness')
    heat = _chol.solve(lower, drop)
    gain = -(transpose @ heat[..., None])[..., 0]
    stored = np.where(free, gain, 0)
    reservoir = np.where(held & selected, gain, 0)
    updated = initial.copy()
    change = free & (stored != 0)
    updated[change] += stored[change] * inverse[change]
    return RigidHeat(updated[:, :nodes], updated[:, nodes:], material, heat,
                     stored[:, :nodes], stored[:, nodes:], reservoir[:, :nodes], reservoir[:, nodes:], active)
