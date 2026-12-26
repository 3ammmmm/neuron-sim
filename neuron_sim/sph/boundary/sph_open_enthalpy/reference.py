"""Integrated thermal and species transfers at fixed-capacity SPH openings."""

import numpy as np

from neuron_sim.sph.boundary.sph_open_boundary.reference import sph_open_boundary


def _validate(fields, active, dtype):
    shape = fields['mass'].shape
    for name in ('temperature', 'heat_capacity', 'concentration', 'material_id'):
        field = fields[name]
        if name == 'concentration':
            if field.shape[:-1] != shape or not field.shape[-1]:
                raise ValueError('expected one or more concentration channels per particle')
        elif field.shape != shape:
            raise ValueError(f'incompatible {name} shape')
        if name == 'material_id':
            if field.dtype.kind != 'i' or np.any(field[active] < 0):
                raise ValueError('expected nonnegative signed material IDs')
        elif field.dtype != dtype or not np.isfinite(field[active]).all():
            raise ValueError(f'expected finite {name} matching position precision')
    concentration = fields['concentration'][active]
    if np.any((concentration < 0) | (concentration > 1)) or np.any(fields['heat_capacity'][active] <= 0):
        raise ValueError('expected concentrations in [0,1] and positive total heat capacity')


def _transfer(fields, mask):
    enthalpy = np.zeros_like(fields['mass'])
    species = np.zeros_like(fields['concentration'])
    enthalpy[mask] = fields['heat_capacity'][mask] * fields['temperature'][mask]
    species[mask] = fields['mass'][mask, None] * fields['concentration'][mask]
    return enthalpy.sum(axis=1), species.sum(axis=1)


def sph_open_enthalpy(state, planes, samples, rate, dt, budget, cursor, next_id, reset=False, *, history_fields=()):
    """Apply sph_open_boundary and book old departures and committed births separately.

    Add material_id, temperature, total particle heat_capacity (E,N) and
    concentration (E,N,C) to state and the corresponding (E,I,S,...) samples.
    Supply all material properties in samples, but omit cumulative_exchange
    and any extra history_fields: these restart at zero for each new ID.
    Retired, unoccupied slots have material_id -1. Inputs are not modified.

    In addition to the boundary results, enthalpy_in/out (E,) use C*T with
    zero reference temperature; species_in/out (E,C) use mass times each
    independent concentration. Net change is in minus out, not divided by dt.
    """
    dtype = state['pos'].dtype
    reset = np.broadcast_to(np.asarray(reset, bool), (len(state['pos']),))
    _validate(state, state['valid'] & ~reset[:, None], dtype)
    _validate(samples, ~reset, dtype)
    records = dict(samples)
    history = set(history_fields)
    if 'cumulative_exchange' in state:
        history.add('cumulative_exchange')
    for name in history:
        if name in records or name not in state:
            raise ValueError(f'history must be state-only: {name}')
        field = state[name]
        records[name] = np.broadcast_to(np.zeros((), field.dtype), samples['mass'].shape + field.shape[2:])

    result = sph_open_boundary(state, planes, records, rate, dt, budget, cursor, next_id, reset)
    updated = result['state']
    cleared = (result['removed'] | reset[:, None]) & ~updated['valid']
    updated['material_id'][cleared] = -1
    result['enthalpy_out'], result['species_out'] = _transfer(state, result['removed'])
    result['enthalpy_in'], result['species_in'] = _transfer(updated, result['inlet'] >= 0)
    return result
