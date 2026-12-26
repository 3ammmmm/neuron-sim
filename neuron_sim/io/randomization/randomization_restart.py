"""Lossless randomize_step checkpoints as named, pickle-free arrays."""

from math import prod

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.randomization.randomize_step.static import INERTIA, MATERIAL, PARAMETERS, SOURCE, STATE, parameter_shapes

OPERATOR = Operator(
    name="randomization_restart",
    summary="Save and restore randomize_step stream state as named, pickle-free arrays.",
    reference=(),
    kernel=(),
    static=(),
    host=("save_randomization", "restore_randomization"),
    device_entry=None,
    status="reference",
    internal=False,
)

_COUNTERS = ('counts', 'history_start')
_WORDS = (*SOURCE[:-1], 'words')


def _configuration(material, inertia, ranges):
    mass = inertia['body_mass']
    dtype = mass.dtype
    bodies, geoms, slots = len(mass), len(material['group']), len(ranges['material_offset'])
    shapes = parameter_shapes(slots, bodies)
    if dtype not in (np.float32, np.float64) or set(ranges) != set(PARAMETERS):
        raise ValueError('invalid randomization configuration')
    config = {}
    layout = {name: (np.uint32, ()) for name in SOURCE[:-1]}
    layout.update({name: (np.uint64, ()) for name in _COUNTERS})
    layout.update(history_valid=(bool, ()), words=(np.uint32, (sum(map(prod, shapes)),)))

    def register(name, value, shape):
        if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'invalid configuration: {name}')
        config['config_' + name] = value

    for name, shape in zip(PARAMETERS, shapes, strict=True):
        bounds = ranges[name]
        register(name, bounds, (*shape, 2))
        if np.any(bounds[..., 0] > bounds[..., 1]):
            raise ValueError(f'unordered bounds: {name}')
        layout[name] = dtype, shape
    for name, columns in zip(MATERIAL, (3, 2, 5), strict=True):
        register(name, material[name], (geoms, columns))
        layout[name] = dtype, (geoms, columns)
    for name, tail in zip(INERTIA[:3], ((), (3,), (3, 3)), strict=True):
        register(name, inertia[name], (bodies, *tail))
        layout[name] = dtype, (bodies, *tail)
    layout['reference_inertia'] = layout['body_inertia']
    register('reference', inertia['reference'], (bodies, 3))
    group = np.asarray(material['group'])
    if group.shape != (geoms,) or group.dtype.kind not in 'iu' or np.any(group < 0) or np.any(group >= slots):
        raise ValueError('invalid group')
    fixed = inertia.get('fixed')
    if fixed is None:
        fixed = np.zeros(bodies, bool)
    floor = np.asarray(material.get('min_timeconst', 0), dtype)
    if fixed.dtype != bool or fixed.shape != (bodies,) or floor.ndim or not np.isfinite(floor) or floor < 0:
        raise ValueError('invalid fixed mask or minimum time constant')
    config.update(config_group=group, config_fixed=fixed, config_min_timeconst=floor)
    return config, layout


def _ids(values):
    ids = np.asarray(values)
    if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.any(ids < 0)
            or np.any(ids > 0xffffffff) or len(np.unique(ids)) != len(ids)):
        raise ValueError('expected unique uint32 environment IDs')
    return ids.astype(np.uint32, copy=False)


def _read(record, layout, packed=False):
    if not set(STATE).issubset(record):
        raise ValueError('incomplete randomization state')
    nenv = record['env_ids'].size
    state = {}
    for name in STATE:
        value = record[name]
        dtype, shape = layout[name]
        if packed and name in _COUNTERS:
            dtype, shape = np.int32, (2,)
        elif packed and name in _WORDS:
            dtype = np.int32
        if value.dtype != dtype or value.shape != (nenv, *shape):
            raise ValueError(f'invalid layout: {name}')
        if packed and name in _COUNTERS:
            low, high = value.view(np.uint32).astype(np.uint64).T
            value = low | (high << 32)
        elif packed and name in _WORDS:
            value = value.view(np.uint32)
        state[name] = value
    _ids(state['env_ids'])
    for name in ('seed', 'channel'):
        if nenv and np.any(state[name] != state[name][0]):
            raise ValueError(f'mixed {name}')
    advanced = state['history_start'] + np.uint64(state['words'].shape[1])
    if np.any(state['history_valid'] & (advanced != state['counts'])):
        raise ValueError('inconsistent stream progress')
    return state


def save_randomization(current, *, material, inertia, ranges):
    """Copy persistent binding fields, not per-call applied/bad diagnostics.

    Unsigned fields use int32 bit patterns, counters in low/high order.
    The returned mapping can be stored directly with np.savez.
    """
    config, layout = _configuration(material, inertia, ranges)
    state = _read(current, layout)
    archive = {name: value.copy() for name, value in config.items()}
    for name, value in state.items():
        if name in _COUNTERS:
            value = np.stack((value, value >> 32), axis=1).astype(np.uint32)
        archive[name] = value.view(np.int32).copy() if name in _WORDS + _COUNTERS else value.copy()
    return archive


def _indices(available, requested):
    order = np.argsort(available)
    positions = np.searchsorted(available, requested, sorter=order)
    if np.any(positions == len(order)) or not np.array_equal(available[order[positions]], requested):
        raise ValueError('unknown environment identity')
    return order[positions]


def restore_randomization(archive, *, material, inertia, ranges, env_ids=None, current=None):
    """Return a fresh randomize_step current record without consuming any words.

    By default restore every archived ID. Without current, return requested
    IDs in request order. With current, replace those IDs in destination order,
    including their saved episodes, leaving all other rows unchanged.
    """
    config, layout = _configuration(material, inertia, ranges)
    if set(archive) != set(config).union(STATE):
        raise ValueError('invalid archive fields')
    for name, expected in config.items():
        saved = archive[name]
        if saved.dtype != expected.dtype or saved.shape != expected.shape or saved.tobytes() != expected.tobytes():
            raise ValueError(f'incompatible {name}')
    source = _read(archive, layout, packed=True)
    requested = source['env_ids'] if env_ids is None else _ids(env_ids)
    rows = _indices(source['env_ids'], requested)
    if current is None:
        return {name: value[rows] for name, value in source.items()}
    target = _read(current, layout)
    destinations = _indices(target['env_ids'], requested)
    for name in ('seed', 'channel'):
        if not np.array_equal(target[name][destinations], source[name][rows]):
            raise ValueError(f'incompatible {name}')
    result = {name: value.copy() for name, value in target.items()}
    for name in STATE:
        result[name][destinations] = source[name][rows]
    return result
