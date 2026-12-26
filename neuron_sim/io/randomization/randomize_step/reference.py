"""Sample one addressed block and optionally install per-row model overrides."""

from math import prod

import numpy as np

from neuron_sim.io.randomization.randomize_step.static import (
    BINDING, INERTIA, MATERIAL, PARAMETERS, STATE, parameter_shapes)
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.randomization.randomize_contact_material.reference import randomize_contact_material
from neuron_sim.io.randomization.randomize_inertia.reference import randomize_inertia

__all__ = ['BINDING', 'randomize_step', 'run']


def randomize_step(*, material, inertia, ranges, seed, env_ids, episodes, channel, counts,
                   selected, apply=None, current=None):
    """Return a fresh row-aligned record. Pass its counts and record to continue.

    material and inertia are shared keyword arguments to randomize_contact_material
    and randomize_inertia (without ranges, samples, rotation or row inputs).
    ranges has shared [slot,10,2] additive material_offset and [body,...,2]
    mass_scale, shape_scale and com_offset bounds. Rotation is identity.

    selected[E] consumes one block, even for draw-only or rejected rows. apply[E]
    defaults to selected and must be a subset. A bad active body prevents both
    groups from being installed. History holds the last selected draw, not the
    last applied model. Slice/reorder all current fields together with the inputs;
    start a new record for a new stream, episode, model or parameter layout.
    """
    dtype = inertia['body_mass'].dtype
    nbody = len(inertia['body_mass'])
    if set(ranges) != set(PARAMETERS):
        raise ValueError('expected material and rigid body parameter groups')
    shapes = parameter_shapes(len(ranges['material_offset']), nbody)
    width = sum(map(prod, shapes))
    selected = np.asarray(selected)
    apply = selected if apply is None else np.asarray(apply)
    if apply.dtype != bool or apply.shape != selected.shape or selected.dtype != bool or np.any(apply & ~selected):
        raise ValueError('apply must be a boolean subset of selected')
    words, unit, advanced = env_random_stream(seed, env_ids, episodes, channel, counts,
                                              size=width, selected=selected, dtype=dtype)
    nenv = len(words)
    ids = np.asarray(env_ids, np.uint32)
    if np.unique(ids).size != nenv:
        raise ValueError('duplicate environment identity')
    result = dict(seed=np.full(nenv, seed, np.uint32), env_ids=ids.copy(),
                  episodes=np.array(episodes, np.uint32), channel=np.full(nenv, channel, np.uint32),
                  counts=np.array(counts, np.uint64))
    if current is not None:
        if not set(STATE).issubset(current):
            raise ValueError('incomplete randomization state')
        for name, value in result.items():
            if current[name].dtype != value.dtype or not np.array_equal(current[name], value):
                raise ValueError(f'wrong stream source or stale {name}')

    def remember(name, value):
        previous = np.zeros_like(value) if current is None else current[name]
        if previous.dtype != value.dtype or previous.shape != value.shape:
            raise ValueError(f'invalid history layout for {name}')
        result[name] = previous.copy()
        result[name][selected] = value[selected]

    remember('history_valid', selected)
    remember('history_start', result['counts'])
    remember('words', words)
    if current is not None:
        expected = current['history_start'] + np.uint64(width)
        if np.any(current['history_valid'] & (current['counts'] != expected)):
            raise ValueError('stream progress disagrees with last draw')
    result['counts'] = advanced
    start = 0
    for name, shape in zip(PARAMETERS, shapes, strict=True):
        bounds = ranges[name]
        if bounds.dtype != dtype or bounds.shape != (*shape, 2):
            raise ValueError(f'invalid range layout for {name}')
        low, high = bounds[..., 0], bounds[..., 1]
        if not np.isfinite(bounds).all() or np.any(low > high):
            raise ValueError(f'invalid bounds for {name}')
        stop = start + prod(shape)
        fraction = unit[:, start:stop].reshape(nenv, *shape)
        if name == 'material_offset':
            samples = fraction
        remember(name, np.where(low == high, low, (1 - fraction) * low + fraction * high))
        start = stop

    def previous_group(fields):
        return None if current is None else {name: current[name] for name in fields}

    bodies, bad = randomize_inertia(
        **inertia, mass_scale=result['mass_scale'], shape_scale=result['shape_scale'],
        com_offset=result['com_offset'], rotation=np.broadcast_to(np.eye(3, dtype=dtype), (nenv, nbody, 3, 3)),
        selected=apply, current=previous_group(INERTIA))
    applied = apply & ~bad
    geoms = randomize_contact_material(
        **material, samples=samples, ranges=ranges['material_offset'], env_ids=ids,
        selected=ids[applied], current=previous_group(MATERIAL))
    return dict(**result, **geoms, **bodies, applied=applied, bad=bad)


def run(model, data):
    """Adapter for a shared randomization specification and an initialized batch."""
    current = {name: getattr(data, name) for name in STATE}
    result = randomize_step(material=model.material, inertia=model.inertia, ranges=model.ranges,
                            seed=model.seed, channel=model.channel, env_ids=data.env_ids, episodes=data.episodes,
                            counts=data.counts, selected=data.selected, apply=data.apply, current=current)
    return data.replace(**result)
