"""Runtime winding groups with box and squared-current constraints."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'shared_current_limit',
    ('actuator_moment', 'target', 'lower', 'upper', 'weight', 'torque_constant', 'group_slots', 'budget', 'enabled'),
    ('current', 'actuator_force', 'qfrc_actuator', 'group_load', 'group_limited', 'limited', 'remaining', 'valid'),
)


def _repeat(cx, column, width):
    result = cx.temp(column.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), column)
    return result


def _sum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', result, values)
    cx.release(values)
    return result


def _load(cx, values):
    return _sum(cx, cx.binary('mul', values, values))


def _sum_rows(cx, destination, terms):
    cx.issue('copy', destination, terms.rows(0, 1))
    for index in range(1, terms.shape[0]):
        cx.issue('add', destination, destination, terms.rows(index, 1))
    cx.release(terms)


def _finite(cx, values):
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _membership(cx, fields):
    slots = fields['group_slots']
    channels = fields['target'].shape[0]
    enabled = cx.binary('ge', fields['enabled'], 1)
    good = cx.temp(channels, 1)
    finite = _finite(cx, fields['actuator_moment'])
    cx.issue('min_cols', good, finite)
    cx.release(finite)
    for name in ('target', 'lower', 'upper', 'weight', 'torque_constant'):
        finite = _finite(cx, fields[name])
        cx.issue('mul', good, good, finite)
        cx.release(finite)
    for bad in (cx.binary('greater', fields['lower'], fields['upper']), cx.binary('le', fields['weight'], 0.)):
        cx.issue('lt', bad, bad, .5)
        cx.issue('mul', good, good, bad)
        cx.release(bad)
    invalid = cx.binary('lt', good, .5)
    cx.issue('mul', invalid, invalid, enabled)
    cx.issue('mul', good, good, enabled)
    cx.release(enabled)
    out_of_range = cx.binary('lt', slots, -1)
    above = cx.binary('ge', slots, channels)
    cx.issue('add', out_of_range, out_of_range, above)
    cx.release(above)
    errors = _sum(cx, out_of_range)
    active = cx.temp(channels, 1)
    masks = []
    for channel in range(channels):
        mask = cx.binary('ge', slots, channel)
        below = cx.binary('lt', slots, channel + 1)
        cx.issue('mul', mask, mask, below)
        cx.release(below)
        masks.append(mask)
        membership = cx.temp(slots.shape[0], 1)
        cx.issue('sum_cols', membership, mask)
        count = active.rows(channel, 1)
        _sum_rows(cx, count, cx.binary('copy', membership))
        bad = cx.binary('ge', count, 2)
        cx.issue('add', bad, bad, invalid.rows(channel, 1))
        cx.issue('mul_rows', membership, membership, bad)
        cx.issue('add', errors, errors, membership)
        cx.release(membership)
        cx.release(bad)
    cx.release(invalid)
    cx.issue('mul', active, active, good)
    cx.release(good)
    cx.issue('lt', errors, errors, .5)
    return masks, active, errors


def _clip(cx, values, lower, upper):
    for bound, left, right in ((lower, lower, values), (upper, values, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', values, bound, outside)
        cx.release(outside)
    return values


def _trial(cx, dual, target, lower, upper, weight):
    denominator = _repeat(cx, dual, target.shape[1])
    cx.issue('add', denominator, denominator, weight)
    value = emit_recip(cx, denominator)
    cx.release(denominator)
    cx.issue('mul', value, value, weight)
    cx.issue('mul', value, value, target)
    return _clip(cx, value, lower, upper)


def _project(cx, budget, target, lower, upper, weight):
    minimum = _clip(cx, cx.binary('fill', target, 0.), lower, upper)
    floor = _load(cx, minimum)
    current = _clip(cx, cx.binary('copy', target), lower, upper)
    demand = _load(cx, current)
    limited = cx.binary('greater', demand, budget)
    cx.release(demand)
    tight = cx.binary('greater', budget, floor)
    cx.issue('mul', tight, tight, limited)
    cx.release(floor)

    low = cx.binary('fill', budget, 2.**-126)
    high = cx.binary('fill', budget, 2.**127)
    middle = cx.binary('fill', budget, 1.)
    for step in (64, 32, 16, 8, 4, 2, 1, 0) + (None,) * 25:
        if step is None:
            cx.issue('sub', middle, high, low)
            cx.issue('scale', middle, middle, .5)
            cx.issue('add', middle, low, middle)
        trial = _trial(cx, middle, target, lower, upper, weight)
        load = _load(cx, trial)
        cx.release(trial)
        excess = cx.binary('greater', load, budget)
        cx.release(load)
        fits = cx.binary('lt', excess, .5)
        cx.issue('copy_if', low, middle, excess)
        cx.issue('copy_if', high, middle, fits)
        if step:
            larger = cx.binary('scale', middle, 2.**step)
            cx.issue('scale', middle, middle, 2.**-step)
            if step == 1:
                below = cx.binary('greater', low, middle)
                cx.issue('copy_if', middle, low, below)
                cx.release(below)
            cx.issue('copy_if', middle, larger, excess)
            cx.release(larger)
        cx.release(excess)
        cx.release(fits)
    cx.release(low)
    cx.release(middle)
    projected = _trial(cx, high, target, lower, upper, weight)
    cx.release(high)
    for mask, source, destination in ((tight, projected, minimum), (limited, minimum, current)):
        expanded = _repeat(cx, mask, target.shape[1])
        cx.issue('copy_if', destination, source, expanded)
        cx.release(expanded)
    cx.release(tight)
    cx.release(projected)
    cx.release(minimum)
    load = _load(cx, current)
    remaining = cx.binary('sub', budget, load)
    valid = _finite(cx, remaining)
    feasible = cx.binary('ge', remaining, 0.)
    cx.issue('mul', valid, valid, feasible)
    cx.release(feasible)
    return current, load, limited, remaining, valid


def emit(cx, fields):
    """Gather runtime slots, project all groups together, then scatter and reduce."""
    slots = fields['group_slots']
    width = slots.shape[1]
    channels, nv = fields['actuator_moment'].shape
    masks, active, input_valid = _membership(cx, fields)
    gathered = []
    for name in ('target', 'lower', 'upper', 'weight'):
        safe = cx.select(active, fields[name], 0.)
        repeated = _repeat(cx, safe, width)
        cx.release(safe)
        values = cx.binary('fill', slots, 0.)
        for channel, mask in enumerate(masks):
            term = cx.binary('mul_rows', mask, repeated.rows(channel, 1))
            cx.issue('add', values, values, term)
            cx.release(term)
        cx.release(repeated)
        gathered.append(values)
    missing = cx.binary('le', gathered[3], 0.)
    cx.issue('add', gathered[3], gathered[3], missing)
    cx.release(missing)
    actual, load, group_limited, remaining, valid = _project(cx, fields['budget'], *gathered)
    cx.issue('mul', valid, valid, input_valid)
    cx.release(input_valid)
    for values in gathered:
        cx.release(values)
    current = cx.temp(channels, 1)
    for channel, mask in enumerate(masks):
        terms = _sum(cx, cx.binary('mul', actual, mask))
        cx.release(mask)
        _sum_rows(cx, current.rows(channel, 1), terms)
    cx.release(actual)
    target = cx.select(active, fields['target'], 0.)
    limited = cx.binary('greater', current, target)
    less = cx.binary('greater', target, current)
    cx.issue('add', limited, limited, less)
    cx.release(less)
    cx.release(target)
    force = cx.select(active, fields['torque_constant'], 0.)
    cx.issue('mul', force, force, current)
    enabled_axes = _repeat(cx, active, nv)
    cx.release(active)
    moment = cx.select(enabled_axes, fields['actuator_moment'], 0.)
    cx.release(enabled_axes)
    torque = _repeat(cx, force, nv)
    cx.issue('mul', moment, moment, torque)
    cx.release(torque)
    generalized = cx.temp(1, nv)
    _sum_rows(cx, generalized, moment)
    return current, force, generalized, load, group_limited, limited, remaining, valid


def build(m=None, G=1, *, nu=None, nv=None, ngroup=None, nslot=None):
    sizes = (nu, nv, ngroup, nslot)
    if m is not None:
        names = ('nu', 'nv', 'ngroup', 'nslot')
        sizes = tuple(getattr(m, name) if size is None else size for name, size in zip(names, sizes, strict=True))
        return m.cache((__name__, G, *sizes), lambda: build(G=G, **dict(zip(names, sizes, strict=True))))
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive nu, nv, ngroup and nslot capacities')
    cx = _conv.Context(G)
    dimensions = {'actuator_moment': (nu, nv), 'group_slots': (ngroup, nslot), 'budget': (ngroup, 1)}
    integers = ('group_slots', 'enabled')
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*dimensions.get(name, (nu, 1)), dtype=nl.int32 if name in integers else nl.float32)
    outputs = []
    for name, tile in zip(BINDING.writes, emit(cx, cx.fields), strict=True):
        if name in ('group_limited', 'limited', 'valid'):
            bits = cx.temp(*tile.shape, dtype=nl.int32)
            cx.issue('copy', bits, tile)
            cx.release(tile)
            tile = bits
        outputs.append(tile.slot)
    outputs = tuple(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(moment, target, lower, upper, weight, constant, slots, budget, enabled):
        inputs = (moment, target, lower, upper, weight, constant, slots, budget, enabled)
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        _conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
