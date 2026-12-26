"""Mass-metered inlet allocation on resident, fixed-capacity MPM records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

_FIELDS = ('particle_position', 'particle_velocity', 'particle_mass', 'volume', 'material',
           'particle_valid', 'deformation_gradient', 'affine', 'history')
_INITIAL = tuple('initial_' + name for name in _FIELDS[1:])
_STATE = _FIELDS + ('remaining', 'cursor')
BINDING = Binding('mpm_inlet_spawn', _STATE + _INITIAL + ('mass_rate', 'samples', 'dt'),
                  _STATE + ('entry_inlet', 'count', 'supplied_mass', 'released_mass', 'momentum'))


def _op(cx, name, dst, left, right):
    cx.ops.append((name, dst.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
    cx.instructions['Vector'] += cx.G if name == 'prefix' else 1


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'prefix':
            ones = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.tensor_tensor_scan(dst=dst[:, group, :, 0], data0=ones[:, group, :, 0],
                                        data1=src[:, group, :, 0], initial=0., op0=nl.multiply, op1=nl.add)
        elif op == 'put':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(2, dst.shape[2]),
                                        predicate=mask.broadcast(3, dst.shape[3]))
        elif op == 'sum_slots':
            nisa.tensor_reduce(dst=dst, data=src.permute((0, 1, 3, 2)), axis=(3,), op=nl.add,
                               engine=nisa.vector_engine)
        elif op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('affordable', 'shift', 'advance'):
            func = nl.less_equal if op == 'affordable' else (nl.subtract if op == 'shift' else nl.add)
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _wrap(cx, value, period, capacity):
    for bit in reversed(range(((capacity + period - 1) // period).bit_length())):
        step = float(period << bit)
        high = cx.binary('ge', value, step)
        reduced = cx.binary('offset', value, -step)
        cx.issue('copy_if', value, reduced, high)
        cx.release(high)
        cx.release(reduced)


def _allocate(cx, out, period, mass, balance, counts, cursor):
    fields = cx.fields
    capacity = fields['particle_valid'].shape[0]
    enabled = fields['initial_particle_valid']
    free = cx.binary('lt', fields['particle_valid'], 1.)
    ones = cx.binary('fill', free, 1.)
    rank = cx.temp(capacity, 1)
    _op(cx, 'prefix', rank, free, ones)
    cx.release(ones)
    owner = cx.temp(1, 1, nl.int32)
    for inlet in range(counts.shape[0]):
        cost = cx.binary('mul_rows', rank, mass.rows(inlet, 1))
        take = cx.binary('ge', rank, 1.)
        cx.issue('mul', take, take, free)
        cx.issue('mul_rows', take, take, enabled.rows(inlet, 1))
        _op(cx, 'affordable', cost, cost, balance.rows(inlet, 1))
        cx.issue('mul', take, take, cost)
        cx.release(cost)
        count = counts.rows(inlet, 1)
        _op(cx, 'sum_slots', count, take, None)
        cx.issue('fill', owner, owner, inlet)
        _op(cx, 'put', out['entry_inlet'], owner, take)
        for name in _FIELDS[1:]:
            if name in out:
                _op(cx, 'put', out[name], fields['initial_' + name].rows(inlet, 1), take)
        sample = cx.binary('offset', rank, -1.)
        _op(cx, 'advance', sample, sample, cursor.rows(inlet, 1))
        _wrap(cx, sample, period, capacity)
        match = cx.temp(capacity, 1)
        for index in range(period):
            _op(cx, 'equal', match, sample, float(index))
            cx.issue('mul', match, match, take)
            position = fields['samples'].rows(inlet * period + index, 1)
            _op(cx, 'put', out['particle_position'], position, match)
        _op(cx, 'shift', rank, rank, count)
        for tile in (match, sample, take):
            cx.release(tile)
    for tile in (owner, free, rank):
        cx.release(tile)
    cx.issue('add', cursor, cursor, counts)
    _wrap(cx, cursor, period, capacity)


def emit(cx, period):
    """Return new state and flux tiles, leaving input tiles untouched."""
    fields = cx.fields
    out = {}
    for name in _FIELDS:
        if name in fields:
            source = fields[name]
            out[name] = cx.temp(*source.shape, cx.dtypes[source.slot])
            cx.issue('copy', out[name], source)
    if 'particle_valid' in fields:
        entry = out['entry_inlet'] = cx.temp(*fields['particle_valid'].shape, nl.int32)
        cx.issue('fill', entry, entry, -1)
    if 'mass_rate' not in fields:
        return out
    rows = fields['mass_rate'].shape[0]
    enabled = fields['initial_particle_valid']
    mass = cx.select(enabled, fields['initial_particle_mass'], 1.)
    supplied = out['supplied_mass'] = cx.select(enabled, fields['mass_rate'], 0.)
    cx.issue('mul_rows', supplied, supplied, fields['dt'])
    balance = out['remaining'] = cx.binary('add', fields['remaining'], supplied)
    counts = cx.temp(rows, 1)
    cursor = cx.temp(rows, 1)
    cx.issue('copy', cursor, fields['cursor'])
    if 'particle_valid' in fields:
        _allocate(cx, out, period, mass, balance, counts, cursor)
    else:
        cx.issue('fill', counts, counts, 0.)
    for name, value in (('cursor', cursor), ('count', counts)):
        out[name] = cx.temp(rows, 1, nl.int32)
        cx.issue('copy', out[name], value)
    released = out['released_mass'] = cx.binary('mul', counts, mass)
    cx.issue('sub', balance, balance, released)
    momentum = out['momentum'] = cx.temp(rows, 3)
    for axis in range(3):
        velocity = cx.select(counts, fields['initial_particle_velocity'].cols(axis), 0.)
        cx.issue('mul', momentum.cols(axis), released, velocity)
        cx.release(velocity)
    for tile in (cursor, counts, mass):
        cx.release(tile)
    return out


def build(m=None, G=1, *, nparticle, ninlet, period, history_width):
    """Specialize only on capacities. Flatten history and sample rows in C order."""
    sizes = nparticle, ninlet, period, history_width
    if any(type(size) is not int or size < 0 for size in sizes) or not period:
        raise ValueError('expected nonnegative sizes and positive period')
    if m is not None:
        return m.cache((__name__, G, sizes), lambda: build(G=G, nparticle=nparticle, ninlet=ninlet,
                                                         period=period, history_width=history_width))
    cx = _conv.Context(G)
    widths = dict(zip(_FIELDS, (3, 3, 1, 1, 1, 1, 9, 9, history_width), strict=True))
    for name in BINDING.reads:
        field = name.removeprefix('initial_')
        rows = nparticle if name in _FIELDS else ninlet
        if name == 'samples':
            rows = ninlet * period
        elif name == 'dt':
            rows = 1
        dtype = nl.int32 if field in ('material', 'particle_valid', 'cursor') else nl.float32
        width = widths.get(field, 3 if name == 'samples' else 1)
        if rows and width:
            cx.fields[name] = cx.temp(rows, width, dtype)
    reads = tuple(cx.fields)
    inputs = tuple(cx.shapes)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in cx.dtypes)
    out = emit(cx, period)
    writes = tuple(name for name in BINDING.writes if name in out)
    targets = tuple(out[name].slot for name in writes) or (cx.fields['dt'].slot,)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None,
               arg15=None, arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21)
        for num in range(len(reads)):
            nisa.dma_copy(dst=slots[num], src=args[num])
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=slots[target])
        return results

    cx.instructions['DMA'] = len(inputs) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, inputs, types, input_names=reads, output_names=writes or ('dt',))
