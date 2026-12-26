"""Environment-local, transactional cell resampling on resident NKI tiles."""

from dataclasses import dataclass, field as _field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class

PARTICLE = ('particle_position', 'particle_velocity', 'particle_mass', 'volume', 'material', 'particle_valid',
            'deformation_gradient', 'affine', 'history')
BINDING = Binding('mpm_cell_resample', PARTICLE + ('cell', 'request_material', 'count', 'target_slot',
                                                  'target_position', 'candidate', 'origin', 'spacing'),
                  PARTICLE + ('source_weight', 'occupancy', 'unhandled'))
Data = make_data_class(BINDING.reads + BINDING.writes[9:])
_SIZES = ('nparticle', 'nrequest', 'ntarget', 'ncandidate', 'nhistory')


@dataclass(frozen=True)
class Spec:
    """Kernel capacities read from the bound arrays; ``nhistory`` is the flattened history width."""

    nparticle: int
    nrequest: int
    ntarget: int
    ncandidate: int
    nhistory: int
    _cache: dict = _field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(particles, cell, material, count, target_slot, target_position, candidate, origin=(0, 0, 0), spacing=1):
    """Bind the cell-resampling array ports without determining any memberships or transfers.

    Returns ``(spec, data)``. History may have any trailing shape, as in the reference: its trailing
    axes are read row-major as ``spec.nhistory`` channels per particle (one for a scalar history) and
    the history output keeps the caller's shape.
    """
    nenv, capacity = particles.particle_mass.shape
    batch, requests, width = target_slot.shape
    group = (nenv, requests)
    shape = (nenv, capacity)
    origin = np.asarray(origin, np.float32)
    spacing = np.asarray(spacing, np.float32)
    if (origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or not (spacing > 0).all()):
        raise ValueError('expected finite xyz origin and positive finite scalar or xyz spacing')
    if (batch != nenv or cell.shape != (*group, 3) or material.shape != group or count.shape != group
            or target_position.shape != (*target_slot.shape, 3) or candidate.ndim != 4
            or candidate.shape[:3] != target_slot.shape or particles.history.shape[:2] != shape):
        raise ValueError('inconsistent request, target, candidate or history axes')
    record = tuple(getattr(particles, name) for name in PARTICLE)
    for field, tail in zip(record[:8], ((3,), (3,), (), (), (), (), (3, 3), (3, 3)), strict=True):
        if field.shape != (*shape, *tail):
            raise ValueError('inconsistent particle axes')
    labels = (particles.material, cell, material, count, target_slot, candidate)
    reals = (*record[:4], *record[6:], target_position)
    if (any(field.dtype != np.float32 for field in reals) or particles.particle_valid.dtype != np.bool_
            or any(field.dtype.kind != 'i' for field in labels)):
        raise TypeError('expected float32 real fields, boolean validity and signed indices')
    if any(field.size and (field.min() < -2147483648 or field.max() > 2147483647) for field in labels):
        raise ValueError('int32 ports cannot represent these labels or indices')
    nhistory = prod(particles.history.shape[2:])
    if nhistory < 1:
        raise ValueError('the device path needs at least one history value per particle')
    spec = Spec(capacity, requests, width, candidate.shape[3], nhistory)
    return spec, Data(nenv, np.float32, *record, cell, material, count, target_slot, target_position, candidate,
                      np.broadcast_to(origin, (nenv, 3)), np.broadcast_to(spacing, (nenv, 3)),
                      np.empty(candidate.shape, np.float32), np.empty(group, np.int32), np.empty(group, bool))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('expand', 'reduce'):
            target, source = slots[dest[0]], slots[left[0]]
            count, block = right
            small = source if kind == 'expand' else target
            groups = small.shape[1] * small.shape[2] // block
            width = block * small.shape[3]
            if kind == 'expand':
                view = source.reshape((128, groups, 1, width)).broadcast(2, count)
                nisa.tensor_copy(dst=target.reshape(view.shape), src=view, engine=nisa.vector_engine)
            else:
                view = source.reshape((128, groups, count, width)).permute((0, 1, 3, 2))
                nisa.tensor_reduce(dst=target.reshape((128, groups, width, 1)), data=view, op=nl.add,
                                   axis=(3,), engine=nisa.vector_engine)
        elif kind in ('columns', 'eq', 'xor', 'zero'):
            target, source = _conv._view(slots, dest), _conv._view(slots, left)
            if kind == 'zero':
                nisa.tensor_scalar(dst=target, data=source, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
            elif kind == 'columns':
                nisa.tensor_copy(dst=target, src=source.broadcast(3, right), engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=target, data1=source, data2=_conv._view(slots, right),
                                   op=nl.equal if kind == 'eq' else nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


class _Rows:
    """Static repeats and reductions over contiguous blocks of whole records."""

    def __init__(self, cx):
        self.cx = cx

    def op(self, name, source, arg, shape, dtype=nl.float32):
        result = self.cx.temp(*shape, dtype)
        self.cx.ops.append((name, result.ref(), source.ref(), arg))
        self.cx.instructions['Vector'] += 1
        return result

    def expand(self, source, count, block=1):
        rows, width = source.shape
        dtype = self.cx.dtypes[source.slot]
        if self.cx.shapes[source.slot][2:] != source.shape:
            copy = self.cx.temp(rows, width, dtype)
            self.cx.issue('copy', copy, source)
            source = copy
        return self.op('expand', source, (count, block), (rows * count, width), dtype)

    def total(self, source, count, block=1):
        rows, width = source.shape
        return self.op('reduce', source, (count, block), (rows // count, width))

    def columns(self, source, width):
        return self.op('columns', source, width, (source.shape[0], width))

    def equal(self, left, right):
        if self.cx.dtypes[left.slot] == nl.int32:
            bits = self.op('xor', left, right.ref(), left.shape, nl.int32)
            return self.op('zero', bits, None, left.shape)
        return self.op('eq', left, right.ref(), left.shape)

    def ordinal(self, count):
        result = self.cx.temp(count, 1)
        for index in range(count):
            row = result.rows(index, 1)
            self.cx.issue('fill', row, row, float(index))
        return result


def emit(cx):
    """Build dense target/source masks, arbitrate all claims, then commit from the snapshot."""
    fields = cx.fields
    position, velocity, mass, volume, phase, valid, gradient, affine, history = (fields[key] for key in PARTICLE)
    cell, material, count, slot, target, candidate, origin, spacing = (fields[key] for key in BINDING.reads[9:])
    particles, requests, targets = mass.shape[0], count.shape[0], slot.shape[0]
    width = targets // requests
    rows = _Rows(cx)
    expand, total, columns = rows.expand, rows.total, rows.columns
    binary = cx.binary

    def mul(left, right):
        return binary('mul', left, right)

    def positive(value):
        return binary('greater', value, binary('fill', value, 0.))

    def empty(value):
        return binary('le', value, 0.)

    def all_true(*values):
        result = values[0]
        for value in values[1:]:
            result = mul(result, value)
        return result

    def inside(points, cells):
        size = points.shape[0]
        coord = mul(binary('sub', points, expand(origin, size)), expand(inverse_spacing, size))
        low = empty(binary('greater', cells, coord))
        high = binary('greater', binary('offset', cells, 1.), coord)
        mask = cx.temp(size, 1)
        cx.issue('min_cols', mask, mul(low, high))
        return mask

    def match_groups(left, right):
        same = rows.equal(left, right)
        result = cx.temp(same.shape[0], 1)
        cx.issue('min_cols', result, same)
        return result

    inverse_spacing = emit_recip(cx, spacing)
    cell_real = binary('copy', cell)
    live = binary('greater', expand(binary('copy', count), width), expand(rows.ordinal(width), requests, width))
    safe_target = cx.select(columns(live, 3), target, 0.)
    safe_position = cx.select(columns(valid, 3), position, 0.)
    owned = all_true(expand(binary('copy', valid), requests, particles),
                     rows.equal(expand(phase, requests, particles), expand(material, particles)),
                     inside(expand(safe_position, requests, particles), expand(cell_real, particles)))
    occupancy = total(owned, particles)
    duplicate = mul(match_groups(expand(cell, requests), expand(cell, requests, requests)),
                    rows.equal(expand(material, requests), expand(material, requests, requests)))
    unique = binary('le', total(duplicate, requests), 1.)
    source_id = expand(rows.ordinal(particles), targets, particles)
    destination = rows.equal(source_id, expand(binary('copy', slot), particles))
    members = expand(owned, width, particles)
    allowed = binary('add', members, expand(empty(valid), targets, particles))
    legal = positive(total(mul(destination, allowed), particles))
    in_cell = inside(safe_target, expand(cell_real, width))

    seen = binary('fill', members, 0.)
    invalid = binary('fill', live, 0.)
    first = []
    for index in range(candidate.shape[1]):
        key = binary('copy', candidate.cols(index))
        match = mul(rows.equal(source_id, expand(key, particles)), members)
        padding = rows.equal(key, binary('fill', key, -1.))
        bad = empty(binary('add', padding, total(match, particles)))
        cx.issue('add', invalid, invalid, bad)
        first.append(mul(match, empty(seen)))
        cx.issue('add', seen, seen, match)
    support = mul(positive(seen), expand(live, particles))
    supported = positive(total(support, particles))
    good_target = all_true(legal, in_cell, empty(invalid), supported)
    bad_target = total(mul(live, empty(good_target)), width)
    covered = positive(total(support, width, particles))
    healthy = expand(mul(positive(mass), positive(volume)), requests, particles)
    missing = total(mul(owned, empty(mul(covered, healthy))), particles)
    ready = all_true(unique, binary('ge', material, 0), binary('ge', count, 1), binary('le', count, width),
                     empty(bad_target), empty(missing))
    planned = mul(destination, expand(mul(live, expand(ready, width)), particles))
    clashes = binary('ge', total(planned, targets, particles), 2.)
    conflict = total(mul(planned, expand(clashes, targets, particles)), width * particles)
    commit = mul(ready, empty(conflict))
    cx.issue('copy', fields['unhandled'], empty(commit))
    cx.issue('copy', fields['occupancy'], cx.select(commit, binary('copy', count), occupancy))
    active = expand(commit, width * particles)
    edge = mul(active, support)
    offset = binary('sub', expand(safe_target, particles), expand(safe_position, targets, particles))
    offset = cx.select(columns(edge, 3), offset, 0.)
    scaled = mul(offset, expand(inverse_spacing, targets * particles))
    distance = cx.temp(targets * particles, 1)
    cx.issue('sum_cols', distance, mul(scaled, scaled))
    score = mul(edge, emit_recip(cx, binary('offset', distance, 1.)))
    denom = total(score, width, particles)
    normalized = mul(score, expand(emit_recip_or(cx, denom, positive(denom), 0.), width, particles))
    single = binary('le', total(edge, width, particles), 1.)
    weight = cx.select(expand(single, width, particles), edge, normalized)
    for index, mask in enumerate(first):
        cx.issue('copy', fields['source_weight'].cols(index), total(mul(weight, mask), particles))

    def transfer(field):
        return cx.select(edge, expand(field, targets, particles), 0.)

    amount = mul(weight, transfer(mass))
    new_mass = total(amount, particles)
    new_volume = total(mul(weight, transfer(volume)), particles)
    ratio = mul(amount, expand(emit_recip_or(cx, new_mass, positive(new_mass), 0.), particles))
    fraction = cx.select(expand(binary('le', total(edge, particles), 1.), particles), edge, ratio)
    channels = 26 + history.shape[1]
    old = cx.temp(particles, channels)
    layout = ((0, position), (3, velocity), (6, mass), (7, volume), (8, gradient), (17, affine), (26, history))
    for start, field in layout:
        cx.issue('copy', old.cols(start, field.shape[1]), field)
    expanded = expand(old, targets, particles)
    mask = columns(edge, channels)
    source = cx.select(mask, expanded, 0.)
    cx.release(mask)
    cx.release(expanded)
    increment = cx.temp(targets * particles, 3)
    for axis in range(3):
        product = mul(source.cols(17 + 3 * axis, 3), offset)
        cx.issue('sum_cols', increment.cols(axis), product)
    cx.issue('add', source.cols(3, 3), source.cols(3, 3), increment)
    delta = total(mul(columns(amount, 3), increment), width * particles)
    group_mass = total(new_mass, width)
    correction = mul(delta, columns(emit_recip_or(cx, group_mass, positive(group_mass), 0.), 3))
    factors = columns(fraction, channels)
    cx.issue('mul', source, source, factors)
    updated = total(source, particles)
    cx.release(factors)
    cx.release(source)
    cx.issue('sub', updated.cols(3, 3), updated.cols(3, 3), expand(correction, width))
    cx.issue('copy', updated.cols(0, 3), safe_target)
    cx.issue('copy', updated.cols(6), new_mass)
    cx.issue('copy', updated.cols(7), new_volume)
    retired = total(mul(owned, expand(commit, particles)), requests, particles)
    result = cx.select(columns(empty(retired), channels), old, 0.)
    claims = mul(planned, active)
    labels = expand(material, width)
    new_phase, new_valid = cx.temp(particles, 1, nl.int32), cx.temp(particles, 1, nl.int32)
    for output, original in ((new_phase, phase), (new_valid, valid)):
        cx.issue('fill', output, output, 0)
        cx.issue('copy_if', output, original, empty(retired))
    ones = cx.temp(particles, 1, nl.int32)
    cx.issue('fill', ones, ones, 1)
    for index in range(targets):
        mask = claims.rows(index * particles, particles)
        record = expand(updated.rows(index, 1), particles)
        write_mask = columns(mask, channels)
        cx.issue('copy_if', result, record, write_mask)
        cx.release(record)
        cx.release(write_mask)
        cx.issue('copy_if', new_phase, expand(labels.rows(index, 1), particles), mask)
        cx.issue('copy_if', new_valid, ones, mask)
    for start, field in layout:
        cx.issue('copy', field, result.cols(start, field.shape[1]))
    cx.issue('copy', phase, new_phase)
    cx.issue('copy', valid, new_valid)


def build(m=None, G=1, *, nparticle=None, nrequest=None, ntarget=None, ncandidate=None, nhistory=None):
    """Specialize capacities only. History channels and matrix axes are flattened in row-major order.

    ``m`` may be the :class:`Spec` that :func:`bind` returns; its capacities fill the keywords left out.
    """
    sizes = [nparticle, nrequest, ntarget, ncandidate, nhistory]
    if isinstance(m, Spec):
        sizes = [getattr(m, name) if size is None else size for name, size in zip(_SIZES, sizes, strict=True)]
    if sizes[4] is None:
        sizes[4] = 1
    sizes = tuple(sizes)
    nparticle, nrequest, ntarget, ncandidate, nhistory = sizes
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive integer capacities')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nrequest=nrequest,
                                                           ntarget=ntarget, ncandidate=ncandidate, nhistory=nhistory))
    cx = _conv.Context(G)
    targets = nrequest * ntarget
    tails = (tuple((nparticle, size) for size in (3, 3, 1, 1, 1, 1, 9, 9, nhistory)) +
             ((nrequest, 3), (nrequest, 1), (nrequest, 1), (targets, 1), (targets, 3), (targets, ncandidate),
              (1, 3), (1, 3), (targets, ncandidate), (nrequest, 1), (nrequest, 1)))
    integers = {'material', 'particle_valid', 'cell', 'request_material', 'count', 'target_slot', 'candidate',
                'occupancy', 'unhandled'}
    for name, shape in zip(BINDING.reads + BINDING.writes[9:], tails, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(particle_position, particle_velocity, particle_mass, volume, material, particle_valid,
               deformation_gradient, affine, history, cell, request_material, count, target_slot, target_position,
               candidate, origin, spacing):
        args = (particle_position, particle_velocity, particle_mass, volume, material, particle_valid,
                deformation_gradient, affine, history, cell, request_material, count, target_slot, target_position,
                candidate, origin, spacing)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _execute(tiles, ops)
        results = tuple(nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs)
        for index, slot_id in enumerate(outputs):
            nisa.dma_copy(dst=results[index], src=tiles[slot_id])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]))
