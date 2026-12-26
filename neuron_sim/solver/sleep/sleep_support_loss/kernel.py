"""Two-frame support reachability on runtime contact slots."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('sleep_support_loss',
                  ('fixed', 'asleep', 'quiet_time', 'contact_id', 'body', 'valid', 'normal', 'normal_force',
                   'up', 'old_id', 'old_edges', 'old_valid'),
                  ('removed', 'supported', 'lost', 'wake', 'asleep', 'quiet_time', 'new_id', 'edges', 'active'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


class Spec(NamedTuple):
    nbody: int
    nslot: int
    nold: int
    min_alignment: float = 0.
    min_force: float = 0.


class SupportHistory(NamedTuple):
    contact_id: np.ndarray
    edges: np.ndarray
    valid: np.ndarray


class SupportLoss(NamedTuple):
    removed: np.ndarray
    supported: np.ndarray
    lost: np.ndarray
    wake: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray
    history: SupportHistory


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'indices':
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[2]], [0, 1]])
        elif kind in ('outer_eq', 'outer_xor', 'weight'):
            row = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            if kind == 'weight':
                nisa.tensor_tensor(dst=dst, data1=src, data2=row, op=nl.multiply, engine=nisa.vector_engine)
            else:
                func = nl.equal if kind == 'outer_eq' else nl.bitwise_xor
                nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]), data2=row, op=func,
                                   engine=nisa.vector_engine)
        elif kind == 'any':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.maximum, axis=(3,), engine=nisa.vector_engine)
        elif kind in ('eq', 'union'):
            func = nl.equal if kind == 'eq' else nl.maximum
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        elif kind in ('zero', 'above'):
            func = nl.equal if kind == 'zero' else nl.greater
            nisa.tensor_scalar(dst=dst, data=src, op0=func, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _op(cx, kind, left, right=None):
    rows, width = left.shape
    if kind.startswith('outer_'):
        width = right.shape[0]
    if kind == 'any':
        width = 1
    dst = cx.temp(rows, width, nl.int32 if kind == 'outer_xor' else nl.float32)
    operand = right.ref() if isinstance(right, _conv.Tile) else right
    cx.ops.append((kind, dst.ref(), left.ref(), operand))
    cx.instructions['GpSimd' if kind == 'indices' else 'Vector'] += 1
    return dst


def _gather(cx, incidence, values):
    weighted = _op(cx, 'weight', incidence, values)
    result = _op(cx, 'any', weighted)
    cx.release(weighted)
    return result


def _reach(cx, indices, base, load, valid, depth):
    sources = _op(cx, 'outer_eq', base, indices)
    targets = _op(cx, 'outer_eq', indices, load)
    routes = _op(cx, 'weight', targets, valid)
    cx.release(targets)
    fixed = cx.fields['fixed']
    reached = cx.binary('copy', fixed)
    for _ in range(min(depth, base.shape[0])):
        sent = _gather(cx, sources, reached)
        incoming = _gather(cx, routes, sent)
        updated = _op(cx, 'union', reached, incoming)
        for tile in (sent, incoming, reached):
            cx.release(tile)
        reached = updated
    cx.release(sources)
    cx.release(routes)
    return cx.binary('sub', reached, fixed)


def _removed(cx, base, load, active):
    fields = cx.fields
    matches = _op(cx, 'outer_eq', fields['old_edges'].cols(0), base)
    loads = _op(cx, 'outer_eq', fields['old_edges'].cols(1), load)
    cx.issue('mul', matches, matches, loads)
    cx.release(loads)
    for col in range(2):
        delta = _op(cx, 'outer_xor', fields['old_id'].cols(col), fields['contact_id'].cols(col))
        same = _op(cx, 'zero', delta, 0)
        cx.issue('mul', matches, matches, same)
        cx.release(delta)
        cx.release(same)
    retained = _gather(cx, matches, active)
    cx.release(matches)
    return cx.binary('mul', fields['old_valid'], _op(cx, 'zero', retained, 0.))


def emit(cx, spec):
    fields = cx.fields
    indices = _op(cx, 'indices', fields['fixed'])
    product = cx.binary('mul_rows', fields['normal'], fields['up'])
    projection = cx.temp(spec.nslot, 1)
    cx.issue('sum_cols', projection, product)
    positive = _op(cx, 'above', projection, 0.)
    body = cx.binary('copy', fields['body'])
    first, second = (body.cols(col) for col in range(2))
    base = cx.select(positive, first, second)
    load = cx.select(positive, second, first)
    hit = _op(cx, 'outer_eq', load, indices)
    anchored = _gather(cx, hit, fields['fixed'])
    cx.release(hit)
    active = cx.binary('copy', fields['valid'])
    for mask in (_op(cx, 'above', cx.binary('abs', projection), spec.min_alignment),
                 _op(cx, 'above', fields['normal_force'], spec.min_force),
                 _op(cx, 'zero', _op(cx, 'eq', base, load), 0.), _op(cx, 'zero', anchored, 0.)):
        cx.issue('mul', active, active, mask)
    old = fields['old_edges']
    depth = spec.nbody - 1
    before = _reach(cx, indices, old.cols(0), old.cols(1), fields['old_valid'], depth)
    supported = _reach(cx, indices, base, load, active, depth)
    lost = cx.binary('greater', before, supported)
    wake = cx.binary('mul', lost, fields['asleep'])
    removed = _removed(cx, base, load, active)
    for name, value in zip(('removed', 'supported', 'lost', 'wake', 'active'),
                           (removed, supported, lost, wake, active), strict=True):
        cx.issue('copy', fields[name], value)
    cx.issue('sub', fields['asleep'], fields['asleep'], wake)
    zero = cx.temp(spec.nbody, 1)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', fields['quiet_time'], zero, wake)
    cx.issue('fill', fields['new_id'], fields['new_id'], -1)
    for col, endpoint in enumerate((base, load)):
        cx.issue('copy', fields['edges'].cols(col), cx.select(active, endpoint, -1.))
        cx.issue('copy_if', fields['new_id'].cols(col), fields['contact_id'].cols(col), active)


def build(m: Spec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    bodies, slots, old = m[:3]
    if min(bodies, slots, old) < 1:
        raise ValueError('positive physical capacities required')
    sizes = ((bodies, 1), (bodies, 1), (bodies, 1), (slots, 2), (slots, 2), (slots, 1), (slots, 3),
             (slots, 1), (1, 3), (old, 2), (old, 2), (old, 1), (old, 1), (bodies, 1), (bodies, 1),
             (bodies, 1), (slots, 2), (slots, 2), (slots, 1))
    real = ('quiet_time', 'normal', 'normal_force', 'up')
    for name, size in zip(dict.fromkeys(BINDING.reads + BINDING.writes), sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.float32 if name in real else nl.int32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} static bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
               old_id, old_edges, old_valid):
        inputs = (fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
                  old_id, old_edges, old_valid)
        tiles = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        execute_ops(tiles, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=tiles[outputs[index]])
        return tuple(result)

    inputs = tuple(np.float32 if name in real else np.int32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], inputs)


def _slots(ids, pairs, valid, envs, bodies):
    if (valid.ndim != 2 or valid.shape[0] != envs or valid.dtype != np.bool_ or ids.shape != valid.shape
            or pairs.shape != (*valid.shape, 2) or ids.dtype.kind != 'i' or pairs.dtype.kind != 'i'):
        raise ValueError('expected signed IDs, body pairs and boolean masks')
    for row, endpoints, mask in zip(ids, pairs, valid, strict=True):
        seen = set()
        for identity, (first, second) in zip(row[mask], endpoints[mask], strict=True):
            if identity < 0 or not (0 <= first < bodies and 0 <= second < bodies):
                raise ValueError('invalid active contact')
            if identity in seen:
                raise ValueError('duplicate active contact ID')
            seen.add(identity)
    if not valid.shape[1]:
        ids = np.zeros((envs, 1), np.int64)
        pairs = np.zeros((envs, 1, 2), pairs.dtype)
        valid = np.zeros((envs, 1), bool)
    words = np.ascontiguousarray(ids, dtype=np.int64).view(np.int32).reshape(*ids.shape, 2)
    return words, pairs, valid


def bind(fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
         previous=None, *, min_alignment=0., min_force=0.):
    """Pack only storage: an empty frame gets one masked physical slot."""
    envs, bodies = fixed.shape
    if fixed.dtype != np.bool_ or asleep.dtype != np.bool_ or asleep.shape != fixed.shape:
        raise ValueError('expected boolean body masks')
    for field, shape in ((quiet_time, fixed.shape), (normal, (*valid.shape, 3)),
                         (normal_force, valid.shape), (up, (envs, 3))):
        if field.dtype != np.float32 or field.shape != shape:
            raise ValueError('expected matching float32 timers, normals, forces and up vectors')
    limits = np.asarray((min_alignment, min_force), np.float32)
    if limits.shape != (2,) or not all(0 <= value < float('inf') for value in limits):
        raise ValueError('invalid cutoffs')
    ids, pairs, mask = _slots(contact_id, body, valid, envs, bodies)
    if not valid.shape[1]:
        normal = np.zeros((envs, 1, 3), np.float32)
        normal_force = np.zeros((envs, 1), np.float32)
    if previous is None:
        old = np.zeros_like(ids), np.zeros_like(pairs), np.zeros_like(mask)
    else:
        old = _slots(*previous, envs, bodies)
    spec = Spec(bodies, mask.shape[1], old[2].shape[1], *map(float, limits))
    data = _Data(envs, np.float32, fixed, asleep, quiet_time, ids, pairs, mask, normal, normal_force, up,
                 *old, np.empty_like(old[2]), np.empty_like(fixed), np.empty_like(fixed), np.empty_like(fixed),
                 np.empty_like(ids), np.empty_like(pairs), np.empty_like(mask))
    return spec, data


def unpack(data, contact_id, previous):
    slots = contact_id.shape[1]
    old = slots if previous is None else previous[2].shape[1]
    ids = data.new_id.view(np.int64)[..., 0][:, :slots].astype(contact_id.dtype, copy=False)
    history = SupportHistory(ids, data.edges[:, :slots], data.active[:, :slots])
    return SupportLoss(data.removed[:, :old], data.supported, data.lost, data.wake, data.asleep,
                       data.quiet_time, history)


def run(fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
        previous=None, *, min_alignment=0., min_force=0., G=1):
    spec, data = bind(fixed, asleep, quiet_time, contact_id, body, valid, normal, normal_force, up,
                      previous, min_alignment=min_alignment, min_force=min_force)
    return unpack(build(spec, G).simulate(data), contact_id, previous)
