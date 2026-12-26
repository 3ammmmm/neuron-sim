"""Fixed-slot PGS cache transfer on standalone tensor ports."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.types import Binding

BINDING = Binding('pgs_warmstart', ('old_id', 'old_valid', 'old_frame', 'old_impulse',
                                    'new_id', 'new_valid', 'new_frame', 'friction'), ('source', 'impulse'))


class _WarmstartKernel(_conv.Kernel):
    def batches(self, data):
        ports = SimpleNamespace(nenv=data.nenv, **{name: getattr(data, name) for name in self.reads})
        for name in ('old_id', 'new_id'):
            ids = np.ascontiguousarray(getattr(data, name), dtype=np.int64)
            setattr(ports, name, ids.view(np.int32).reshape(*ids.shape, 2))
        yield from super().batches(ports)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'id_xor':
            data = _conv._view(slots, left)
            key = _conv._view(slots, right).broadcast(2, data.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=data, data2=key,
                               op=nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _claim(cx, old_id, old_valid, world, new_id, new_valid):
    """Retire all matching rows, overwriting in reverse order so the first wins."""
    nold, nnew = old_id.shape[0], new_id.shape[0]
    source = cx.temp(nnew, 1, nl.int32)
    selected = cx.temp(nnew, 3)
    cx.issue('fill', source, source, -1)
    cx.issue('fill', selected, selected, 0.)
    available = cx.binary('copy', old_valid)
    zero = cx.binary('fill', available, 0.)
    diff = cx.temp(nold, 2, nl.int32)
    ordinal = cx.temp(1, 1, nl.int32)
    for slot in range(nnew):
        matches = cx.binary('mul_rows', available, new_valid.rows(slot, 1))
        cx.ops.append(('id_xor', diff.ref(), old_id.ref(), new_id.rows(slot, 1).ref()))
        cx.instructions['Vector'] += 1
        for word in range(2):
            cx.issue('copy_if', matches, zero, diff.cols(word))
        cx.issue('sub', available, available, matches)
        for row in reversed(range(nold)):
            take = matches.rows(row, 1)
            cx.issue('fill', ordinal, ordinal, row)
            cx.issue('copy_if', source.rows(slot, 1), ordinal, take)
            for axis in range(3):
                cx.issue('copy_if', selected.rows(slot, 1).cols(axis), world.rows(row, 1).cols(axis), take)
        cx.release(matches)
    for tile in (available, zero, diff, ordinal):
        cx.release(tile)
    return source, selected


def emit(cx, old_id, old_valid, old_frame, old_impulse, new_id, new_valid, new_frame, friction):
    previous = cx.temp(*old_impulse.shape)
    cx.issue('fill', previous, previous, 0.)
    for axis in range(3):
        cx.issue('copy_if', previous.cols(axis), old_impulse.cols(axis), old_valid)
    world = _math.emit_mat_t_vec(cx, old_frame, previous)
    cx.release(previous)
    source, selected = _claim(cx, old_id, old_valid, world, new_id, new_valid)
    cx.release(world)
    local = _math.emit_mat_vec(cx, new_frame, selected)
    cx.release(selected)
    matched = cx.binary('ge', source, 0)
    normal = cx.select(matched, local.cols(0), 0.)
    negative = cx.binary('lt', normal, 0.)
    zero = cx.binary('fill', normal, 0.)
    cx.issue('copy_if', normal, zero, negative)
    cx.release(negative)
    cx.release(zero)
    tangent = friction_disk_projection.emit(cx, normal, friction, local.cols(1, 2), matched)
    cx.issue('copy', local.cols(0), normal)
    cx.issue('copy', local.cols(1, 2), tangent)
    for tile in (normal, tangent, matched):
        cx.release(tile)
    return source, local


def build(m=None, G=1, *, nold=1, nnew=1):
    if m is not None:
        return m.cache((__name__, G, nold, nnew), lambda: build(G=G, nold=nold, nnew=nnew))
    if any(type(count) is not int or count < 1 for count in (nold, nnew)):
        raise ValueError('positive integer slot capacities required')
    cx = _conv.Context(G)
    widths = (2, 1, 9, 3, 2, 1, 9, 1)
    types = (np.int32, np.int32, np.float32, np.float32) * 2
    inputs = [cx.temp(nold if index < 4 else nnew, width, nl.int32 if types[index] == np.int32 else nl.float32)
              for index, width in enumerate(widths)]
    source_slot, impulse_slot = (tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2

    @nki.jit
    def kernel(old_id, old_valid, old_frame, old_impulse, new_id, new_valid, new_frame, friction):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        ports = (old_id, old_valid, old_frame, old_impulse, new_id, new_valid, new_frame, friction)
        for index, port in enumerate(ports):
            nisa.dma_copy(dst=slots[index], src=port)
        execute_ops(slots, ops)
        source = nl.ndarray(shapes[source_slot], nl.int32, buffer=nl.shared_hbm)
        impulse = nl.ndarray(shapes[impulse_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=source, src=slots[source_slot])
        nisa.dma_copy(dst=impulse, src=slots[impulse_slot])
        return source, impulse

    return _WarmstartKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], types)


def pgs_warmstart(old_id, old_valid, old_frame, old_impulse, new_id, new_valid, new_frame, friction):
    """Simulate a batch of arrays with independently sized slot tables."""
    nenv, nnew = new_id.shape
    nold = old_id.shape[1]
    if not nenv or not nnew or not nold:
        return np.full(new_id.shape, -1, np.int64), np.zeros((*new_id.shape, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, old_id=old_id, old_valid=old_valid, old_frame=old_frame,
                           old_impulse=old_impulse, new_id=new_id, new_valid=new_valid,
                           new_frame=new_frame, friction=friction)
    kernel = build(nold=nold, nnew=nnew)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    source, impulse = (np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True))
    return source[..., 0].astype(np.int64), impulse
