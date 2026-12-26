"""Accumulate runtime SPH pair records in slot order across all particle rows."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sph_force_accumulate",
    summary="Accumulate runtime SPH pair forces and endpoint counts in slot order across all particle rows.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)

BINDING = Binding('sph_force_accumulate', ('pair', 'force_i', 'pair_valid'), ('force', 'count'))


def emit(cx, model, constants):
    """Update resident outputs; each endpoint owns one row per enabled environment."""
    pair, force_i, valid = (cx.fields[name] for name in BINDING.reads)
    force, count = (cx.fields[name] for name in BINDING.writes)
    particles = force.shape[0]
    ordinal = cx.temp(particles, 1, nl.int32)
    owner = cx.temp(particles, 1, nl.int32)
    term = cx.temp(particles, 3)
    for particle in range(particles):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    cx.issue('fill', force, force, 0.)
    cx.issue('fill', count, count, 0)
    for slot in range(pair.shape[0]):
        source = force_i.rows(slot, 1)
        for end, operation in enumerate(('add', 'sub')):
            target = pair.rows(slot, 1).cols(end)
            cx.ops.append(('sph_match', owner.ref(), ordinal.ref(), target.ref()))
            cx.issue('mul_rows', owner, owner, valid.rows(slot, 1))
            cx.issue('add', count, count, owner)
            cx.issue('fill', term, term, 0.)
            cx.ops.append(('sph_select', term.ref(), source.ref(), owner.ref()))
            cx.instructions['Vector'] += 2
            cx.issue(operation, force, force, term)
    for tile in (term, owner, ordinal):
        cx.release(tile)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'sph_match':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.equal,
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'sph_select':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                                        predicate=mask.broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(nparticle, nslot, G=1):
    """Specialize only the physical capacities, not the endpoint IDs or participation."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and pair capacities')
    cx = _conv.Context(G)
    cx.fields.update(pair=cx.temp(nslot, 2, nl.int32), force_i=cx.temp(nslot, 3),
                     pair_valid=cx.temp(nslot, 1, nl.int32), force=cx.temp(nparticle, 3),
                     count=cx.temp(nparticle, 1, nl.int32))
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pair, force_i, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pair, force_i, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.int32, np.float32, np.int32))


def run(pair, force_i, pair_valid, nparticle, *, G=1):
    """Validate arrays and simulate all physical batches, including empty frames."""
    pair = np.asarray(pair)
    force_i = np.asarray(force_i)
    valid = np.asarray(pair_valid, dtype=bool)
    if valid.ndim != 2 or pair.shape != (*valid.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if force_i.shape != (*valid.shape, 3) or force_i.dtype != np.float32:
        raise ValueError('expected float32 force_i (env, slot, 3)')
    if type(nparticle) is not int or nparticle < 0:
        raise ValueError('expected a nonnegative particle count')
    for first, second in pair[valid]:
        if not (0 <= first < nparticle and 0 <= second < nparticle and first != second):
            raise ValueError('active pairs require two distinct particle IDs in [0, nparticle)')
    nenv, nslot = valid.shape
    if not nslot:
        pair = np.zeros((nenv, 1, 2), np.int32)
        force_i = np.zeros((nenv, 1, 3), np.float32)
        valid = np.zeros((nenv, 1), bool)
    kernel = build(max(1, nparticle), max(1, nslot), G)
    data = SimpleNamespace(nenv=nenv, pair=pair, force_i=force_i, pair_valid=valid)
    force = np.empty((nenv, nparticle, 3), np.float32)
    count = np.empty((nenv, nparticle), np.int32)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        vectors, counts = kernel.simulate_batch(*args)
        start = batch * width
        size = min(width, nenv - start)
        force[start:start + size] = vectors.reshape(width, -1, 3)[:size, :nparticle]
        count[start:start + size] = counts.reshape(width, -1)[:size, :nparticle]
    return force, count
