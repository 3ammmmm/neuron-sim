"""Route recorded line-search evaluations into the fixed-width replay ABI."""

from itertools import pairwise
from operator import index

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="budget_trace_ports",
    summary="Route recorded line-search evaluations into the fixed-width replay ports.",
    reference=(),
    kernel=("build", "BINDING", "prepare_inputs", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_budget_trace_ports', ('alpha', 'cost', 'deriv_0', 'deriv_1', 'evaluations', 'final_rows'),
                  ('trial_alpha', 'trial_cost', 'slope', 'curvature', 'done_before', 'budget',
                   'lo_index', 'hi_index', 'source_index'))


def prepare_inputs(histories, evaluations, final_rows, width):
    """Stage raw [call,4] LSPoints. All supplied indices address the *raw* history.

    evaluations lists actual calls in chronological order (including the origin);
    final_rows names lo, hi and adopted calls. Never identify a call by its value.
    Returns environment-major operands; pad the environment axis for launch.
    """
    width = index(width)
    lanes = list(zip(histories, evaluations, final_rows, strict=True))
    if not lanes or width < 1:
        raise ValueError('expected environments and a positive port width')
    capacity = max(len(rows) for rows, _, _ in lanes)
    fields = tuple(np.zeros((len(lanes), capacity), np.float32) for _ in range(4))
    offsets = np.full((len(lanes), width), -1, np.int32)
    finals = np.empty((len(lanes), 3), np.int32)
    for env, (rows, calls, ends) in enumerate(lanes):
        rows = np.asarray(rows)
        calls, ends = tuple(map(index, calls)), tuple(map(index, ends))
        if rows.ndim != 2 or rows.shape[1] != 4 or not 0 < len(calls) <= width:
            raise ValueError(f'environment {env}: expected four fields and a nonempty history fitting the port')
        if calls[0] < 0 or calls[-1] >= len(rows) or any(left >= right for left, right in pairwise(calls)):
            raise ValueError(f'environment {env}: invalid chronological evaluation indices')
        if len(ends) != 3 or any(end not in calls for end in ends):
            raise ValueError(f'environment {env}: final index is not a real evaluation')
        for field, values in zip(fields, rows.T, strict=True):
            field[env, :len(rows)] = values
        offsets[env, :len(calls)] = calls
        finals[env] = ends
    return *fields, offsets, finals


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == 'trace_gather':
            out, data, indices = (_conv._view(slots, ref) for ref in (dst, left, right))
            for group in range(out.shape[1]):
                nisa.nc_n_gather(dst=out[:, group, :, :], data=data[:, group, :, :],
                                 indices=indices[:, group, :, :].view(nl.uint32))
        elif op == 'trace_equal':
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dst, left, right),))


def emit(cx, alpha, cost, deriv_0, deriv_1, evaluations, final_rows):
    """Borrow validated prepare_inputs tiles; return owned budget ports. Lower with execute_ops."""
    width = evaluations.shape[0]
    fields = alpha, cost, deriv_0, deriv_1
    if (any(tile.shape != alpha.shape or cx.dtypes[tile.slot] != nl.float32 for tile in fields)
            or alpha.shape[1] != 1 or evaluations.shape != (width, 1) or final_rows.shape != (3, 1)
            or any(cx.dtypes[tile.slot] != nl.int32 for tile in (evaluations, final_rows))):
        raise ValueError('expected four float32 history columns, int32 evaluation column and three final rows')
    active, done, safe = (cx.temp(width, 1, nl.int32) for _ in range(3))
    cx.issue('ge', active, evaluations, 0)
    cx.issue('lt', done, evaluations, 0)
    cx.issue('fill', safe, safe, 0)
    cx.issue('copy_if', safe, evaluations, active)
    ports = []
    gathered = cx.temp(width, 1)
    for field in fields:
        cx.ops.append(('trace_gather', gathered.ref(), field.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        ports.append(cx.select(active, gathered, 0.))
    cx.release(gathered)
    cx.release(safe)

    count, *indices = [cx.temp(1, 1, nl.int32) for _ in range(4)]
    for tile in (count, *indices):
        cx.issue('fill', tile, tile, 0)
    position, match = (cx.temp(1, 1, nl.int32) for _ in range(2))
    for offset in range(width):
        cx.issue('fill', position, position, offset)
        raw_index = evaluations.rows(offset, 1)
        for side, result in enumerate(indices):
            cx.ops.append(('trace_equal', match.ref(), raw_index.ref(), final_rows.rows(side, 1).ref()))
            cx.instructions['Vector'] += 1
            cx.issue('copy_if', result, position, match)
        cx.issue('add', count, count, active.rows(offset, 1))
    for tile in (position, match, active):
        cx.release(tile)
    return *ports, done, count, *indices


def build(m=None, G=1, *, width=None, history_width=None):
    """Charge every distinct ndarray: coloring need not reuse released storage.

    In 4*G bytes per partition: inputs 4H+W+3, outputs 5W+4, scratch
    3W (active, safe, gathered) + 2 (position, match). Count a reused
    slot only once, including safe reused as a scalar when W == 1.
    """
    width = index(width if width is not None else 2 + 3 * m.opt.ls_iterations)
    capacity = width if history_width is None else index(history_width)
    if min(width, capacity) < 1:
        raise ValueError('expected positive history and replay capacities')
    cx = _conv.Context(G)
    inputs = (*[cx.temp(capacity, 1) for _ in range(4)], cx.temp(width, 1, nl.int32), cx.temp(3, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(alpha, cost, deriv_0, deriv_1, evaluations, final_rows):
        slots = [nl.ndarray(shape, types[slot], buffer=nl.sbuf) for slot, shape in enumerate(shapes)]
        for slot, value in enumerate((alpha, cost, deriv_0, deriv_1, evaluations, final_rows)):
            nisa.dma_copy(dst=slots[slot], src=value)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(inputs)], types[:len(inputs)])
