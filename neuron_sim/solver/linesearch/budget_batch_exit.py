"""Exit a batch of finite-budget searches without evaluating new trials."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_selected_result as _linesearch_selected_result, ls_budget_exit_index as _ls_budget_exit_index
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="budget_batch_exit",
    summary="Exit a batch of finite-budget line searches without evaluating new trials.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_budget_batch_exit', ('trial_alpha', 'trial_cost', 'slope', 'done_before', 'budget'),
                  ('source_index', 'alpha', 'delta_cost'))


def emit(cx, trial_alpha, trial_cost, slope, done_before, budget):
    """Borrow chronological columns (row zero is the origin) and a count including the origin.

    The first done-at-entry bit excludes its record and all subsequent ones, even if cleared later.
    Return three owned scalars; a rejected move has index, step and relative cost zero.
    """
    records, width = slope.shape
    if (width != 1 or records < 1 or any(tile.shape != slope.shape for tile in (trial_alpha, trial_cost, done_before))
            or any(cx.dtypes[tile.slot] != nl.float32 for tile in (trial_alpha, trial_cost, slope))
            or budget.shape != (1, 1) or any(cx.dtypes[tile.slot] != nl.int32 for tile in (done_before, budget))):
        raise ValueError('expected three float32 columns, an int32 done column and an int32 budget scalar')

    prefix = cx.temp(1, 1, nl.int32)
    cx.issue('copy', prefix, budget)
    for offset in range(records):
        truncate = cx.binary('ge', prefix, offset + 1)
        cx.issue('mul', truncate, truncate, done_before.rows(offset, 1))
        length = cx.temp(1, 1, nl.int32)
        cx.issue('fill', length, length, offset)
        cx.issue('copy_if', prefix, length, truncate)
        cx.release(length)
        cx.release(truncate)

    source = _ls_budget_exit_index.emit(cx, trial_cost, slope, prefix)
    cx.release(prefix)
    origin = trial_alpha.rows(0, 1), trial_cost.rows(0, 1)
    step, cost = (cx.binary('copy', tile) for tile in origin)
    for offset in range(1, records):
        reached = cx.binary('ge', source, offset)
        cx.issue('copy_if', step, trial_alpha.rows(offset, 1), reached)
        cx.issue('copy_if', cost, trial_cost.rows(offset, 1), reached)
        cx.release(reached)
    accepted, alpha, delta = _linesearch_selected_result.emit(cx, *origin, step, cost)
    index = cx.temp(1, 1, nl.int32)
    cx.issue('fill', index, index, 0)
    cx.issue('copy_if', index, source, accepted)
    for tile in (accepted, source, step, cost):
        cx.release(tile)
    return index, alpha, delta


def build(m, G=1):
    cx = _conv.Context(G)
    records = 2 + 3 * m.opt.ls_iterations
    inputs = (*[cx.temp(records, 1) for _ in range(3)], cx.temp(records, 1, nl.int32), cx.temp(1, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(trial_alpha, trial_cost, slope, done_before, budget):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate((trial_alpha, trial_cost, slope, done_before, budget)):
            nisa.dma_copy(dst=slots[index], src=data)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], dtypes[:len(inputs)])
