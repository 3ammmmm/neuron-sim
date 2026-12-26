"""Validate a Newton round at the selected finite-budget endpoint."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import budget_batch_exit as _budget_batch_exit
from neuron_sim.solver.newton import newton_continue as _newton_continue
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_budget_stop",
    summary="Budget exit of one line search followed by the decision whether Newton runs another round.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_budget_stop', (*_budget_batch_exit.BINDING.reads, 'scale', 'gradient',
                                          'decrement', 'completed'),
                  (*_budget_batch_exit.BINDING.writes, 'continue_next'))


def emit(cx, trial_alpha, trial_cost, slope, done_before, budget, scale, gradient, decrement, completed,
         *, iterations, tolerance):
    """Borrow the chronological records and scaled adopted-point metrics; return four owned scalars."""
    index, alpha, delta = _budget_batch_exit.emit(cx, trial_alpha, trial_cost, slope, done_before, budget)
    remaining = cx.temp(1, 1, nl.int32)
    cx.issue('lt', remaining, completed, int(iterations))
    decision = _newton_continue.emit(cx, alpha, delta, scale, gradient, decrement, remaining, tolerance)
    cx.release(remaining)
    return index, alpha, delta, decision


def _build(m, G):
    cx = _conv.Context(G)
    records = max(2, m.opt.ls_iterations)
    inputs = (*(cx.temp(records, 1) for _ in range(3)), cx.temp(records, 1, nl.int32), cx.temp(1, 1, nl.int32),
              *(cx.temp(1, 1) for _ in range(3)), cx.temp(1, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations=m.opt.iterations, tolerance=m.opt.tolerance))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(trial_alpha, trial_cost, slope, done_before, budget, scale, gradient, decrement, completed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate((trial_alpha, trial_cost, slope, done_before, budget, scale, gradient,
                                      decrement, completed)):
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


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
