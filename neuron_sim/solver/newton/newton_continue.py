# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Post-search branch of another_round (MuJoCo 4.1.0 mj_solPrimal), ported to NKI."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_continue",
    summary="Decide whether the Newton solver runs another round after a line search.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_continue', ('alpha', 'delta_cost', 'scale', 'gradient', 'decrement', 'remaining'),
                  ('continue_next',))


def emit(cx, alpha, delta_cost, scale, gradient, decrement, remaining, tolerance):
    """Borrow the selected pair, inertia scale, scaled endpoint metrics and an active/budget bit.

    Return an owned int32 bit for the NEXT round, not for committing this one.
    No call is needed before the first search (there is no selected pair yet).
    """
    operands = (alpha, delta_cost, scale, gradient, decrement, remaining)
    for tile, dtype in zip(operands, (nl.float32,) * 5 + (nl.int32,), strict=True):
        if tile.shape != (1, 1) or cx.dtypes[tile.slot] != dtype:
            raise ValueError('expected scalar Newton record tiles')

    scaled_delta = cx.binary('mul', scale, delta_cost)
    negative = cx.binary('lt', scaled_delta, 0)
    sufficient = cx.binary('le', scaled_delta, -float(tolerance))
    cx.release(scaled_delta)
    eligible = cx.select(negative, sufficient, 1)
    cx.release(negative)
    cx.release(sufficient)

    magnitude = cx.binary('abs', alpha)
    rejected = cx.binary('le', magnitude, 0)
    cx.release(magnitude)
    for operand, op, cutoff in ((rejected, 'lt', 1), (gradient, 'ge', tolerance), (decrement, 'ge', tolerance)):
        gate = cx.binary(op, operand, float(cutoff))
        combined = cx.binary('mul', eligible, gate)
        cx.release(eligible)
        cx.release(gate)
        eligible = combined
    cx.release(rejected)
    decision = cx.temp(1, 1, nl.int32)
    cx.issue('mul', decision, eligible, remaining)
    cx.release(eligible)
    return decision


def build(m, G=1):
    cx = _conv.Context(G)
    dtypes = (nl.float32,) * 5 + (nl.int32,)
    inputs = tuple(cx.temp(1, 1, dtype) for dtype in dtypes)
    output = emit(cx, *inputs, m.opt.tolerance).slot
    shapes, slots_types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(alpha, delta_cost, scale, gradient, decrement, remaining):
        slots = [nl.ndarray(shape, slots_types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((alpha, delta_cost, scale, gradient, decrement, remaining)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], dtypes)
