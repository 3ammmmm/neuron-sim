# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: predicated tile copies.
"""Choose the next trial in an active, ordered bracket without accepting it."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ls_choose_trial",
    summary="Choice of the next trial step inside an active, ordered line-search bracket.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_ls_choose_trial', ('lo', 'hi', 'alpha_l', 'alpha_r', 'secant', 'mid', 'deriv_l',
                                       'deriv_r', 'tried_l', 'tried_r', 'tier', 'denom'), ('alpha',))


def emit(cx, lo, hi, alpha_l, alpha_r, secant, mid, deriv_l, deriv_r, tried_l, tried_r, tier, denom):
    """Borrow scalar tiles (flags 0/1, tier 0/1/2); return an owned trial alpha."""
    def interior(candidate):
        above = cx.binary('greater', candidate, lo)
        below = cx.binary('greater', hi, candidate)
        cx.issue('mul', above, above, below)
        cx.release(below)
        return above

    def untried(candidate, tried):
        valid = interior(candidate)
        fresh = cx.binary('lt', tried, 1)
        cx.issue('mul', valid, valid, fresh)
        cx.release(fresh)
        return valid

    usable = interior(secant)
    threshold = cx.temp(1, 1)
    cx.issue('fill', threshold, threshold, 1e-15)
    cx.issue('greater', threshold, denom, threshold)
    cx.issue('mul', usable, usable, threshold)
    cx.release(threshold)
    allow_secant = cx.binary('lt', tier, 2)
    cx.issue('mul', usable, usable, allow_secant)
    cx.release(allow_secant)
    result = cx.select(usable, secant, mid)
    cx.release(usable)

    newton = cx.binary('lt', tier, 1)
    right = untried(alpha_r, tried_r)
    cx.issue('mul', right, right, newton)
    cx.issue('copy_if', result, alpha_r, right)
    left = untried(alpha_l, tried_l)
    cx.issue('mul', left, left, newton)
    cx.release(newton)
    shallower = cx.binary('neg', deriv_l)
    cx.ops.append(('ls_slope_le', shallower.ref(), shallower.ref(), deriv_r.ref()))
    cx.instructions['Vector'] += 1
    prefer_left = cx.select(right, shallower, 1)
    cx.release(right)
    cx.release(shallower)
    cx.issue('mul', left, left, prefer_left)
    cx.release(prefer_left)
    cx.issue('copy_if', result, alpha_l, left)
    cx.release(left)
    return result


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'ls_slope_le':
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.less_equal, engine=nisa.vector_engine)
        else:
            lower(slots, (instruction,))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, 1) for _ in BINDING.reads)
    result = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(lo, hi, alpha_l, alpha_r, secant, mid, deriv_l, deriv_r, tried_l, tried_r, tier, denom):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((lo, hi, alpha_l, alpha_r, secant, mid, deriv_l, deriv_r,
                                        tried_l, tried_r, tier, denom)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
