# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Budget exits ported from MuJoCo 4.1.0 engine_solver.c (PrimalSearch and primalSearchBracket)."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ls_budget_exit_index",
    summary="Record index a line search adopts when its evaluation budget runs out.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_ls_budget_exit_index', ('delta_cost', 'slope', 'valid_count'), ('source_index',))


def emit(cx, delta_cost, slope, valid_count):
    """Borrow chronological [R,1] records and a scalar effective prefix length (including start).

    Return an owned int32 zero-based record index; zero denotes the start, also for an empty prefix.
    For a convex search the bracket boundaries are the closest slopes to zero on either side.
    A retry that fails the strict slope-progress check does not displace an endpoint.
    """
    records, width = slope.shape
    if (width != 1 or records < 1 or delta_cost.shape != slope.shape or valid_count.shape != (1, 1)
            or cx.dtypes[slope.slot] != nl.float32 or cx.dtypes[delta_cost.slot] != nl.float32
            or cx.dtypes[valid_count.slot] != nl.int32):
        raise ValueError('expected two float32 record columns and one int32 count')

    def scalar(value, dtype=nl.float32):
        tile = cx.temp(1, 1, dtype)
        cx.issue('fill', tile, tile, value)
        return tile

    ends = [(scalar(float('inf')), scalar(float('inf')), scalar(0, nl.int32)) for _ in range(2)]
    last = scalar(0, nl.int32)
    for offset in range(records):
        valid = cx.binary('ge', valid_count, offset + 1)
        index = scalar(offset, nl.int32)
        cx.issue('copy_if', last, index, valid)
        deriv = slope.rows(offset, 1)
        magnitude = cx.binary('abs', deriv)
        for sign, (nearest, cost, source) in zip(('le', 'ge'), ends, strict=True):
            side = cx.binary(sign, deriv, 0)
            closer = cx.binary('greater', nearest, magnitude)
            cx.issue('mul', closer, closer, side)
            cx.issue('mul', closer, closer, valid)
            cx.issue('copy_if', nearest, magnitude, closer)
            cx.issue('copy_if', cost, delta_cost.rows(offset, 1), closer)
            cx.issue('copy_if', source, index, closer)
            cx.release(side)
            cx.release(closer)
        for tile in (magnitude, index, valid):
            cx.release(tile)

    (left_abs, left_cost, left), (right_abs, right_cost, right) = ends
    right_flatter = cx.binary('greater', left_abs, right_abs)
    winner = cx.temp(1, 1, nl.int32)
    cx.issue('copy', winner, left)
    cx.issue('copy_if', winner, right, right_flatter)
    for first, second, index in ((left_cost, right_cost, right), (right_cost, left_cost, left)):
        cheaper = cx.binary('greater', first, second)
        cx.issue('copy_if', winner, index, cheaper)
        cx.release(cheaper)
    result = scalar(0, nl.int32)
    for cost in (left_cost, right_cost):
        improved = cx.binary('lt', cost, 0)
        cx.issue('copy_if', result, winner, improved)
        cx.release(improved)
    for magnitude in (left_abs, right_abs):
        missing = cx.binary('ge', magnitude, float('inf'))
        cx.issue('copy_if', result, last, missing)
        cx.release(missing)
    for tile in (winner, right_flatter, last, *ends[0], *ends[1]):
        cx.release(tile)
    return result


def build(m, G=1):
    cx = _conv.Context(G)
    records = max(2, m.opt.ls_iterations)
    inputs = (cx.temp(records, 1), cx.temp(records, 1), cx.temp(1, 1, nl.int32))
    output = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 4

    @nki.jit
    def kernel(delta_cost, slope, valid_count):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate((delta_cost, slope, valid_count)):
            nisa.dma_copy(dst=slots[index], src=data)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:3], ('float32', 'float32', 'int32'))
