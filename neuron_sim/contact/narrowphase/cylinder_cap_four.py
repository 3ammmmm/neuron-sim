# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched cylinder support; masked GJK, EPA and clipping.
"""NKI port of the cyclic exact deduplication and strict hull4 walk."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="cylinder_cap_four",
    summary="Four contact slots of a cylinder cap contour by exact deduplication and a strict hull walk.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _walk(slots, body, live, flag):
    """Only the loop continuation bit is shared; finished lanes remain frozen."""
    def step(condition):
        execute_ops(slots, body)
        nisa.tensor_partition_reduce(dst=flag[:1, :, :, :], data=live, op=nl.max)
        nisa.tensor_reduce(dst=flag[32:33, :1, :, :], data=flag[:1, :, :, :], axis=(1, 2, 3), op=nl.max,
                           engine=nisa.vector_engine)
        return nisa.scalar_load(flag[32:33, :1, :, :])

    nl.while_loop(1, step)


def execute_ops(slots, ops):
    def row(ref, group):
        return slots[ref[0]][:, group, ref[1], ref[3]:ref[4]]

    for op, dest, left, right in ops:
        if op == 'cap_walk':
            _walk(slots, right, _conv._view(slots, left), _conv._view(slots, dest))
        elif op == 'cap_gather':
            for group in range(slots[dest[0]].shape[1]):
                nisa.nc_n_gather(dst=row(dest, group), data=row(left, group), indices=row(right, group))
        elif op in ('cap_eq', 'cap_ne', 'cap_max', 'cap_min'):
            func = {'cap_eq': nl.equal, 'cap_ne': nl.not_equal, 'cap_max': nl.maximum, 'cap_min': nl.minimum}[op]
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        elif op == 'cap_ids':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[3]]])
        elif op == 'cap_expand':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op == 'cap_sqrt':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, contour, count, *, dedup=True):
    """Borrow [128,G,3,W] xyz rows and [128,G,1,1] lengths in [0,W].

    Return [128,G,1,4] int32 source slots and validity bits. Invalid slots
    contain zero. Lower this Context with execute_ops, including when fused.
    With dedup (the cylinder cap path), a contour longer than four drops each
    point equal to its cyclic predecessor before the walk. Without it, every
    slot below the length takes part, repeats included, as C's polygon hull4.
    """
    rows, width = contour.shape
    if rows != 3 or width < 1 or count.shape != (1, 1):
        raise ValueError('expected xyz rows and one prefix length per environment')
    owned = []

    def temp(cols=1, dtype=nl.float32):
        tile = cx.temp(1, cols, dtype)
        owned.append(tile)
        return tile

    def release_since(mark):
        for tile in owned[mark:]:
            cx.release(tile)
        del owned[mark:]

    def issue(op, dst, left=None, right=None, engine='Vector', copies=1):
        cx.ops.append((op, dst.ref(), left.ref() if left is not None else None,
                       right.ref() if right is not None else None))
        cx.instructions[engine] += copies

    def fill(value, cols=1):
        tile = temp(cols)
        cx.issue('fill', tile, tile, value)
        return tile

    def binary(op, left, right):
        tile = temp(left.shape[1])
        if op.startswith('cap_'):
            issue(op, tile, left, right)
        else:
            cx.issue(op, tile, left, right)
        return tile

    def gather(src, index):
        cols = index.shape[1]
        dst, integer = temp(cols), temp(cols, nl.uint32)
        cx.issue('copy', integer, index)
        issue('cap_gather', dst, src, integer, engine='GpSimd', copies=cx.G)
        return dst

    def copy(dst, src):
        cx.issue('copy', dst, src)

    def conditional(dst, src, mask):
        cx.issue('copy_if', dst, src, mask)

    def expand(src):
        dst = temp(width)
        issue('cap_expand', dst, src)
        return dst

    zero, one = fill(0), fill(1)
    first, total, following = fill(0), temp(), temp(width)
    mark = len(owned)
    length = temp()
    copy(length, count)
    if dedup:
        last = binary('cap_max', zero, binary('sub', length, one))
        short = binary('le', length, 4)
        keep = temp(width)
        for axis in range(3):
            axis_mark = len(owned)
            coord = contour.rows(axis, 1)
            prev = temp(width)
            copy(prev.cols(0), gather(coord, last))
            if width > 1:
                copy(prev.cols(1, width-1), coord.cols(0, width-1))
            differs = binary('cap_ne', coord, prev)
            copy(keep, differs if axis == 0 else binary('cap_max', keep, differs))
            release_since(axis_mark)

    ids = temp(width)
    issue('cap_ids', ids, engine='GpSimd')
    present = binary('greater', expand(length), ids)
    if dedup:
        present = binary('mul', present, binary('cap_max', expand(short), keep))
    cx.issue('sum_cols', total, present)
    suffix, scratch = fill(width, width), temp(width)
    conditional(suffix, ids, present)
    distance = 1
    while distance < width:
        span = width-distance
        issue('cap_min', scratch.cols(0, span), suffix.cols(0, span), suffix.cols(distance, span))
        copy(scratch.cols(span, distance), suffix.cols(span, distance))
        suffix, scratch = scratch, suffix
        distance *= 2
    conditional(first, suffix.cols(0), binary('greater', total, zero))
    if width > 1:
        copy(following.cols(0, width-1), suffix.cols(1, width-1))
    copy(following.cols(width-1), first)
    conditional(following, expand(first), binary('ge', following, width))
    empty = binary('le', total, 0)
    conditional(total, one, binary('mul', empty, binary('greater', length, zero)))
    release_since(mark)

    curr, best, trial = temp(4), temp(4), temp(4)
    copy(curr.cols(0), first)
    for corner in range(1, 4):
        copy(curr.cols(corner), gather(following, curr.cols(corner-1)))
    copy(best, curr)

    def area(indices):
        result = temp()
        mark = len(owned)
        points = [gather(contour.rows(axis, 1), indices) for axis in range(3)]
        diag = [binary('sub', coord.cols(0, 2), coord.cols(2, 2)) for coord in points]
        squares = []
        for axis in range(3):
            left, right = diag[(axis+1) % 3], diag[(axis+2) % 3]
            cross = binary('sub', binary('mul', left.cols(0), right.cols(1)),
                           binary('mul', right.cols(0), left.cols(1)))
            squares.append(binary('mul', cross, cross))
        squared = binary('add', binary('add', squares[0], squares[1]), squares[2])
        is_zero = binary('cap_eq', squared, zero)
        conditional(squared, one, is_zero)
        issue('cap_sqrt', result, squared, engine='GpSimd')
        conditional(result, zero, is_zero)
        release_since(mark)
        return result

    maximum = area(curr)
    live = binary('ge', total, 5)
    phase, two, three = fill(3), fill(2), fill(3)
    begin = len(cx.ops)
    next_slots = gather(following, curr)
    copy(trial, curr)
    phases = [binary('cap_eq', phase, value) for value in (one, two, three)]
    for corner, active in enumerate(phases, 1):
        conditional(trial.cols(corner), next_slots.cols(corner), active)
    score = area(trial)
    improve = binary('mul', live, binary('greater', score, maximum))
    advance = binary('mul', phases[2], binary('sub', live, improve))
    conditional(maximum, score, improve)
    for corner in range(4):
        conditional(curr.cols(corner), trial.cols(corner), improve)
        conditional(best.cols(corner), trial.cols(corner), improve)
    bump = advance
    for corner in range(1, 4):
        bump = binary('mul', bump, binary('cap_eq', curr.cols(corner), curr.cols(corner-1)))
        conditional(curr.cols(corner), next_slots.cols(corner), bump)
    conditional(curr.cols(0), next_slots.cols(0), advance)
    conditional(live, zero, binary('mul', advance, binary('cap_eq', curr.cols(0), first)))
    for current, success, failure in zip(phases, (one, two, two), (three, one, three), strict=True):
        conditional(phase, failure, current)
        conditional(phase, success, binary('mul', current, improve))
    body = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    flag = temp(dtype=nl.int32)
    cx.ops.append(('cap_walk', flag.ref(), live.ref(), body))
    cx.instructions['GpSimd'] += 1
    cx.instructions['Vector'] += 1

    index, valid = (cx.temp(1, 4, nl.int32) for _ in range(2))
    for corner in range(4):
        mask = binary('ge', total, corner+1)
        copy(valid.cols(corner), mask)
        copy(index.cols(corner), binary('mul', best.cols(corner), mask))
    for tile in owned:
        cx.release(tile)
    return index, valid
