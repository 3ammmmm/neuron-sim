"""Environment-atomic MPM refinement on resident particle and request tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

FIELDS = ("particle_position", "particle_velocity", "particle_mass", "volume", "material", "particle_valid",
          "deformation_gradient", "affine", "history")
BINDING = Binding("mpm_particle_refine", FIELDS + ("parent_slot", "count", "fraction", "offset"),
                  FIELDS + ("child_slot", "unhandled"))


def _move(cx, dst, src, mask=None):
    cx.ops.append(("bits", dst.ref(), src.ref(), None if mask is None else mask.ref()))
    cx.instructions["Vector"] += 1


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, predicate = instruction
        if kind == "bits":
            dst = _conv._view(slots, dest).view(nl.float32)
            src = _conv._view(slots, source).view(nl.float32)
            if predicate is None:
                nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
            else:
                mask = _conv._view(slots, predicate).view(nl.uint32).broadcast(3, dst.shape[3])
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, (instruction,))


def _constant(cx, value):
    tile = cx.temp(1, 1)
    cx.issue("fill", tile, tile, value)
    return tile


def _finite(cx, value):
    exponent = cx.temp(1, 1, nl.int32)
    cx.issue("mask_bits", exponent, value, 0x7f800000)
    result = cx.binary("lt", exponent, 0x7f800000)
    cx.release(exponent)
    return result


def _validate_children(cx, count, weights, offsets, enabled, ok, needed):
    total = _constant(cx, 0.)
    children = []
    for child in range(weights.shape[1]):
        active = cx.binary("ge", count, child + 1)
        if child:
            cx.issue("add", needed, needed, active)
        weight = weights.cols(child)
        good = _finite(cx, weight)
        cx.issue("mul", good, good, cx.binary("greater", weight, _constant(cx, 0.)))
        cx.issue("mul", good, good, cx.binary("le", weight, 1.))
        point = offsets.cols(3 * child, 3)
        for axis in range(3):
            cx.issue("mul", good, good, _finite(cx, point.cols(axis)))
        valid = cx.select(active, good, 1.)
        cx.issue("mul", ok, ok, valid)
        safe = cx.binary("mul", active, good)
        share = cx.select(safe, weight, 0.)
        cx.issue("add", total, total, share)
        children.append((active, share, point))
    error = cx.binary("abs", cx.binary("offset", total, -1.))
    limit = cx.binary("scale", count, float(np.finfo(np.float32).eps))
    too_far = cx.binary("greater", error, limit)
    cx.issue("mul", ok, ok, cx.binary("lt", cx.binary("mul", enabled, too_far), 1.))
    return children, total


def _split(cx, parent, children, total, commit):
    inverse = emit_recip(cx, cx.select(commit, total, 1.))
    source = cx.temp(*parent.shape)
    cx.issue("fill", source, source, 0.)
    _move(cx, source, parent, commit)
    center = cx.temp(1, 3)
    cx.issue("fill", center, center, 0.)
    origin = cx.temp(1, 3)
    cx.issue("fill", origin, origin, 0.)
    _move(cx, origin, children[0][2], commit)
    prepared = []
    for active, share, point in children:
        cx.issue("mul", share, share, inverse)
        delta = cx.temp(1, 3)
        cx.issue("copy", delta, origin)
        _move(cx, delta, point, active)
        cx.issue("sub", delta, delta, origin)
        for axis in range(3):
            term = cx.binary("mul", share, delta.cols(axis))
            cx.issue("add", center.cols(axis), center.cols(axis), term)
            cx.release(term)
        prepared.append((share, delta))
    cx.release(origin)
    cx.release(inverse)
    for share, delta in prepared:
        result = cx.temp(*parent.shape)
        _move(cx, result, source)
        cx.issue("sub", delta, delta, center)
        cx.issue("add", result.cols(0, 3), source.cols(0, 3), delta)
        speed = emit_mat_vec(cx, source.cols(19, 9), delta)
        cx.issue("add", result.cols(3, 3), source.cols(3, 3), speed)
        cx.release(speed)
        cx.release(delta)
        for col in (6, 7):
            cx.issue("mul", result.cols(col), source.cols(col), share)
        yield result
        cx.release(result)
    cx.release(center)
    cx.release(source)


def emit(cx):
    fields = cx.fields
    parents, counts, weights, offsets = (fields[name] for name in BINDING.reads[-4:])
    capacity = fields["particle_mass"].shape[0]
    packed = cx.temp(capacity, 28 + fields["history"].shape[1])
    start = 0
    for name in FIELDS:
        field = fields[name]
        _move(cx, packed.cols(start, field.shape[1]), field)
        start += field.shape[1]

    free = cx.binary("lt", fields["particle_valid"], 1)
    available = _constant(cx, 0.)
    ranks = []
    for slot in range(capacity):
        available = cx.binary("add", available, free.rows(slot, 1))
        ranks.append(available)
    needed = _constant(cx, 0.)
    ok = _constant(cx, 1.)
    claimed = [_constant(cx, 0.) for _ in ranks]
    requests = []
    for group in range(counts.shape[0]):
        index = parents.rows(group, 1)
        count = counts.rows(group, 1)
        enabled = cx.binary("ge", count, 1)
        cx.issue("mul", ok, ok, cx.binary("ge", count, 0))
        cx.issue("mul", ok, ok, cx.binary("le", count, weights.shape[1]))
        parent = cx.temp(1, packed.shape[1])
        cx.issue("fill", parent, parent, 0.)
        usable = cx.binary("lt", enabled, 1.)
        matches = []
        for slot in range(capacity):
            match = cx.binary("mul", cx.binary("ge", index, slot), cx.binary("le", index, slot))
            cx.issue("mul", match, match, enabled)
            matches.append(match)
            _move(cx, parent, packed.rows(slot, 1), match)
            cx.issue("add", claimed[slot], claimed[slot], match)
            cx.issue("mul", ok, ok, cx.binary("le", claimed[slot], 1.))
            valid = cx.binary("ge", fields["material"].rows(slot, 1), 0)
            cx.issue("mul", valid, valid, fields["particle_valid"].rows(slot, 1))
            cx.issue("copy_if", usable, valid, match)
        cx.issue("mul", ok, ok, usable)
        for col in (6, 7):
            value = parent.cols(col)
            good = cx.binary("mul", _finite(cx, value), cx.binary("greater", value, _constant(cx, 0.)))
            cx.issue("mul", ok, ok, cx.select(enabled, good, 1.))
        children, total = _validate_children(cx, count, weights.rows(group, 1), offsets.rows(group, 1),
                                             enabled, ok, needed)
        requests.append((parent, matches, children, total))

    overflow = cx.binary("greater", needed, available)
    cx.issue("mul", ok, ok, cx.binary("lt", overflow, 1.))
    cx.issue("lt", fields["unhandled"], ok, 1.)
    slots = fields["child_slot"]
    cx.issue("fill", slots, slots, -1)
    cursor = _constant(cx, 0.)
    ids = cx.temp(capacity, 1, nl.int32)
    for slot in range(capacity):
        label = ids.rows(slot, 1)
        cx.issue("fill", label, label, slot)
    for group, (parent, matches, children, total) in enumerate(requests):
        for active, _, _ in children:
            cx.issue("mul", active, active, ok)
        for child, result in enumerate(_split(cx, parent, children, total, children[0][0])):
            active = children[child][0]
            if child:
                cx.issue("add", cursor, cursor, active)
            target = slots.rows(group, 1).cols(child)
            for slot, rank in enumerate(ranks):
                if child:
                    diff = cx.binary("sub", rank, cursor)
                    match = cx.binary("lt", cx.binary("abs", diff), 0.5)
                    cx.issue("mul", match, match, free.rows(slot, 1))
                else:
                    match = matches[slot]
                cx.issue("mul", match, match, active)
                _move(cx, packed.rows(slot, 1), result, match)
                cx.issue("copy_if", target, ids.rows(slot, 1), match)
    start = 0
    for name in FIELDS:
        field = fields[name]
        _move(cx, field, packed.cols(start, field.shape[1]))
        start += field.shape[1]


def build(m=None, G=1, *, capacity, requests, width, history):
    """Specialize static extents; history is the flattened per-particle size."""
    sizes = (capacity, requests, width, history)
    if any(type(size) is not int or size < 0 for size in sizes) or not capacity or not history:
        raise ValueError("expected positive capacity/history and nonnegative request/child dimensions")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, capacity=capacity, requests=requests,
                                                           width=width, history=history))
    cx = _conv.Context(G)
    tails = [(capacity, cols) for cols in (3, 3, 1, 1, 1, 1, 9, 9, history)]
    tails.extend(((requests, 1), (requests, 1), (requests, width), (requests, 3 * width), (requests, width), (1, 1)))
    inputs = BINDING.reads
    writes = BINDING.writes
    if not requests or not width:
        inputs = FIELDS + (("count",) if requests else ())
        writes = FIELDS + ("unhandled",)
    for name, tail in zip((*BINDING.reads, "child_slot", "unhandled"), tails, strict=True):
        if name not in inputs and name not in writes:
            continue
        integer = name in ("material", "particle_valid", "parent_slot", "count", "child_slot", "unhandled")
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    if requests and width:
        emit(cx)
    else:
        failed = cx.fields["unhandled"]
        cx.issue("fill", failed, failed, 0)
        for group in range(requests):
            count = cx.fields["count"].rows(group, 1)
            invalid = cx.binary("add", cx.binary("lt", count, 0), cx.binary("ge", count, 1))
            cx.issue("add", failed, failed, invalid)
        cx.issue("ge", failed, failed, 1)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions["DMA"] += len(inputs) + len(outputs)

    def launch(sources):
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        _execute(slots, ops)
        results = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtype=types[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            results.append(out)
        return tuple(results)

    if not requests:
        @nki.jit
        def kernel(position, velocity, mass, volume, material, valid, gradient, affine, history):
            return launch((position, velocity, mass, volume, material, valid, gradient, affine, history))
    elif not width:
        @nki.jit
        def kernel(position, velocity, mass, volume, material, valid, gradient, affine, history, count):
            return launch((position, velocity, mass, volume, material, valid, gradient, affine, history, count))
    else:
        @nki.jit
        def kernel(position, velocity, mass, volume, material, valid, gradient, affine, history, parents, count,
                   fraction, offset):
            return launch((position, velocity, mass, volume, material, valid, gradient, affine, history, parents, count,
                           fraction, offset))

    ninputs = len(inputs)
    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:ninputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:ninputs], dtypes, input_names=inputs, output_names=writes)
