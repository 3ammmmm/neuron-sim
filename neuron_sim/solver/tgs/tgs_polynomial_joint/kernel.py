"""Resident polynomial joint rows with runtime connectivity and ordered sweeps."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding("tgs_polynomial_joint",
                  ("qpos_in", "qvel_in", "inv_mass", "joint_ids", "polycoef", "timestep",
                   "max_impulse", "eq_active", "qpos0"),
                  ("error", "derivative", "response", "impulse", "qpos", "qvel"))
PolynomialJointTrace = namedtuple("PolynomialJointTrace", BINDING.writes)


def _masks(cx, index, ndof):
    masks = []
    for axis in range(ndof):
        lower = cx.binary("ge", index, axis)
        upper = cx.binary("lt", index, axis + 1)
        cx.issue("mul", lower, lower, upper)
        cx.release(upper)
        masks.append(lower)
    return masks


def _read(cx, state, masks):
    value = cx.temp(1, 1)
    cx.issue("fill", value, value, 0.)
    for axis, mask in enumerate(masks):
        cx.issue("copy_if", value, state.rows(axis, 1), mask)
    return value


def _assemble(cx, offset, left, right, weight1, weight2, coeff, active, inv_dt, history):
    error, slope, response, total = history
    argument = _read(cx, offset, right)
    value = cx.binary("mul", argument, coeff.cols(4))
    for power in (3, 2, 1, 0):
        cx.issue("add", value, coeff.cols(power), value)
        if power:
            cx.issue("mul", value, argument, value)
    residual = _read(cx, offset, left)
    cx.issue("sub", residual, residual, value)
    cx.release(value)
    derivative = cx.binary("scale", argument, 4.)
    cx.issue("mul", derivative, derivative, coeff.cols(4))
    for power in (3, 2):
        term = cx.binary("scale", coeff.cols(power), float(power))
        cx.issue("add", derivative, term, derivative)
        cx.release(term)
        cx.issue("mul", derivative, argument, derivative)
    cx.issue("add", derivative, coeff.cols(1), derivative)
    cx.release(argument)
    for field in history:
        cx.issue("fill", field, field, 0.)
    cx.issue("copy_if", error, residual, active)
    cx.issue("copy_if", slope, derivative, active)
    cx.release(residual)
    cx.release(derivative)
    direction = cx.binary("neg", weight2)
    cx.issue("mul", direction, direction, slope)
    diagonal = cx.binary("mul", slope, direction)
    cx.issue("sub", diagonal, weight1, diagonal)
    cx.issue("copy_if", response, diagonal, active)
    cx.release(diagonal)
    positive = cx.binary("greater", response, total)
    inverse = prim_recip.emit_recip_or(cx, response, positive, 0.)
    target = cx.binary("neg", error)
    cx.issue("mul", target, target, inv_dt)
    return slope, total, direction, inverse, target, positive


def _solve(cx, velocity, left, right, weight1, cap, slope, total, direction, inverse, target, positive):
    first = _read(cx, velocity, left)
    second = _read(cx, velocity, right)
    delta = cx.binary("mul", slope, second)
    cx.issue("sub", delta, first, delta)
    cx.issue("sub", delta, target, delta)
    numerator = cx.select(positive, delta, 0.)
    cx.issue("mul", delta, numerator, inverse)
    cx.release(numerator)
    cx.issue("add", delta, total, delta)
    lower = cx.binary("neg", cap)
    for limit, lhs, rhs in ((lower, lower, delta), (cap, delta, cap)):
        clipped = cx.binary("greater", lhs, rhs)
        cx.issue("copy_if", delta, limit, clipped)
        cx.release(clipped)
    cx.release(lower)
    change = cx.binary("sub", delta, total)
    cx.issue("copy", total, delta)
    for speed, factor, masks in ((first, weight1, left), (second, direction, right)):
        cx.issue("mul", delta, factor, change)
        cx.issue("add", speed, speed, delta)
        for axis, mask in enumerate(masks):
            cx.issue("copy_if", velocity.rows(axis, 1), speed, mask)
        cx.release(speed)
    cx.release(change)
    cx.release(delta)


def emit(cx, qpos, qvel, inv_mass, joint_ids, polycoef, timestep, max_impulse, eq_active, qpos0,
         *, substeps, iterations):
    """Borrow input tiles and return six owned histories, with substep last."""
    ndof, nrow = qpos.shape[0], joint_ids.shape[0]
    outputs = [cx.temp(size, substeps) for size in (nrow, nrow, nrow, nrow, ndof, ndof)]
    position, velocity = cx.binary("copy", qpos), cx.binary("copy", qvel)
    duration = cx.binary("scale", timestep, 1. / substeps)
    inv_dt = prim_recip.emit_recip(cx, duration)
    geometry = []
    for row in range(nrow):
        pair = joint_ids.rows(row, 1)
        left, right = (_masks(cx, pair.cols(side), ndof) for side in (0, 1))
        geometry.append((left, right, _read(cx, inv_mass, left), _read(cx, inv_mass, right)))
    for step in range(substeps):
        offset = cx.binary("sub", position, qpos0)
        rows = []
        for row, axes in enumerate(geometry):
            history = [field.rows(row, 1).cols(step) for field in outputs[:4]]
            rows.append(_assemble(cx, offset, *axes, polycoef.rows(row, 1), eq_active.rows(row, 1), inv_dt, history))
        cx.release(offset)
        for _ in range(iterations):
            for row, coefficients in enumerate(rows):
                _solve(cx, velocity, *geometry[row][:3], max_impulse.rows(row, 1), *coefficients)
        for coefficients in rows:
            for tile in coefficients[2:]:
                cx.release(tile)
        for axis in range(ndof):
            increment = cx.binary("mul", duration, velocity.rows(axis, 1))
            current = position.rows(axis, 1)
            cx.issue("add", current, current, increment)
            cx.release(increment)
        cx.issue("copy", outputs[4].cols(step), position)
        cx.issue("copy", outputs[5].cols(step), velocity)
    for left, right, weight1, weight2 in geometry:
        for tile in (*left, *right, weight1, weight2):
            cx.release(tile)
    for tile in (position, velocity, duration, inv_dt):
        cx.release(tile)
    return outputs


def build(m=None, G=1, *, ndof=2, nrow=1, substeps=1, iterations=1):
    sizes = (ndof, nrow, substeps, iterations)
    if any(type(size) is not int or size < 1 for size in sizes) or ndof < 2:
        raise ValueError("expected at least two axes and positive integer row, substep and sweep counts")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, ndof=ndof, nrow=nrow,
                                                           substeps=substeps, iterations=iterations))
    cx = _conv.Context(G)
    inputs = [cx.temp(ndof, 1), cx.temp(ndof, 1), cx.temp(ndof, 1), cx.temp(nrow, 2, nl.int32),
              cx.temp(nrow, 5), cx.temp(1, 1), cx.temp(nrow, 1), cx.temp(nrow, 1, nl.int32), cx.temp(ndof, 1)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, substeps=substeps, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(qpos_in, qvel_in, inv_mass, joint_ids, polycoef, timestep, max_impulse, eq_active, qpos0):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (qpos_in, qvel_in, inv_mass, joint_ids, polycoef, timestep, max_impulse, eq_active, qpos0)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def tgs_polynomial_joint(qpos, qvel, inv_mass, joint_ids, polycoef, timestep, substeps, iterations,
                         max_impulse=np.inf, eq_active=True, qpos0=0):
    """Simulate float32 standalone ports; broadcast inputs without resolving joint relationships."""
    nenv, ndof = qpos.shape
    pairs = np.asarray(joint_ids)
    if qvel.shape != qpos.shape or qpos.dtype != np.float32 or qvel.dtype != np.float32:
        raise ValueError("expected matching float32 states")
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu'
            or any(not (0 <= left < ndof and 0 <= right < ndof and left != right) for left, right in pairs)):
        raise ValueError("expected distinct in-range joint pairs")
    nrow = len(pairs)
    kernel = build(ndof=ndof, nrow=nrow, substeps=substeps, iterations=iterations)
    sizes = (nrow,) * 4 + (ndof,) * 2
    if not nenv:
        return PolynomialJointTrace(*(np.empty((0, size, substeps), np.float32) for size in sizes))
    values = (qpos, qvel, inv_mass, pairs, polycoef, timestep, max_impulse, eq_active, qpos0)
    fields = ((ndof,), (ndof,), (ndof,), (nrow, 2), (nrow, 5), (), (nrow,), (nrow,), (ndof,))
    data = SimpleNamespace(nenv=nenv)
    for name, value, shape in zip(kernel.reads, values, fields, strict=True):
        setattr(data, name, np.broadcast_to(value, (nenv, *shape)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return PolynomialJointTrace(*(np.concatenate(parts).reshape(-1, size, substeps)[:nenv]
                                  for parts, size in zip(zip(*batches, strict=True), sizes, strict=True)))
