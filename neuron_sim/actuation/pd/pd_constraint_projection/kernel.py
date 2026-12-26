"""Implicit PD in the free right-singular directions of J L."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_constraint_projection",
    ("mass_response", "efc_J", "qpos_error", "qvel_error", "qvel", "kp", "kd", "timestep"),
    ("delta_qvel", "actuator_force", "qfrc_constraint", "residual"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _matvec(cx, matrix, vector, dest, transpose=False):
    rows, width = matrix.shape
    pitch = cx.shapes[matrix.slot][-1]
    if transpose:
        rows, width = width, rows
    product = cx.temp(rows, width)
    strides = (1, pitch) if transpose else (pitch, 1)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, product, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, *strides),
                  _chol._pattern(cx, vector, rows, width, 0, cx.shapes[vector.slot][-1]))
    cx.issue("sum_cols", dest, product)
    cx.release(product)


def _dot(cx, left, right):
    result = cx.temp(1, 1)
    _matvec(cx, left, right, result, transpose=True)
    return result


def _rsqrt_seed(cx, value):
    return cx.binary("rsqrt_exact", value)


def _recip_seed(cx, value):
    return cx.binary("recip_exact", value)


def _maximum(cx, values):
    maximum = cx.binary("copy", values[0])
    for value in values[1:]:
        larger = cx.binary("greater", value, maximum)
        cx.issue("copy_if", maximum, value, larger)
        cx.release(larger)
    return maximum


def _jac_scale(cx, jac):
    """Power-of-two scaling keeps the fourth powers in the rotation in range."""
    magnitude = cx.binary("abs", jac)
    cx.issue("neg", magnitude, magnitude)
    maxima = cx.temp(jac.shape[0], 1)
    cx.issue("min_cols", maxima, magnitude)
    cx.release(magnitude)
    cx.issue("neg", maxima, maxima)
    scale = _maximum(cx, [maxima.rows(index, 1) for index in range(jac.shape[0])])
    cx.release(maxima)
    cx.issue("mask_bits", scale, scale, 0x7F800000)
    zero = cx.binary("le", scale, 0.)
    one = cx.binary("fill", scale, 1.)
    cx.issue("copy_if", scale, one, zero)
    cx.release(zero)
    cx.release(one)
    inverse = emit_recip(cx, scale, seed=_recip_seed, steps=0)
    cx.release(scale)
    return inverse


def _rotate(cx, left, right, nrow):
    """Apply a bounded Jacobi rotation to both J L and L, without forming a Gram matrix."""
    first, second = left.rows(0, nrow), right.rows(0, nrow)
    gap = _dot(cx, second, second)
    norm = _dot(cx, first, first)
    cx.issue("sub", gap, gap, norm)
    cx.release(norm)
    cross = _dot(cx, first, second)
    cx.issue("scale", cross, cross, 2.)
    negative = cx.binary("lt", gap, 0.)
    flipped = cx.binary("neg", cross)
    cx.issue("copy_if", cross, flipped, negative)
    cx.release(negative)
    cx.release(flipped)
    cx.issue("abs", gap, gap)
    radius = cx.binary("mul", gap, gap)
    square = cx.binary("mul", cross, cross)
    cx.issue("add", radius, radius, square)
    cx.release(square)
    small = cx.binary("lt", radius, 2.**-126)
    one = cx.binary("fill", radius, 1.)
    cx.issue("copy_if", radius, one, small)
    cx.release(one)
    cx.release(small)
    inverse = emit_rsqrt(cx, radius, seed=_rsqrt_seed, steps=0)
    cx.issue("mul", radius, radius, inverse)
    cx.release(inverse)
    cx.issue("add", radius, radius, gap)
    cx.release(gap)
    reciprocal = emit_recip(cx, radius, seed=_recip_seed, steps=0)
    cx.release(radius)
    cx.issue("mul", cross, cross, reciprocal)
    cx.release(reciprocal)
    length = cx.binary("mul", cross, cross)
    cx.issue("offset", length, length, 1.)
    cosine = emit_rsqrt(cx, length, seed=_rsqrt_seed, steps=0)
    cx.release(length)
    sine = cx.binary("mul", cross, cosine)
    cx.release(cross)
    left_sin = cx.binary("mul_rows", left, sine)
    right_sin = cx.binary("mul_rows", right, sine)
    cx.issue("mul_rows", left, left, cosine)
    cx.issue("mul_rows", right, right, cosine)
    cx.issue("sub", left, left, right_sin)
    cx.issue("add", right, right, left_sin)
    for tile in (cosine, sine, left_sin, right_sin):
        cx.release(tile)


def _basis(cx, lower, jac):
    nv, nrow = lower.shape[0], jac.shape[0]
    columns = [cx.temp(nrow + nv, 1) for _ in range(nv)]
    scale = _jac_scale(cx, jac)
    for index, column in enumerate(columns):
        _matvec(cx, jac, lower.cols(index), column.rows(0, nrow))
        cx.issue("mul_rows", column.rows(0, nrow), column.rows(0, nrow), scale)
        cx.issue("copy", column.rows(nrow, nv), lower.cols(index))
    cx.release(scale)
    sweeps = 1 if nv <= 2 or nrow == 1 else nv + 2
    for _ in range(sweeps):
        for index, left in enumerate(columns):
            for right in columns[index + 1:]:
                _rotate(cx, left, right, nrow)
    norms = [_dot(cx, col.rows(0, nrow), col.rows(0, nrow)) for col in columns]
    maximum = _maximum(cx, norms)
    cx.issue("scale", maximum, maximum, (max(nv, nrow) * 2.**-23)**2)
    basis = cx.temp(nv, nv)
    constrained = cx.temp(nv, nv)
    for index, (column, norm) in enumerate(zip(columns, norms, strict=True)):
        locked = cx.binary("greater", norm, maximum)
        free = cx.binary("lt", locked, 1.)
        cx.issue("mul_rows", basis.cols(index), column.rows(nrow, nv), free)
        cx.issue("mul_rows", constrained.cols(index), column.rows(nrow, nv), locked)
        for tile in (locked, free, column, norm):
            cx.release(tile)
    cx.release(maximum)
    return basis, constrained


def emit(cx, model, constants):
    """Leave all four outputs resident; lower the stream with _chol.execute_ops."""
    response, jac, pos, vel, current, kp, kd, dt = (cx.fields[name] for name in BINDING.reads)
    delta, drive, reaction, residual = (cx.fields[name] for name in BINDING.writes)
    nv = response.shape[0]
    lower = cx.binary("copy", response)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.release(failed)
    if jac.shape[0]:
        basis, constrained = _basis(cx, lower, jac)
    else:
        basis = lower
    cx.issue("mul_rows", drive, current, dt)
    cx.issue("sub", drive, pos, drive)
    cx.issue("mul", drive, kp, drive)
    cx.issue("mul", delta, kd, vel)
    cx.issue("add", drive, drive, delta)
    weight = cx.binary("mul_rows", kp, dt)
    cx.issue("add", weight, kd, weight)
    cx.issue("mul_rows", weight, weight, dt)
    system = cx.temp(nv, nv)
    weighted = cx.temp(nv, 1)
    for index in range(nv):
        cx.issue("mul", weighted, weight, basis.cols(index))
        _matvec(cx, basis, weighted, system.cols(index), transpose=True)
        diagonal = system.rows(index, 1).cols(index)
        cx.issue("offset", diagonal, diagonal, 1.)
    cx.release(weighted)
    _matvec(cx, basis, drive, delta, transpose=True)
    pivots, failed = _chol.emit_factor(cx, system)
    cx.release(failed)
    _chol.emit_solve(cx, system, pivots, delta)
    cx.release(system)
    cx.release(pivots)
    _matvec(cx, basis, delta, reaction)
    cx.issue("mul_rows", delta, reaction, dt)
    cx.issue("mul", weight, weight, reaction)
    cx.issue("sub", drive, drive, weight)
    cx.release(weight)
    if jac.shape[0]:
        cx.release(basis)
        magnitude = cx.binary("abs", reaction)
        peak = _maximum(cx, [magnitude.rows(index, 1) for index in range(nv)])
        cx.release(magnitude)
        stationary = cx.binary("le", peak, 0.)
        cx.release(peak)
        component = cx.temp(nv, 1)
        _matvec(cx, constrained, drive, component, transpose=True)
        _matvec(cx, constrained, component, reaction)
        cx.release(constrained)
        cx.release(component)
        _chol.emit_solve(cx, lower, inverse, reaction)
        for index in range(nv):
            cx.issue("copy_if", reaction.rows(index, 1), drive.rows(index, 1), stationary)
        cx.issue("neg", reaction, reaction)
        _matvec(cx, jac, delta, residual)
        cx.release(stationary)
    else:
        cx.issue("fill", reaction, reaction, 0.)
    cx.release(inverse)
    cx.release(lower)
    for output in (delta, drive, reaction, residual):
        if output.shape[0]:
            cx.issue("offset", output, output, 0.)


def build(m=None, G=1, *, nv=None, nrow=None):
    if m is not None:
        size = m.nv if nv is None else nv
        rows = make_constraint_layout(m).nefc_max if nrow is None else nrow
        return m.cache((__name__, G, size, rows), lambda: build(G=G, nv=size, nrow=rows))
    if type(nv) is not int or nv < 1 or type(nrow) is not int or nrow < 0:
        raise ValueError("expected positive nv and nonnegative nrow")
    cx = _conv.Context(G)
    sizes = [(nv, nv), (nrow, nv), *[(nv, 1)] * 5, (1, 1), *[(nv, 1)] * 3, (nrow, 1)]
    for name, shape in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    reads, writes = (tuple(name for name in names if cx.fields[name].shape[0])
                     for names in (BINDING.reads, BINDING.writes))
    inputs, outputs = (tuple(cx.fields[name].slot for name in names) for names in (reads, writes))
    shapes = tuple((128, G, max(rows, 1), width) for _, _, rows, width in cx.shapes)
    ops = tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _chol.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    @nki.jit
    def projected(response, jac, pos, vel, current, kp, kd, dt):
        return launch((response, jac, pos, vel, current, kp, kd, dt))

    @nki.jit
    def unconstrained(response, pos, vel, current, kp, kd, dt):
        return launch((response, pos, vel, current, kp, kd, dt))

    kernel = projected if nrow else unconstrained
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, tuple(shapes[index] for index in inputs), input_names=reads, output_names=writes)


def bind(mass_response, efc_J, qpos_error, qvel_error, qvel, kp, kd, timestep):
    response, jac = (np.asarray(value, np.float32) for value in (mass_response, efc_J))
    nenv, nv, width = response.shape
    if width != nv or jac.ndim != 3 or jac.shape[0] != nenv or jac.shape[2] != nv:
        raise ValueError("incompatible response and Jacobian shapes")
    joints = [np.broadcast_to(np.asarray(value, np.float32), (nenv, nv))
              for value in (qpos_error, qvel_error, qvel, kp, kd)]
    dt = np.broadcast_to(np.asarray(timestep, np.float32), (nenv,))
    if (dt <= 0).any() or (joints[3] < 0).any() or (joints[4] < 0).any():
        raise ValueError("expected positive timestep and nonnegative gains")
    return _Data(nenv, np.float32, response, jac, *joints, dt, *(np.empty_like(joints[0]) for _ in range(3)),
                 np.empty(jac.shape[:2], np.float32))


def step(mass_response, efc_J, qpos_error, qvel_error, qvel, kp, kd, timestep):
    data = bind(mass_response, efc_J, qpos_error, qvel_error, qvel, kp, kd, timestep)
    result = build(nv=data.efc_J.shape[2], nrow=data.efc_J.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
