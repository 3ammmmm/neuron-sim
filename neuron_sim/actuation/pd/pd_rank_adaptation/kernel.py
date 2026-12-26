"""Rank-adaptive implicit PD on independent, fixed-size task stacks."""

from contextlib import contextmanager
from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_rank_adaptation",
    ("inertia", "jac", "xpos", "qvel", "target_xpos", "target_vel", "kp", "kd", "timestep",
     "cutoff", "damping_start", "extra_damping", "force_min", "force_max"),
    ("response", "spectrum", "valid", "rank", "projector", "damping", "reachable", "unreachable",
     "unlimited_feedback", "unlimited_force", "qfrc_actuator", "qacc", "qvel", "velocity", "end_error", "feedback"),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@contextmanager
def _scratch(cx):
    """Release only temporary slots acquired in this build-time scope."""
    resident = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        rows, width = cx.shapes[slot][-2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _dot(cx, left, right):
    product = cx.binary("mul", left, right)
    total = cx.temp(1, 1)
    _chol._binary(cx, "rhs_sum", _chol._pattern(cx, total, 1, 1, 1, 0),
                  _chol._pattern(cx, product, 1, product.shape[0], 0, 1), None)
    cx.release(product)
    return total


def _apply(cx, matrix, vector):
    result = cx.temp(matrix.shape[0], 1)
    for col in range(matrix.shape[1]):
        term = cx.binary("mul_rows", matrix.cols(col), vector.rows(col, 1))
        if col:
            cx.issue("add", result, result, term)
        else:
            cx.issue("copy", result, term)
        cx.release(term)
    return result


def _outer_add(cx, dest, vector, weight):
    size = vector.shape[0]
    scaled = cx.binary("mul_rows", vector, weight)
    product = cx.temp(size, size)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, product, size, size, size, 1),
                  _chol._pattern(cx, scaled, size, size, 1, 0),
                  _chol._pattern(cx, vector, size, size, 0, cx.shapes[vector.slot][-1]))
    cx.issue("add", dest, dest, product)
    cx.release(product)
    cx.release(scaled)


def _whiten(cx, lower, inverse, jac):
    white = cx.binary("copy", jac)
    for col in range(jac.shape[1]):
        current = white.cols(col)
        for prev in range(col):
            term = cx.binary("mul_rows", white.cols(prev), lower.rows(col, 1).cols(prev))
            cx.issue("sub", current, current, term)
            cx.release(term)
        cx.issue("mul_rows", current, current, inverse.rows(col, 1))
    return white


def _rotate(cx, columns, basis, first, second):
    """One-sided Jacobi: normalize (|gap| + hypot(gap, cross), signed cross)."""
    op = cx.binary
    left, right = columns.cols(first), columns.cols(second)
    gap = op("sub", _dot(cx, left, left), _dot(cx, right, right))
    cross = op("scale", _dot(cx, left, right), 2.)
    square = op("add", op("mul", gap), op("mul", cross))
    active = op("greater", op("mul", cross), op("fill", square, 0.))
    safe = cx.select(active, square, 1.)
    radius = op("mul", safe, emit_rsqrt(cx, safe))
    real = op("add", op("abs", gap), radius)
    imag = cx.select(op("lt", gap, 0.), op("neg", cross), cross)
    scale = emit_rsqrt(cx, op("add", op("mul", real), op("mul", imag)))
    cosine = cx.select(active, op("mul", real, scale), 1.)
    sine = cx.select(active, op("mul", imag, scale), 0.)
    for matrix in (columns,) if basis is None else (columns, basis):
        left, right = matrix.cols(first), matrix.cols(second)
        new_left = op("add", op("mul_rows", left, cosine), op("mul_rows", right, sine))
        new_right = op("sub", op("mul_rows", right, cosine), op("mul_rows", left, sine))
        cx.issue("copy", left, new_left)
        cx.issue("copy", right, new_right)


def _modes(cx, white):
    ntask, nv = white.shape
    size = min(ntask, nv)
    columns, basis = white, None
    if ntask <= nv:
        columns = cx.temp(nv, ntask)
        basis = cx.temp(ntask, ntask)
        cx.issue("fill", basis, basis, 0.)
        for task in range(ntask):
            axis = basis.rows(task, 1).cols(task)
            cx.issue("fill", axis, axis, 1.)
            for joint in range(nv):
                cx.issue("copy", columns.rows(joint, 1).cols(task), white.rows(task, 1).cols(joint))
    for _ in range(1 if size <= 2 else 3 + size.bit_length()):
        for first, second in combinations(range(size), 2):
            with _scratch(cx):
                _rotate(cx, columns, basis, first, second)
    return columns, basis


def _adapt(cx, white, predicted, slip):
    fields, op = cx.fields, cx.binary
    kp, kd, dt, cutoff, start, extra = (fields[name] for name in BINDING.reads[6:12])
    projector, damping, unlimited = (fields[name] for name in ("projector", "damping", "unlimited_feedback"))
    for tile in (projector, damping, unlimited):
        cx.issue("fill", tile, tile, 0.)
    columns, basis = _modes(cx, white)
    slope = op("mul", extra, emit_recip(cx, op("sub", start, cutoff)))
    spectrum = fields["spectrum"]
    for index in range(columns.shape[1]):
        with _scratch(cx):
            vector = columns.cols(index)
            value = _dot(cx, vector, vector)
            keep = op("greater", value, cutoff)
            if basis is None:
                vector = op("mul_rows", vector, emit_rsqrt(cx, cx.select(keep, value, 1.)))
            else:
                vector = basis.cols(index)
            delta = cx.select(op("greater", start, value), op("sub", start, value), 0.)
            gain = op("add", kd, op("mul", slope, delta))
            _outer_add(cx, projector, vector, keep)
            _outer_add(cx, damping, vector, op("mul", keep, gain))
            drive = op("add", op("mul", kp, _dot(cx, vector, predicted)), op("mul", gain, _dot(cx, vector, slip)))
            drag = op("mul", dt, op("add", gain, op("mul", dt, kp)))
            denom = op("offset", op("mul", drag, value), 1.)
            amplitude = cx.select(keep, op("mul", drive, emit_recip(cx, denom)), 0.)
            cx.issue("add", unlimited, unlimited, op("mul_rows", vector, amplitude))
            for prev in range(index):
                old = spectrum.rows(prev, 1)
                larger = op("greater", value, old)
                tail = cx.select(larger, old, value)
                cx.issue("copy_if", old, value, larger)
                value = tail
            cx.issue("copy", spectrum.rows(index, 1), value)
    rank, valid = fields["rank"], fields["valid"]
    cx.issue("fill", rank, rank, 0.)
    for index in range(spectrum.shape[0]):
        mask = valid.rows(index, 1)
        cx.issue("greater", mask, spectrum.rows(index, 1), cutoff)
        cx.issue("add", rank, rank, mask)


def emit(cx, model, constants):
    """Consume resident inputs, updating qvel only after the single force submission."""
    fields, op = cx.fields, cx.binary
    mass, jac, pos, vel, goal, speed, kp, kd, dt = (fields[name] for name in BINDING.reads[:9])
    with _scratch(cx):
        lower = op("copy", mass)
        inverse, failed = _chol.emit_factor(cx, lower)
        cx.release(failed)
        white = _whiten(cx, lower, inverse, jac)
        response = fields["response"]
        cx.issue("fill", response, response, 0.)
        one = op("fill", dt, 1.)
        for joint in range(jac.shape[1]):
            _outer_add(cx, response, white.cols(joint), one)
        error = op("sub", goal, pos)
        initial = _apply(cx, jac, vel)
        predicted = op("sub", error, op("mul_rows", initial, dt))
        slip = op("sub", speed, initial)
        request = op("add", op("mul_rows", predicted, kp), op("mul_rows", slip, kd))
        _adapt(cx, white, predicted, slip)
        cx.issue("copy", fields["reachable"], _apply(cx, fields["projector"], request))
        cx.issue("sub", fields["unreachable"], request, fields["reachable"])
        raw = fields["unlimited_force"]
        for joint in range(jac.shape[1]):
            cx.issue("copy", raw.rows(joint, 1), _dot(cx, jac.cols(joint), fields["unlimited_feedback"]))
        low, high = fields["force_min"], fields["force_max"]
        clipped = cx.select(op("greater", low, raw), low, raw)
        submitted = fields["qfrc_actuator"]
        cx.issue("copy", submitted, clipped)
        cx.issue("copy_if", submitted, high, op("greater", clipped, high))
        acc = fields["qacc"]
        cx.issue("copy", acc, submitted)
        _chol.emit_solve(cx, lower, inverse, acc)
        cx.issue("add", vel, vel, op("mul_rows", acc, dt))
        velocity, residual = fields["velocity"], fields["end_error"]
        cx.issue("copy", velocity, _apply(cx, jac, vel))
        cx.issue("sub", residual, error, op("mul_rows", velocity, dt))
        spring = op("mul_rows", _apply(cx, fields["projector"], residual), kp)
        cx.issue("add", fields["feedback"], spring, _apply(cx, fields["damping"], op("sub", speed, velocity)))


def _shapes(ntask, nv):
    modes = min(ntask, nv)
    task, joint, scalar = (ntask, 1), (nv, 1), (1, 1)
    square = (ntask, ntask)
    inputs = ((nv, nv), (ntask, nv), task, joint, task, task, *(scalar,) * 6, joint, joint)
    outputs = (square, (modes, 1), (modes, 1), scalar, square, square, task, task, task,
               joint, joint, joint, joint, task, task, task)
    return dict(zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True))


def build(m=None, G=1, *, ntask=None, nv=None):
    if m is not None:
        ntask = m.ntask if ntask is None else ntask
        nv = m.nv if nv is None else nv
        return m.cache((__name__, G, ntask, nv), lambda: build(G=G, ntask=ntask, nv=nv))
    if type(ntask) is not int or type(nv) is not int or min(ntask, nv) < 1:
        raise ValueError("expected positive static ntask and nv")
    cx = _conv.Context(G)
    for name, shape in _shapes(ntask, nv).items():
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple((cx.fields[name].slot, name in ("rank", "valid")) for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, jac, xpos, qvel, target_xpos, target_vel, kp, kd, timestep, cutoff,
               damping_start, extra_damping, force_min, force_max):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (inertia, jac, xpos, qvel, target_xpos, target_vel, kp, kd, timestep, cutoff,
                  damping_start, extra_damping, force_min, force_max)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index, integer in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.int32 if integer else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)])


def bind(inertia, jac, xpos, qvel, target_xpos, target_vel, kp, kd, timestep, *, cutoff, damping_start,
         extra_damping, force_min=-np.inf, force_max=np.inf):
    """Pack runtime data; inertia must be SPD as in the standalone Cholesky kernel."""
    values = (inertia, jac, xpos, qvel, target_xpos, target_vel, kp, kd, timestep, cutoff,
              damping_start, extra_damping, force_min, force_max)
    nenv, ntask, nv = np.asarray(jac).shape
    if np.asarray(inertia).shape != (nenv, nv, nv):
        raise ValueError("incompatible inertia and jac")
    shapes = _shapes(ntask, nv)
    fields = {}
    for name, value in zip(BINDING.reads, values, strict=True):
        shape = shapes[name] if name in ("inertia", "jac") else shapes[name][:1]
        if name in BINDING.reads[6:12]:
            shape = ()
        fields[name] = np.broadcast_to(np.asarray(value, np.float32), (nenv, *shape))
    for name in BINDING.writes:
        if name not in fields:
            shape = shapes[name] if name in ("response", "projector", "damping") else shapes[name][:1]
            dtype = bool if name == "valid" else (np.int32 if name == "rank" else np.float32)
            fields[name] = np.empty((nenv,) if name == "rank" else (nenv, *shape), dtype=dtype)
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    return build(ntask=data.jac.shape[1], nv=data.jac.shape[2]).simulate(data)
