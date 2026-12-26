"""Batched hierarchical implicit PD with a runtime mass and task Jacobian."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_nullspace",
    ("inertia", "jac", "xpos", "qpos", "qvel", "target_xpos", "target_vel", "kp", "kd", "ref_qpos",
     "posture_kp", "posture_kd", "timestep", "force_min", "force_max", "fixed"),
    ("task_force", "primary", "secondary", "submitted", "delta_qvel", "valid"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_TASK = ("xpos", "target_xpos", "target_vel", "kp", "kd", "task_force", "valid")


class _Tiles:
    """Scoped temporaries; vectors are rows, solve RHS vectors are columns."""

    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def temp(self, rows, width):
        tile = self.cx.temp(rows, width)
        self.temps.append(tile)
        return tile

    def release(self):
        for tile in self.temps:
            self.cx.release(tile)

    def op(self, name, left, right=None):
        result = self.temp(*left.shape)
        self.cx.issue(name, result, left, right)
        return result

    def mul(self, left, right):
        return self.op("mul", left, right)

    def add(self, left, right):
        return self.op("add", left, right)

    def sub(self, left, right):
        return self.op("sub", left, right)

    def scale_rows(self, matrix, factors):
        rows, width = matrix.shape
        if factors.shape not in ((1, 1), (1, rows)):
            raise ValueError("expected scalar or one factor per row")
        result = self.temp(rows, width)
        pattern = _chol._pattern
        pitch = self.cx.shapes[matrix.slot][-1]
        _chol._binary(self.cx, "broadcast_mul", pattern(self.cx, result, rows, width, width, 1),
                      pattern(self.cx, matrix, rows, width, pitch, 1),
                      pattern(self.cx, factors, rows, width, 0 if factors.shape == (1, 1) else 1, 0))
        return result

    def outer_update(self, op, matrix, left, right):
        rows, width = matrix.shape
        product = self.cx.temp(rows, width)
        pattern = _chol._pattern
        _chol._binary(self.cx, "broadcast_mul", pattern(self.cx, product, rows, width, width, 1),
                      pattern(self.cx, left, rows, width, 1, 0), pattern(self.cx, right, rows, width, 0, 1))
        self.cx.issue(op, matrix, matrix, product)
        self.cx.release(product)

    def transpose(self, matrix, dst=None):
        rows, width = matrix.shape
        if dst is None:
            dst = self.temp(width, rows)
        pattern = _chol._pattern
        self.cx.ops.append(("transpose_copy", pattern(self.cx, dst, width, rows, self.cx.shapes[dst.slot][-1], 1),
                            pattern(self.cx, matrix, width, rows, 1, self.cx.shapes[matrix.slot][-1]), None))
        self.cx.instructions["Vector"] += 1
        return dst

    def total(self, matrix):
        rows, width = matrix.shape
        result = self.temp(1, rows)
        _chol._binary(self.cx, "rhs_sum", _chol._pattern(self.cx, result, rows, 1, 1, 0),
                      _chol._pattern(self.cx, matrix, rows, width, self.cx.shapes[matrix.slot][-1], 1), None)
        return result

    def apply(self, matrix, vector):
        return self.total(self.op("mul_rows", matrix, vector))

    def positive(self, value):
        return self.op("greater", value, self.op("fill", value, 0.))

    def solve(self, matrix, rhs):
        inverse, failed = _chol.emit_factor(self.cx, matrix)
        _chol.emit_solve(self.cx, matrix, inverse, rhs)
        self.cx.release(inverse)
        self.cx.release(failed)
        return rhs


def _vector_seed(cx, denominator):
    return cx.binary("recip_exact", denominator)


def _project(tiles, effective, rows, feedback, free):
    """Solve all H systems together, then orthogonalize rows and responses in lockstep."""
    cx = tiles.cx
    count, size = rows.shape
    rhs = tiles.temp(size, count + 1)
    tiles.transpose(feedback, rhs.cols(0))
    tiles.transpose(rows, rhs.cols(1, count))
    tiles.solve(effective, rhs)
    acceleration = tiles.transpose(rhs.cols(0))
    response = tiles.transpose(rhs.cols(1, count))
    cutoff = tiles.op("scale", tiles.total(tiles.mul(rows, response)), 2.**-19)
    remaining = tiles.total(free)
    for index in range(count):
        work = _Tiles(cx)
        row = rows.rows(index, 1)
        direction = response.rows(index, 1)
        pivot = work.apply(row, direction)
        keep = work.mul(work.op("greater", pivot, cutoff.cols(index)), work.positive(remaining))
        cx.issue("sub", remaining, remaining, keep)
        inverse = emit_recip_or(cx, pivot, keep, 0., seed=_vector_seed, steps=0)
        amount = work.mul(inverse, work.apply(row, acceleration))
        cx.issue("sub", acceleration, acceleration, work.scale_rows(direction, amount))
        length = count - index - 1
        if length:
            tail = rows.rows(index + 1, length)
            weights = work.scale_rows(work.apply(tail, direction), inverse)
            for matrix, base in ((rows, row), (response, direction)):
                work.outer_update("sub", matrix.rows(index + 1, length), weights, base)
        cx.release(inverse)
        work.release()
    return tiles.scale_rows(acceleration, tiles.positive(remaining))


def emit(cx, model=None, constants=()):
    inertia, jac, xpos, qpos, qvel, goal, speed, kp, kd, ref, pk, pd, dt, low, high, fixed = (
        cx.fields[name] for name in BINDING.reads)
    force, primary, secondary, submitted, delta, valid = (cx.fields[name] for name in BINDING.writes)
    tiles = _Tiles(cx)
    add, sub, mul, scale = tiles.add, tiles.sub, tiles.mul, tiles.scale_rows
    count, size = jac.shape
    free = tiles.op("lt", fixed, 0.5)
    mass = scale(tiles.op("mul_rows", inertia, free), free)
    for axis in range(size):
        diag = mass.rows(axis, 1).cols(axis)
        cx.issue("add", diag, diag, fixed.cols(axis))
    masked = tiles.op("mul_rows", jac, free)
    moving = tiles.positive(tiles.total(tiles.op("abs", masked)))
    cx.issue("mul", valid, moving, tiles.positive(add(kp, kd)))
    rows = scale(masked, valid)
    transpose = tiles.transpose(rows)
    velocity = tiles.apply(rows, qvel)
    error = sub(sub(goal, xpos), scale(velocity, dt))
    drive = mul(valid, add(mul(kp, error), mul(kd, sub(speed, velocity))))
    weight = scale(add(kd, scale(kp, dt)), dt)
    weighted = scale(rows, weight)
    system = tiles.op("copy", mass)
    for index in range(count):
        tiles.outer_update("add", system, rows.rows(index, 1), weighted.rows(index, 1))
    rhs = tiles.transpose(tiles.apply(transpose, drive))
    acceleration = tiles.transpose(tiles.solve(system, rhs))
    cx.issue("sub", force, drive, mul(weight, tiles.apply(rows, acceleration)))
    cx.issue("copy", primary, tiles.apply(transpose, force))

    damping = add(pd, scale(pk, dt))
    posture = sub(mul(pk, sub(ref, qpos)), mul(damping, add(qvel, scale(acceleration, dt))))
    effective = tiles.op("copy", mass)
    diagonal = scale(damping, dt)
    for axis in range(size):
        diag = effective.rows(axis, 1).cols(axis)
        cx.issue("add", diag, diag, diagonal.cols(axis))
    projected = _project(tiles, effective, rows, mul(free, posture), free)
    cx.issue("copy", secondary, tiles.apply(mass, projected))
    active = tiles.positive(add(tiles.total(valid), tiles.total(mul(free, damping))))
    total = add(primary, secondary)
    cx.issue("copy_if", total, low, tiles.op("greater", low, total))
    cx.issue("copy_if", total, high, tiles.op("greater", total, high))
    cx.issue("mul", submitted, total, scale(free, active))
    impulse = tiles.transpose(scale(submitted, dt))
    tiles.transpose(tiles.solve(mass, impulse), delta)
    tiles.release()


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == "transpose_copy":
            nisa.tensor_copy(dst=_chol._ap(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def build(m=None, G=1, *, nv=None, ntask=None):
    if m is not None:
        size = m.nv if nv is None else nv
        count = m.ntask if ntask is None else ntask
        return m.cache((__name__, G, size, count), lambda: build(G=G, nv=size, ntask=count))
    if not all(type(dim) is int and dim > 0 for dim in (nv, ntask)):
        raise ValueError("expected positive nv and ntask")
    cx = _conv.Context(G)
    shapes = {"inertia": (nv, nv), "jac": (ntask, nv), "timestep": (1, 1)}
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*shapes.get(name, (1, ntask if name in _TASK else nv)))
    emit(cx)
    slots_shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, jac, xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
               timestep, force_min, force_max, fixed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in slots_shapes]
        inputs = (inertia, jac, xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
                  timestep, force_min, force_max, fixed)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(slots_shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        slots_shapes[:len(BINDING.reads)], (np.float32,) * (len(BINDING.reads) - 1) + (np.int32,))


def bind(inertia, jac, xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
         timestep, force_min=-np.inf, force_max=np.inf, fixed=False):
    inertia, jac = np.asarray(inertia), np.asarray(jac, np.float32)
    if inertia.dtype != np.float32 or inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError("expected square float32 inertia batch")
    if (inertia != inertia.swapaxes(1, 2)).any():
        raise ValueError("expected symmetric inertia")
    nenv, size = inertia.shape[:2]
    if jac.ndim != 3 or jac.shape[::2] != (nenv, size):
        raise ValueError("expected jac of shape (nenv, ntask, nv)")
    values = (xpos, qpos, qvel, target_xpos, target_vel, kp, kd, ref_qpos, posture_kp, posture_kd,
              timestep, force_min, force_max, fixed)
    fields = {"inertia": inertia, "jac": jac}
    for name, value in zip(BINDING.reads[2:], values, strict=True):
        shape = (nenv,) if name == "timestep" else (nenv, jac.shape[1] if name in _TASK else size)
        fields[name] = np.broadcast_to(np.asarray(value, bool if name == "fixed" else np.float32), shape)
    if (fields["timestep"] <= 0).any() or (fields["force_min"] > fields["force_max"]).any():
        raise ValueError("expected positive timestep and ordered limits")
    if any((fields[name] < 0).any() for name in ("kp", "kd", "posture_kp", "posture_kd")):
        raise ValueError("expected nonnegative gains")
    for name in BINDING.writes:
        shape = (nenv, jac.shape[1] if name in _TASK else size)
        fields[name] = np.empty(shape, bool if name == "valid" else np.float32)
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], ntask=data.jac.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
