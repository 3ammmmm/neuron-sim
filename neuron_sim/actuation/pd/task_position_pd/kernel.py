"""One dense implicit Cartesian drive solve per environment."""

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
    "task_position_pd",
    ("xpos", "jacp", "qvel", "mass_response", "target_xpos", "target_vel", "kp", "kd",
     "timestep", "force_min", "force_max", "enabled"),
    ("raw", "submitted", "qfrc", "qacc", "valid", "bad_env"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _view(cx, tile, rows=None, cols=None, row_stride=None, col_stride=1):
    pitch = cx.shapes[tile.slot][-1]
    return _chol._pattern(cx, tile, rows or tile.shape[0], cols or tile.shape[1],
                          pitch if row_stride is None else row_stride, col_stride)


def _matmul(cx, dst, left, right, *, transpose_left=False, transpose_right=False):
    """Reduce one output column at a time; no replicated matrix batch in SBUF."""
    rows, cols = dst.shape
    inner = left.shape[0 if transpose_left else 1]
    product = cx.temp(rows, inner)
    lhs = _view(cx, left, rows, inner, 1, rows) if transpose_left else _view(cx, left)
    for column in range(cols):
        vector = right.rows(column, 1) if transpose_right else right.cols(column)
        rhs = _view(cx, vector, rows, inner, 0, 1 if transpose_right else cols)
        _chol._binary(cx, "broadcast_mul", _view(cx, product), lhs, rhs)
        _chol._binary(cx, "rhs_sum", _view(cx, dst.cols(column)), _view(cx, product), None)
    cx.release(product)


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == "masked_jac":
            index, offset, pattern = right
            predicate = slots[index].view(nl.uint32).ap(pattern=pattern, offset=offset)
            nisa.tensor_copy_predicated(dst=_chol._ap(slots, dst), src=_chol._ap(slots, left), predicate=predicate)
        elif op == "strided_copy":
            nisa.tensor_copy(dst=_chol._ap(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _mark_nonfinite(cx, flag, field):
    exponent = cx.binary("mask_bits", field, 0x7f800000)
    cx.issue("ge", exponent, exponent, float("inf"))
    count = cx.temp(1, 1)
    _chol._binary(cx, "rhs_sum", _view(cx, count), _view(cx, exponent, 1, field.shape[0]), None)
    cx.release(exponent)
    present = cx.binary("ge", count, 1.)
    cx.issue("copy_if", flag, present, present)
    cx.release(present)
    cx.release(count)


def emit(cx, model, constants):
    pos, jacp, vel, mass, goal, speed, kp, kd, dt, low, high, enabled = (
        cx.fields[name] for name in BINDING.reads)
    raw, submitted, qfrc, qacc, valid, bad = (cx.fields[name] for name in BINDING.writes)
    size, nv = pos.shape[0], vel.shape[0]
    jac = cx.temp(size, nv)
    cx.issue("fill", jac, jac, 0.)
    for task in range(size // 3):
        _chol._binary(cx, "masked_jac", _view(cx, jac.rows(3 * task, 3)),
                      _view(cx, jacp.rows(nv * task, nv), 3, nv, 1, 3),
                      _view(cx, enabled.rows(task, 1), 3, nv, 0, 0))

    response = cx.temp(size, nv)
    system = cx.temp(size, size)
    _matmul(cx, response, jac, mass)
    _matmul(cx, system, response, jac, transpose_right=True)
    cx.release(response)
    velocity = cx.temp(size, 1)
    _matmul(cx, velocity, jac, vel)
    error = cx.binary("sub", goal, pos)
    cx.issue("mul_rows", raw, velocity, dt)
    cx.issue("sub", error, error, raw)
    cx.issue("mul", error, kp, error)
    cx.issue("sub", velocity, speed, velocity)
    cx.issue("mul", velocity, kd, velocity)
    cx.issue("add", error, error, velocity)
    cx.release(velocity)

    weight = cx.binary("mul_rows", kp, dt)
    cx.issue("add", weight, kd, weight)
    cx.issue("mul_rows", weight, weight, dt)
    diagonal = _view(cx, system, size, 1, size + 1, 0)
    _chol._binary(cx, "strided_copy", _view(cx, raw), diagonal, None)
    zero = cx.binary("fill", weight, 0.)
    cx.issue("greater", valid, raw, zero)
    cx.issue("greater", raw, weight, zero)
    cx.issue("mul", valid, valid, raw)
    cx.release(zero)
    safe = cx.select(valid, weight, 1.)
    cx.release(weight)
    root_inverse = emit_rsqrt(cx, safe)
    cx.issue("mul", safe, safe, root_inverse)
    cx.release(root_inverse)
    inverse = emit_recip(cx, safe, seed=lambda context, value: context.binary("recip_exact", value), steps=0)
    scale = cx.select(valid, safe, 0.)
    cx.release(safe)
    cx.issue("mul", error, error, inverse)
    cx.release(inverse)
    rhs = cx.select(valid, error, 0.)
    cx.release(error)
    for strides in ((1, 0), (0, 1)):
        _chol._binary(cx, "broadcast_mul", _view(cx, system), _view(cx, system),
                      _view(cx, scale, size, size, *strides))
    _chol._binary(cx, "strided_copy", _view(cx, raw), diagonal, None)
    cx.issue("offset", raw, raw, 1.)
    _chol._binary(cx, "strided_copy", diagonal, _view(cx, raw), None)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, rhs)
    cx.release(pivots)
    cx.release(system)
    cx.issue("copy", bad, failed)
    cx.release(failed)
    cx.issue("mul", raw, scale, rhs)
    cx.release(scale)
    cx.release(rhs)

    clipped = cx.binary("copy", raw)
    for bound, lhs, rhs_bound in ((low, low, clipped), (high, clipped, high)):
        outside = cx.binary("greater", lhs, rhs_bound)
        cx.issue("copy_if", clipped, bound, outside)
        cx.release(outside)
    cx.issue("fill", submitted, submitted, 0.)
    cx.issue("copy_if", submitted, clipped, valid)
    cx.release(clipped)
    _matmul(cx, qfrc, jac, submitted, transpose_left=True)
    cx.release(jac)
    _matmul(cx, qacc, mass, qfrc)
    for field in (raw, submitted, qfrc, qacc):
        _mark_nonfinite(cx, bad, field)


def build(m=None, G=1, *, nv=None, ntask=1):
    if m is not None:
        nv = m.nv if nv is None else nv
        return m.cache((__name__, G, nv, ntask), lambda: build(G=G, nv=nv, ntask=ntask))
    if type(nv) is not int or type(ntask) is not int or min(nv, ntask) < 1:
        raise ValueError("nv and ntask must be positive integers")
    cx = _conv.Context(G)
    dims = {"jacp": (ntask * nv, 3), "mass_response": (nv, nv), "enabled": (ntask, 1),
            "timestep": (1, 1), "bad_env": (1, 1), "qfrc": (nv, 1), "qvel": (nv, 1), "qacc": (nv, 1)}
    for name in BINDING.reads + BINDING.writes:
        dtype = nl.int32 if name == "enabled" else nl.float32
        cx.fields[name] = cx.temp(*dims.get(name, (3 * ntask, 1)), dtype=dtype)
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
               force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
                  force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index in outputs[-2:] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,))


def bind(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Broadcast runtime inputs without constructing any feedback on the host."""
    mass = np.asarray(mass_response)
    if mass.dtype != np.float32 or mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("Expected symmetric float32 mass response batch")
    nenv, nv = mass.shape[:2]
    jac = np.asarray(jacp, np.float32)
    vel = np.asarray(qvel, np.float32)
    if jac.ndim != 4 or jac.shape[0] != nenv or jac.shape[2:] != (nv, 3) or vel.shape != (nenv, nv):
        raise ValueError("Incompatible jacp or qvel shape")
    shape = (nenv, jac.shape[1], 3)
    pos, goal, speed, kp, kd, low, high = (np.broadcast_to(np.asarray(value, np.float32), shape)
                                           for value in (xpos, target_xpos, target_vel, kp, kd, force_min, force_max))
    dt = np.broadcast_to(np.asarray(timestep, np.float32), (nenv,))
    enabled = np.broadcast_to(np.asarray(enabled, bool), shape[:2])
    if (dt <= 0).any() or (kp < 0).any() or (kd < 0).any() or (low > high).any():
        raise ValueError("Expected positive timestep, nonnegative gains and ordered force limits")
    return _Data(nenv, np.float32, pos, jac, vel, mass, goal, speed, kp, kd, dt, low, high, enabled,
                 np.empty_like(pos), np.empty_like(pos), np.empty_like(vel), np.empty_like(vel),
                 np.empty(shape, bool), np.empty(nenv, bool))


def step(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Return the five Cartesian drive outputs; bind/simulate also exposes bad_env."""
    data = bind(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
                force_min, force_max, enabled)
    result = build(nv=data.qvel.shape[1], ntask=data.jacp.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes[:-1])
