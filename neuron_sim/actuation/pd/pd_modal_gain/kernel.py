"""Runtime modal tuning and coupled implicit feedback on resident tiles."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_modal_gain",
    ("xpos", "jac", "qvel", "mass_response", "target_xpos", "target_vel", "basis", "frequency_hz",
     "damping_ratio", "timestep", "force_min", "force_max", "enabled"),
    ("response", "effective_inertia", "kp", "kd", "modal_force", "feedback", "unlimited_force",
     "qfrc_actuator", "qacc", "qvel", "velocity", "xpos", "valid"),
)
ModalResult = namedtuple("ModalResult", BINDING.writes)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)


def _shapes(nv, ntask, nmode):
    task, mode, dof = (ntask,), (nmode,), (nv,)
    square = (ntask, ntask)
    return dict(xpos=task, jac=(nv, ntask), qvel=dof, mass_response=(nv, nv), target_xpos=task,
                target_vel=task, basis=(ntask, nmode), frequency_hz=mode, damping_ratio=mode,
                timestep=(), force_min=dof, force_max=dof, enabled=mode, response=square,
                effective_inertia=mode, kp=square, kd=square, modal_force=mode, feedback=task,
                unlimited_force=dof, qfrc_actuator=dof, qacc=dof, velocity=task, valid=mode)


def _matmul(cx, left, right, *, transpose=False, out=None):
    """Stream columns of the right operand; transpose by changing strides only."""
    rows, inner = left.shape[::-1] if transpose else left.shape
    width = right.shape[1]
    if out is None:
        out = cx.temp(rows, width)
    scratch = cx.temp(rows, inner)
    strides = (1, rows) if transpose else (inner, 1)
    lhs = _chol._pattern(cx, left, rows, inner, *strides)
    product = _chol._pattern(cx, scratch, rows, inner, inner, 1)
    for col in range(width):
        rhs = _chol._pattern(cx, right.cols(col), rows, inner, 0, width)
        _chol._binary(cx, "broadcast_mul", product, lhs, rhs)
        dest = _chol._pattern(cx, out.cols(col), rows, 1, width, 0)
        _chol._binary(cx, "rhs_sum", dest, product, None)
    cx.release(scratch)
    return out


def _weight(cx, matrix, weights, *, by_row=False):
    rows, cols = matrix.shape
    result = cx.temp(rows, cols)
    strides = (1, 0) if by_row else (0, 1)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, result, rows, cols, cols, 1),
                  _chol._pattern(cx, matrix, rows, cols, cols, 1), _chol._pattern(cx, weights, rows, cols, *strides))
    return result


def _gram(cx, columns, mass, out=None):
    transformed = _matmul(cx, mass, columns)
    result = _matmul(cx, columns, transformed, transpose=True, out=out)
    cx.release(transformed)
    return result


def _vector_seed(cx, denominator):
    return cx.binary("recip_exact", denominator)


def _gains(cx, mobility):
    fields = cx.fields
    count = mobility.shape[0]
    diagonal = cx.temp(count, 1)
    for index in range(count):
        cx.issue("copy", diagonal.rows(index, 1), mobility.rows(index, 1).cols(index))
    zero = cx.binary("fill", diagonal, 0.)
    active = cx.binary("greater", diagonal, zero)
    inertia = emit_recip_or(cx, diagonal, active, 0., seed=_vector_seed, steps=0)
    cx.issue("copy", fields["effective_inertia"], inertia)
    cx.release(diagonal)
    valid = fields["valid"]
    cx.issue("greater", valid, fields["frequency_hz"], zero)
    cx.release(zero)
    cx.issue("mul", valid, valid, active)
    cx.release(active)
    cx.issue("mul", valid, valid, fields["enabled"])
    omega = cx.binary("scale", fields["frequency_hz"], 2 * np.pi)
    cx.issue("mul", omega, omega, valid)
    spring = cx.binary("mul", omega)
    cx.issue("mul", spring, spring, inertia)
    damping = cx.binary("scale", inertia, 2.)
    cx.release(inertia)
    cx.issue("mul", damping, damping, fields["damping_ratio"])
    cx.issue("mul", damping, damping, omega)
    cx.release(omega)
    basis = fields["basis"]
    for gain, name in ((spring, "kp"), (damping, "kd")):
        weighted = _weight(cx, basis, gain)
        rows, cols = basis.shape
        products = cx.temp(rows, cols)
        for index in range(rows):
            cx.issue("mul_rows", products, weighted, basis.rows(index, 1))
            cx.issue("sum_cols", fields[name].cols(index), products)
        cx.release(products)
        cx.release(weighted)
    return spring, damping


def _solve(cx, mobility, spring, damping):
    fields = cx.fields
    dt, basis = fields["timestep"], fields["basis"]
    velocity = _matmul(cx, fields["jac"], fields["qvel"], transpose=True)
    predicted = cx.binary("mul_rows", velocity, dt)
    error = cx.binary("sub", fields["target_xpos"], fields["xpos"])
    cx.issue("sub", error, error, predicted)
    cx.release(predicted)
    cx.issue("sub", velocity, fields["target_vel"], velocity)
    rhs = _matmul(cx, basis, error, transpose=True, out=fields["modal_force"])
    cx.release(error)
    speed = _matmul(cx, basis, velocity, transpose=True)
    cx.release(velocity)
    cx.issue("mul", rhs, rhs, spring)
    cx.issue("mul", speed, speed, damping)
    cx.issue("add", rhs, rhs, speed)
    cx.release(speed)
    scale = cx.binary("mul_rows", spring, dt)
    cx.issue("add", scale, scale, damping)
    cx.issue("mul_rows", scale, scale, dt)
    safe = cx.select(fields["valid"], scale, 1.)
    reciprocal = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", rhs, rhs, reciprocal)
    cx.issue("mul", scale, scale, reciprocal)
    cx.release(reciprocal)
    weighted = _weight(cx, mobility, scale, by_row=True)
    system = _weight(cx, weighted, scale)
    cx.release(weighted)
    for index in range(system.shape[0]):
        pivot = system.rows(index, 1).cols(index)
        cx.issue("offset", pivot, pivot, 1.)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    cx.release(failed)
    cx.release(inverse)
    cx.release(system)
    cx.issue("mul", rhs, rhs, scale)
    cx.release(scale)


def emit(cx, model, constants):
    fields = cx.fields
    jac, mass, basis = fields["jac"], fields["mass_response"], fields["basis"]
    _gram(cx, jac, mass, fields["response"])
    directions = _matmul(cx, jac, basis)
    mobility = _gram(cx, directions, mass)
    spring, damping = _gains(cx, mobility)
    _solve(cx, mobility, spring, damping)
    for tile in (mobility, spring, damping):
        cx.release(tile)
    feedback = _matmul(cx, basis, fields["modal_force"], out=fields["feedback"])
    raw = _matmul(cx, jac, feedback, out=fields["unlimited_force"])
    magnitude = cx.binary("abs", directions)
    cx.release(directions)
    zero = cx.binary("fill", magnitude, 0.)
    cx.issue("greater", magnitude, magnitude, zero)
    cx.release(zero)
    driven = _matmul(cx, magnitude, fields["valid"])
    cx.release(magnitude)
    lower, upper = fields["force_min"], fields["force_max"]
    mask = cx.binary("greater", lower, raw)
    clipped = cx.select(mask, lower, raw)
    cx.issue("greater", mask, clipped, upper)
    cx.issue("copy_if", clipped, upper, mask)
    cx.issue("ge", mask, driven, 1.)
    cx.release(driven)
    force = fields["qfrc_actuator"]
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, mask)
    cx.release(mask)
    cx.release(clipped)
    acc = _matmul(cx, mass, force, out=fields["qacc"])

    def advance(state, rate):
        delta = cx.binary("mul_rows", rate, fields["timestep"])
        cx.issue("add", state, state, delta)
        cx.release(delta)

    advance(fields["qvel"], acc)
    velocity = _matmul(cx, jac, fields["qvel"], transpose=True, out=fields["velocity"])
    advance(fields["xpos"], velocity)


def build(m=None, G=1, *, nv=None, ntask=None, nmode=None):
    if m is not None:
        dims = (nv or m.nv, ntask or m.ntask, nmode or m.nmode)
        return m.cache((__name__, G, *dims), lambda: build(G=G, nv=dims[0], ntask=dims[1], nmode=dims[2]))
    if not all(type(size) is int and size > 0 for size in (nv, ntask, nmode)) or nmode > ntask:
        raise ValueError("expected positive dimensions and nmode <= ntask")
    cx = _conv.Context(G)
    sizes = _shapes(nv, ntask, nmode)
    for name in _FIELDS:
        cx.fields[name] = cx.temp(*(sizes[name] + (1, 1))[:2])
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, jac, qvel, mass_response, target_xpos, target_vel, basis, frequency_hz,
               damping_ratio, timestep, force_min, force_max, enabled):
        inputs = (xpos, jac, qvel, mass_response, target_xpos, target_vel, basis, frequency_hz,
                  damping_ratio, timestep, force_min, force_max, enabled)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 12 + (np.int32,))


def bind(xpos, jac, qvel, mass_response, target_xpos, target_vel, basis, frequency_hz,
         damping_ratio, timestep, force_min=-np.inf, force_max=np.inf, enabled=True):
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype != np.float32 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric float32 mass_response")
    nenv, nv = mass.shape[:2]
    jac, basis = np.asarray(jac), np.asarray(basis)
    if jac.ndim != 3 or jac.shape[:2] != (nenv, nv) or np.shape(qvel) != (nenv, nv):
        raise ValueError("incompatible jac or qvel")
    if basis.ndim not in (2, 3) or basis.shape[-2] != jac.shape[-1] or basis.shape[-1] > jac.shape[-1]:
        raise ValueError("expected task-space mode columns")
    shapes = _shapes(nv, jac.shape[-1], basis.shape[-1])
    values = (xpos, jac, qvel, mass, target_xpos, target_vel, basis, frequency_hz, damping_ratio,
              timestep, force_min, force_max, enabled)
    inputs = dict(zip(BINDING.reads, values, strict=True))
    fields = {}
    for name, shape in shapes.items():
        dtype = bool if name in ("enabled", "valid") else np.float32
        if name in inputs:
            fields[name] = np.broadcast_to(np.asarray(inputs[name], dtype), (nenv, *shape))
        else:
            fields[name] = np.empty((nenv, *shape), dtype=dtype)
    if ((fields["timestep"] <= 0).any() or (fields["frequency_hz"] < 0).any()
            or (fields["damping_ratio"] < 0).any() or (fields["force_min"] > fields["force_max"]).any()):
        raise ValueError("invalid timestep, gains or force limits")
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    kernel = build(nv=data.jac.shape[1], ntask=data.jac.shape[2], nmode=data.basis.shape[2])
    result = kernel.simulate(data)
    return ModalResult(*(getattr(result, name) for name in BINDING.writes))
