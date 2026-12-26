"""Frozen relative-frame implicit PD, with both world frames supplied at launch."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_relative_frame",
    ("world_xpos", "world_xquat", "world_jac", "ref_xpos", "ref_xquat", "ref_jac", "initial_qvel",
     "mass_response", "target_xpos", "target_xquat", "target_vel", "kp", "kd", "timestep", "force_min",
     "force_max", "enabled"),
    ("xpos", "xquat", "jac", "velocity", "error", "response", "feedback", "unlimited_force",
     "qfrc_actuator", "qacc", "delta_qvel", "qvel", "end_velocity", "valid"),
)
RelativeResult = namedtuple("RelativeResult", BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)


_DOFS = ("initial_qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc", "delta_qvel", "qvel")


def _shapes(nv):
    shapes = dict.fromkeys(_DOFS, (nv,))
    shapes.update(dict.fromkeys(("world_xpos", "ref_xpos", "target_xpos", "xpos"), (3,)))
    shapes.update(dict.fromkeys(("world_xquat", "ref_xquat", "target_xquat", "xquat"), (4,)))
    shapes.update(dict.fromkeys(("world_jac", "ref_jac", "jac"), (nv, 6)))
    shapes.update(dict.fromkeys(("target_vel", "kp", "kd", "enabled", "velocity", "error", "feedback",
                                 "end_velocity", "valid"), (6,)))
    shapes.update(mass_response=(nv, nv), response=(6, 6), timestep=())
    return shapes


def _rotation_error(cx, current, target, out):
    inverse = _math.emit_quat_inv(cx, current)
    delta = _math.emit_quat_mul(cx, target, inverse)
    cx.release(inverse)
    scalar, vector = delta.cols(0), delta.cols(1, 3)
    key = cx.binary("copy", vector.cols(0))
    magnitude = cx.binary("abs", delta)
    largest = cx.binary("copy", magnitude.cols(1))
    for col in (2, 3):
        wins = cx.binary("greater", magnitude.cols(col), largest)
        cx.issue("copy_if", key, delta.cols(col), wins)
        cx.issue("copy_if", largest, magnitude.cols(col), wins)
        cx.release(wins)
    half_turn = cx.binary("le", magnitude.cols(0), 0.)
    sign = cx.select(half_turn, key, scalar)
    flip = cx.binary("lt", sign, 0.)
    _math._release(cx, key, magnitude, largest, half_turn, sign)
    negated = cx.binary("neg", delta)
    for col in range(4):
        cx.issue("copy_if", delta.cols(col), negated.cols(col), flip)
    _math._release(cx, negated, flip)
    axis, sine = emit_normalize3(cx, vector)
    angle = emit_atan2(cx, sine, scalar)
    cx.issue("scale", angle, angle, 2.)
    for col in range(3):
        cx.issue("mul", out.cols(col), axis.cols(col), angle)
    _math._release(cx, delta, axis, sine, angle)


def _relative(cx):
    fields = cx.fields
    jac = fields["jac"]
    nv = jac.shape[0]
    offset = cx.binary("sub", fields["world_xpos"], fields["ref_xpos"])
    rotation = _math.emit_quat_to_mat(cx, fields["ref_xquat"])
    position = _math.emit_mat_t_vec(cx, rotation, offset)
    cx.issue("copy", fields["xpos"], position)
    cx.issue("sub", fields["error"].cols(0, 3), fields["target_xpos"], position)
    offsets = _conv.gather_static(cx, offset, [0] * nv)
    rotations = _conv.gather_static(cx, rotation, [0] * nv)
    _math._release(cx, position, offset, rotation)
    shift = _math.emit_cross(cx, fields["ref_jac"].cols(3, 3), offsets)
    difference = cx.binary("sub", fields["world_jac"], fields["ref_jac"])
    linear = difference.cols(0, 3)
    cx.issue("sub", linear, linear, shift)
    _math._release(cx, shift, offsets)
    for start in (0, 3):
        local = _math.emit_mat_t_vec(cx, rotations, difference.cols(start, 3))
        cx.issue("copy", jac.cols(start, 3), local)
        cx.release(local)
    _math._release(cx, rotations, difference)
    inverse = _math.emit_quat_inv(cx, fields["ref_xquat"])
    product = _math.emit_quat_mul(cx, inverse, fields["world_xquat"])
    unit = _math._normalize_quat(cx, product)
    cx.issue("copy", fields["xquat"], unit)
    _math._release(cx, inverse, product, unit)
    _rotation_error(cx, fields["xquat"], fields["target_xquat"], fields["error"].cols(3, 3))


def _matvec(cx, matrix, column, out):
    """Accumulate across columns in parallel over every output row."""
    term = cx.temp(*out.shape)
    for col in range(matrix.shape[1]):
        cx.issue("mul_rows", term if col else out, matrix.cols(col), column.rows(col, 1))
        if col:
            cx.issue("add", out, out, term)
    cx.release(term)


def _twist(cx, jac, column, out):
    products = _math._scale(cx, column, jac)
    cx.issue("copy", out, products.rows(0, 1))
    for row in range(1, jac.shape[0]):
        cx.issue("add", out, out, products.rows(row, 1))
    cx.release(products)


def _feedback(cx):
    fields = cx.fields
    jac, response, valid = fields["jac"], fields["response"], fields["valid"]
    _twist(cx, jac, fields["initial_qvel"], fields["velocity"])
    projected = cx.temp(jac.shape[0], 1)
    diagonal = cx.temp(1, 6)
    for row in range(6):
        _matvec(cx, fields["mass_response"], jac.cols(row), projected)
        _twist(cx, jac, projected, response.cols(6 * row, 6))
        cx.issue("copy", diagonal.cols(row), response.cols(7 * row))
    cx.release(projected)
    dt, velocity = fields["timestep"], fields["velocity"]
    kp = cx.select(fields["enabled"], fields["kp"], 0.)
    kd = cx.select(fields["enabled"], fields["kd"], 0.)
    weight = _math._scale(cx, dt, kp)
    cx.issue("add", weight, weight, kd)
    for col in range(6):
        cx.issue("mul", weight.cols(col), weight.cols(col), dt)
    zero = cx.binary("fill", weight, 0.)
    mobile = cx.binary("greater", diagonal, zero)
    cx.issue("greater", valid, weight, zero)
    cx.issue("mul", valid, valid, mobile)
    safe = cx.select(valid, weight, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue("mul", safe, safe, inverse)
    scale = cx.select(valid, safe, 0.)
    _math._release(cx, diagonal, weight, zero, mobile, safe)
    rhs = _math._scale(cx, dt, velocity)
    cx.issue("sub", rhs, fields["error"], rhs)
    cx.issue("mul", rhs, kp, rhs)
    damping = cx.binary("sub", fields["target_vel"], velocity)
    cx.issue("mul", damping, damping, kd)
    cx.issue("add", rhs, rhs, damping)
    cx.issue("mul", rhs, rhs, inverse)
    masked = cx.select(valid, rhs, 0.)
    _math._release(cx, inverse, damping, kp, kd, rhs)
    system = cx.temp(1, 36)
    for row in range(6):
        scaled = _math._scale(cx, scale.cols(row), response.cols(6 * row, 6))
        cx.issue("mul", system.cols(6 * row, 6), scaled, scale)
        cx.release(scaled)
        pivot = system.cols(7 * row)
        cx.issue("offset", pivot, pivot, 1.)
    lower, reciprocals = _math.emit_factor6(cx, system)
    cx.release(system)
    solution = _math.emit_solve6(cx, lower, reciprocals, masked)
    cx.issue("mul", fields["feedback"], solution, scale)
    _math._release(cx, scale, lower, reciprocals, solution, masked)


def emit(cx, model, constants):
    """Emit a joint solve followed by one generalized clip and an actual step."""
    _relative(cx)
    _feedback(cx)
    fields = cx.fields
    jac, raw, force = fields["jac"], fields["unlimited_force"], fields["qfrc_actuator"]
    products = cx.binary("mul_rows", jac, fields["feedback"])
    cx.issue("sum_cols", raw, products)
    cx.issue("abs", products, jac)
    cx.issue("mul_rows", products, products, fields["valid"])
    driven = cx.temp(*raw.shape)
    cx.issue("sum_cols", driven, products)
    cx.release(products)
    low = cx.binary("greater", fields["force_min"], raw)
    high = cx.binary("greater", raw, fields["force_max"])
    clipped = cx.select(low, fields["force_min"], raw)
    cx.issue("copy_if", clipped, fields["force_max"], high)
    cx.issue("fill", force, force, 0.)
    cx.issue("greater", driven, driven, force)
    cx.issue("copy_if", force, clipped, driven)
    _math._release(cx, low, high, clipped, driven)
    _matvec(cx, fields["mass_response"], force, fields["qacc"])
    cx.issue("mul_rows", fields["delta_qvel"], fields["qacc"], fields["timestep"])
    cx.issue("add", fields["qvel"], fields["initial_qvel"], fields["delta_qvel"])
    _twist(cx, jac, fields["qvel"], fields["end_velocity"])


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError("Expected a positive nv")
    cx = _conv.Context(G)
    layout = _shapes(nv)
    for name in BINDING.reads + BINDING.writes:
        shape = layout[name]
        if name == "response":
            tile = cx.temp(1, 36)
        elif len(shape) == 2:
            tile = cx.temp(*shape)
        elif name in _DOFS:
            tile = cx.temp(nv, 1)
        else:
            tile = cx.temp(1, shape[0] if shape else 1)
        cx.fields[name] = tile
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass_response, target_xpos, target_xquat,
               target_vel, kp, kd, timestep, force_min, force_max, enabled):
        inputs = (xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass_response, target_xpos, target_xquat,
                  target_vel, kp, kd, timestep, force_min, force_max, enabled)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass_response, target_xpos, target_xquat,
         target_vel, kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True):
    """Bind only raw state, broadcasting the same task parameters as the float32 reference."""
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype != np.float32 or mass.shape[1] != mass.shape[2]:
        raise ValueError("Expected float32 (nenv, nv, nv) mass_response")
    nenv, nv = mass.shape[:2]
    if (mass != mass.swapaxes(1, 2)).any():
        raise ValueError("Expected symmetric mass_response")
    inputs = (xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass, target_xpos, target_xquat,
              target_vel, kp, kd, timestep, force_min, force_max, enabled)
    shapes = _shapes(nv)
    arrays = {}
    for name, value in zip(BINDING.reads, inputs, strict=True):
        shape = shapes[name]
        array = np.asarray(value, bool if name == "enabled" else np.float32)
        if name in ("world_jac", "ref_jac", "initial_qvel") and array.shape != (nenv, *shape):
            raise ValueError(f"Incompatible {name} shape")
        arrays[name] = np.broadcast_to(array, (nenv, *shape))
    if (arrays["timestep"] <= 0).any() or (arrays["force_min"] > arrays["force_max"]).any():
        raise ValueError("Expected positive timestep and ordered force bounds")
    if (((arrays["kp"] < 0) | (arrays["kd"] < 0)) & arrays["enabled"]).any():
        raise ValueError("Expected nonnegative gains")
    for name in BINDING.writes:
        arrays[name] = np.empty((nenv, *shapes[name]), bool if name == "valid" else np.float32)
    return _Data(nenv, np.float32, **arrays)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.initial_qvel.shape[1]).simulate(data)
    return RelativeResult(*(getattr(result, name) for name in BINDING.writes))
