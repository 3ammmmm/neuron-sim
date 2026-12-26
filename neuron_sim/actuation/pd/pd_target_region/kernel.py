"""Standalone implicit ellipsoid PD on environment-partitioned float32 tiles."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_target_region",
    ("xpos", "jacp", "qvel", "mass_response", "center", "rotation", "semiaxes", "kp", "kd", "timestep",
     "force_min", "force_max"),
    ("closest", "normal", "distance", "outside", "feedback", "unlimited_force", "qfrc_actuator", "qacc",
     "qvel", "velocity", "xpos"),
)
RegionResult = namedtuple("RegionResult", BINDING.writes)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)


def _shapes(nv):
    shapes = dict.fromkeys(_FIELDS, ())
    for name in ("xpos", "center", "semiaxes", "normal", "closest", "velocity"):
        shapes[name] = (3,)
    for name in ("qvel", "force_min", "force_max", "unlimited_force", "qfrc_actuator", "qacc"):
        shapes[name] = (nv,)
    shapes.update(rotation=(3, 3), jacp=(nv, 3), mass_response=(nv, nv))
    return shapes


def _inverse(cx, denominator):
    return emit_recip(cx, denominator, seed=lambda ctx, value: ctx.binary("recip_exact", value), steps=0)


def _norm2(cx, vector):
    squares = cx.binary("mul", vector, vector)
    total = cx.temp(vector.shape[0], 1)
    cx.issue("sum_cols", total, squares)
    cx.release(squares)
    return total


def _root(cx, squared):
    safe = cx.select(cx.binary("le", squared, 0.), cx.binary("fill", squared, 1.), squared)
    inverse = emit_rsqrt(cx, safe)
    return cx.binary("mul", squared, inverse), inverse


def _shifted_inverse(cx, squared, shift):
    denominator = cx.temp(1, 3)
    for axis in range(3):
        cx.issue("add", denominator.cols(axis), squared.cols(axis), shift)
    inverse = _inverse(cx, denominator)
    cx.release(denominator)
    return inverse


def _project(cx):
    fields = cx.fields
    position, center, rotation, axes = (fields[key] for key in ("xpos", "center", "rotation", "semiaxes"))
    local = _math.emit_mat_t_vec(cx, rotation, cx.binary("sub", position, center))
    one = cx.binary("fill", fields["outside"], 1.)
    radius2 = _norm2(cx, cx.binary("mul", local, _inverse(cx, axes)))
    outside = fields["outside"]
    cx.issue("greater", outside, radius2, one)
    squared = cx.binary("mul", axes, axes)
    product = cx.binary("mul", axes, local)
    upper, _ = _root(cx, _norm2(cx, product))
    lower = cx.binary("fill", upper, 0.)
    for _ in range(32):
        middle = cx.binary("add", lower, upper)
        cx.issue("scale", middle, middle, 0.5)
        inverse = _shifted_inverse(cx, squared, middle)
        cx.issue("mul", inverse, product, inverse)
        residual = _norm2(cx, inverse)
        beyond = cx.binary("greater", residual, one)
        within = cx.binary("le", residual, 1.)
        cx.issue("copy_if", lower, middle, beyond)
        cx.issue("copy_if", upper, middle, within)
        _math._release(cx, middle, inverse, residual, beyond, within)

    gradient = cx.binary("mul", local, _shifted_inverse(cx, squared, upper))
    length, inv_length = _root(cx, _norm2(cx, gradient))
    unit = _math._scale(cx, inv_length, gradient)
    normal = _math.emit_mat_vec(cx, rotation, unit)
    offset = _math.emit_mat_vec(cx, rotation, cx.binary("mul", squared, gradient))
    mask = _math._join(cx, outside, outside, outside)
    cx.issue("copy", fields["closest"], position)
    cx.issue("copy_if", fields["closest"], cx.binary("add", center, offset), mask)
    cx.issue("fill", fields["normal"], normal, 0.)
    cx.issue("copy_if", fields["normal"], normal, mask)
    cx.issue("fill", fields["distance"], upper, 0.)
    cx.issue("copy_if", fields["distance"], cx.binary("mul", upper, length), outside)


def _matvec(cx, matrix, vector):
    products = cx.binary("mul_rows", matrix, vector)
    column = cx.temp(matrix.shape[0], 1)
    cx.issue("sum_cols", column, products)
    cx.release(products)
    result = _math._join(cx, *(column.rows(row, 1) for row in range(matrix.shape[0])))
    cx.release(column)
    return result


def _respond(cx):
    fields = cx.fields
    jac, mass, initial = fields["jacp"], fields["mass_response"], fields["qvel"]
    dt, spring, damping = fields["timestep"], fields["kp"], fields["kd"]
    direction = _matvec(cx, jac, fields["normal"])
    speed, mobility = cx.temp(1, 1), cx.temp(1, 1)
    cx.issue("sum_cols", speed, cx.binary("mul", direction, initial))
    cx.issue("sum_cols", mobility, cx.binary("mul", direction, _matvec(cx, mass, direction)))
    bias = cx.binary("mul", spring, fields["distance"])
    response = cx.binary("mul", dt, mobility)
    outward = cx.binary("greater", speed, cx.binary("mul", response, bias))
    slope = cx.binary("add", cx.binary("mul", dt, spring), cx.select(outward, damping, 0.))
    numerator = cx.binary("add", bias, cx.binary("mul", slope, speed))
    denominator = cx.binary("offset", cx.binary("mul", response, slope), 1.)
    magnitude = cx.binary("mul", numerator, _inverse(cx, denominator))
    zero = cx.binary("fill", speed, 0.)
    active = cx.binary("mul", fields["outside"], cx.binary("greater", mobility, zero))
    cx.issue("mul", active, active, cx.binary("greater", magnitude, zero))
    feedback = fields["feedback"]
    cx.issue("fill", feedback, zero, 0.)
    cx.issue("copy_if", feedback, cx.binary("neg", magnitude), active)

    raw, submitted = fields["unlimited_force"], fields["qfrc_actuator"]
    cx.issue("copy", raw, _math._scale(cx, feedback, direction))
    lower, upper = fields["force_min"], fields["force_max"]
    clipped = cx.select(cx.binary("greater", lower, raw), lower, raw)
    cx.issue("copy_if", clipped, upper, cx.binary("greater", clipped, upper))
    nonzero = cx.binary("greater", cx.binary("abs", direction), cx.binary("fill", direction, 0.))
    enabled = _math._scale(cx, active, nonzero)
    cx.issue("fill", submitted, raw, 0.)
    cx.issue("copy_if", submitted, clipped, enabled)
    cx.issue("copy", fields["qacc"], _matvec(cx, mass, submitted))
    cx.issue("add", initial, initial, _math._scale(cx, dt, fields["qacc"]))
    velocity = fields["velocity"]
    for row in range(jac.shape[0]):
        term = _math._scale(cx, initial.cols(row), jac.rows(row, 1))
        if row == 0:
            cx.issue("copy", velocity, term)
        else:
            cx.issue("add", velocity, velocity, term)
        cx.release(term)
    cx.issue("add", fields["xpos"], fields["xpos"], _math._scale(cx, dt, velocity))


def emit(cx, model, constants):
    resident = set(range(len(cx.shapes))) - cx.free
    for stage in (_project, _respond):
        stage(cx)
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][-2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if nv is None or nv < 1:
        raise ValueError("Expected positive nv")
    cx = _conv.Context(G)
    for name, shape in _shapes(nv).items():
        if name == "rotation":
            shape = (9,)
        cx.fields[name] = cx.temp(*((1,) * (2 - len(shape)) + shape))
    emit(cx, m, ())
    ops, shapes = tuple(cx.ops), tuple(cx.shapes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, jacp, qvel, mass_response, center, rotation, semiaxes, kp, kd, timestep, force_min, force_max):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (xpos, jacp, qvel, mass_response, center, rotation, semiaxes, kp, kd, timestep, force_min, force_max)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(xpos, jacp, qvel, mass_response, center, rotation, semiaxes, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf):
    mass = np.asarray(mass_response, np.float32)
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("Expected a square inverse mass batch")
    nenv, nv = mass.shape[:2]
    shapes = _shapes(nv)
    inputs = (xpos, jacp, qvel, mass, center, rotation, semiaxes, kp, kd, timestep, force_min, force_max)
    fields = {name: np.broadcast_to(np.asarray(value, np.float32), (nenv, *shapes[name]))
              for name, value in zip(BINDING.reads, inputs, strict=True)}
    axes = fields["semiaxes"]
    if not ((axes > 0) & (axes < np.inf)).all():
        raise ValueError("Expected finite positive semiaxes")
    if not ((fields["kp"] >= 0).all() and (fields["kd"] >= 0).all() and (fields["timestep"] > 0).all()
            and (fields["force_min"] <= fields["force_max"]).all()):
        raise ValueError("Expected nonnegative gains, positive timestep and ordered limits")
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *shapes[name]), bool if name == "outside" else np.float32)
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1]).simulate(data)
    return RegionResult(*(getattr(result, name) for name in BINDING.writes))
