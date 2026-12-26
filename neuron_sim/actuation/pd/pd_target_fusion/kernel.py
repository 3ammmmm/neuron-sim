"""Standalone implicit Cartesian PD with a runtime bank of observations."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "pd_target_fusion",
    ("xpos", "jacp", "qvel", "mass_response", "target_xpos", "target_vel", "kp", "kd", "timestep",
     "confidence", "force_min", "force_max", "enabled"),
    ("unlimited_feedback", "unlimited_force", "qfrc_actuator", "qacc", "qvel", "velocity", "end_error", "feedback"),
)
FusionResult = namedtuple("FusionResult", BINDING.writes)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _repeat(cx, row, count):
    result = cx.temp(count, row.shape[1])
    for index in range(count):
        cx.issue("copy", result.rows(index, 1), row)
    return result


def _sum(cx, rows):
    result = cx.binary("copy", rows.rows(0, 1))
    for index in range(1, rows.shape[0]):
        cx.issue("add", result, result, rows.rows(index, 1))
    return result


def _scale(cx, scalar, rows):
    result = cx.temp(*rows.shape)
    for col in range(rows.shape[1]):
        cx.issue("mul", result.cols(col), scalar, rows.cols(col))
    return result


def _mass_product(cx, mass, vector):
    result = cx.binary("mul_rows", mass.cols(0), vector.rows(0, 1))
    for index in range(1, mass.shape[1]):
        term = cx.binary("mul_rows", mass.cols(index), vector.rows(index, 1))
        cx.issue("add", result, result, term)
        cx.release(term)
    return result


def _project(cx, jacp, vector):
    terms = _scale(cx, vector, jacp)
    result = _sum(cx, terms)
    cx.release(terms)
    return result


def _mobility(cx, jacp, mass):
    matrix = cx.temp(1, 9)
    for axis in range(3):
        column = _mass_product(cx, mass, jacp.cols(axis))
        row = _project(cx, jacp, column)
        cx.issue("copy", matrix.cols(3 * axis, 3), row)
        _release(cx, column, row)
    return matrix


def _weights(cx, mobility, confidence, enabled):
    mask = cx.binary("copy", enabled)
    mobile = cx.temp(1, 9)
    zero = cx.binary("fill", mobility.cols(0), 0.)
    axes = [cx.binary("greater", mobility.cols(4 * axis), zero) for axis in range(3)]
    for row in range(3):
        for col in range(3):
            cx.issue("mul", mobile.cols(3 * row + col), axes[row], axes[col])
    weight = cx.binary("mul_rows", confidence, mobile)
    for col in range(9):
        cx.issue("mul", weight.cols(col), weight.cols(col), mask)
    _release(cx, mask, mobile, zero, *axes)
    return weight


def _feedback(cx, weight, error, horizon, velocity, end_error=None):
    speed = _repeat(cx, velocity, weight.shape[0])
    drift = _scale(cx, horizon, speed)
    cx.issue("sub", drift, error, drift)
    if end_error is not None:
        cx.issue("copy", end_error, drift)
    cx.issue("sub", speed, cx.fields["target_vel"], speed)
    drive = _scale(cx, cx.fields["kp"], drift)
    damping = _scale(cx, cx.fields["kd"], speed)
    cx.issue("add", drive, drive, damping)
    _release(cx, drift, speed, damping)
    result = _math.emit_mat_vec(cx, weight, drive)
    cx.release(drive)
    return result


def _vector_seed(cx, value):
    return cx.binary("recip_exact", value)


def _solve(cx, matrix, rhs):
    """Eliminate a nonsymmetric 3x3 system in place with per-environment partial pivoting."""
    rows = [[matrix.cols(3 * row + col) for col in range(3)] + [rhs.cols(row)] for row in range(3)]
    for axis, pivot in enumerate(rows):
        for other in rows[axis + 1:]:
            current = cx.binary("abs", pivot[axis])
            candidate = cx.binary("abs", other[axis])
            swap = cx.binary("greater", candidate, current)
            for col in range(axis, 4):
                cx.issue("copy", current, pivot[col])
                cx.issue("copy_if", pivot[col], other[col], swap)
                cx.issue("copy_if", other[col], current, swap)
            _release(cx, current, candidate, swap)
        inverse = emit_recip(cx, pivot[axis], seed=_vector_seed, steps=0)
        for col in range(axis + 1, 4):
            cx.issue("mul", pivot[col], pivot[col], inverse)
        cx.release(inverse)
        for other in rows[axis + 1:]:
            for col in range(axis + 1, 4):
                term = cx.binary("mul", other[axis], pivot[col])
                cx.issue("sub", other[col], other[col], term)
                cx.release(term)
    for axis in (1, 0):
        for col in range(axis + 1, 3):
            term = cx.binary("mul", rows[axis][col], rhs.cols(col))
            cx.issue("sub", rhs.cols(axis), rhs.cols(axis), term)
            cx.release(term)


def _submit(cx, mass, jacp, slope, total):
    fields = cx.fields
    raw, force = fields["unlimited_force"], fields["qfrc_actuator"]
    active = cx.temp(*raw.shape)
    zero = cx.binary("fill", active, 0.)
    for index in range(mass.shape[0]):
        cx.issue("copy", active.rows(index, 1), mass.rows(index, 1).cols(index))
    cx.issue("greater", active, active, zero)
    response = cx.temp(*jacp.shape)
    for axis in range(3):
        column = _repeat(cx, slope.cols(3 * axis, 3), mass.shape[0])
        value = _math.emit_dot3(cx, jacp, column)
        cx.issue("abs", response.cols(axis), value)
        _release(cx, column, value)
    norm = cx.temp(*raw.shape)
    cx.issue("sum_cols", norm, response)
    cx.issue("greater", norm, norm, zero)
    cx.issue("mul", active, active, norm)
    _release(cx, response, norm, zero)
    expanded = _repeat(cx, total, mass.shape[0])
    projected = _math.emit_dot3(cx, jacp, expanded)
    cx.issue("copy", raw, projected)
    _release(cx, expanded, projected)
    cx.issue("copy", force, raw)
    for bound in ("force_min", "force_max"):
        limit = fields[bound]
        operands = (limit, force) if bound == "force_min" else (force, limit)
        outside = cx.binary("greater", *operands)
        cx.issue("copy_if", force, limit, outside)
        cx.release(outside)
    inactive = cx.binary("le", active, 0.)
    zero = cx.binary("fill", force, 0.)
    cx.issue("copy_if", force, zero, inactive)
    _release(cx, active, inactive, zero)


def emit(cx, model, constants):
    """Consume resident fields; qvel is overwritten only after the single force submission."""
    fields = cx.fields
    jacp, mass, dt = fields["jacp"], fields["mass_response"], fields["timestep"]
    count = fields["kp"].shape[0]
    mobility = _mobility(cx, jacp, mass)
    weight = _weights(cx, mobility, fields["confidence"], fields["enabled"])
    horizon = _repeat(cx, dt, count)
    gain = cx.binary("mul", horizon, fields["kp"])
    cx.issue("add", gain, gain, fields["kd"])
    slopes = _scale(cx, gain, weight)
    slope = _sum(cx, slopes)
    _release(cx, gain, slopes)
    advance = _scale(cx, dt, mobility)
    cx.release(mobility)
    system = _math.emit_mat_mat(cx, advance, slope)
    for axis in range(3):
        diagonal = system.cols(4 * axis)
        cx.issue("offset", diagonal, diagonal, 1.)
    error = _repeat(cx, fields["xpos"], count)
    cx.issue("sub", error, fields["target_xpos"], error)
    initial = _project(cx, jacp, fields["qvel"])
    start = _feedback(cx, weight, error, horizon, initial)
    drive = _sum(cx, start)
    delta = _math.emit_mat_vec(cx, advance, drive)
    _release(cx, advance, start, drive)
    _solve(cx, system, delta)
    cx.issue("add", delta, initial, delta)
    _release(cx, system, initial)
    predicted = _feedback(cx, weight, error, horizon, delta)
    cx.issue("copy", fields["unlimited_feedback"], predicted)
    total = _sum(cx, predicted)
    _release(cx, predicted, delta)
    _submit(cx, mass, jacp, slope, total)
    _release(cx, total, slope)
    acceleration = _mass_product(cx, mass, fields["qfrc_actuator"])
    cx.issue("copy", fields["qacc"], acceleration)
    cx.issue("mul_rows", acceleration, acceleration, dt)
    cx.issue("add", fields["qvel"], fields["qvel"], acceleration)
    cx.release(acceleration)
    velocity = _project(cx, jacp, fields["qvel"])
    cx.issue("copy", fields["velocity"], velocity)
    actual = _feedback(cx, weight, error, horizon, velocity, fields["end_error"])
    cx.issue("copy", fields["feedback"], actual)
    _release(cx, velocity, actual, error, weight, horizon)


def _layout(nv, count):
    return dict(xpos=(1, 3), jacp=(nv, 3), qvel=(nv, 1), mass_response=(nv, nv),
                target_xpos=(count, 3), target_vel=(count, 3), kp=(count, 1), kd=(count, 1),
                timestep=(1, 1), confidence=(count, 9), force_min=(nv, 1), force_max=(nv, 1), enabled=(count, 1),
                unlimited_feedback=(count, 3), unlimited_force=(nv, 1), qfrc_actuator=(nv, 1), qacc=(nv, 1),
                velocity=(1, 3), end_error=(count, 3), feedback=(count, 3))


def build(m=None, G=1, *, nv=None, nsource=None) -> _conv.Kernel:
    if m is not None:
        nv = m.nv if nv is None else nv
        nsource = m.nsource if nsource is None else nsource
        return m.cache((__name__, G, nv, nsource), lambda: build(G=G, nv=nv, nsource=nsource))
    if not nv or not nsource or min(nv, nsource) < 1:
        raise ValueError("Expected positive nv and nsource")
    cx = _conv.Context(G)
    for name, shape in _layout(nv, nsource).items():
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if name == "enabled" else nl.float32)
    emit(cx, m, ())
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
               force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
                  force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name == "enabled" else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)


def bind(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Pack float32 inputs; mass and confidence must be symmetric positive semidefinite."""
    mass = np.asarray(mass_response)
    target = np.asarray(target_xpos, np.float32)
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or mass.dtype != np.float32:
        raise ValueError("Expected float32 mass_response (nenv, nv, nv)")
    nenv, nv = mass.shape[:2]
    if target.ndim != 3 or target.shape[::2] != (nenv, 3) or not target.shape[1] or not nv:
        raise ValueError("Expected nonempty source and DoF axes")
    if np.shape(jacp) != (nenv, nv, 3) or np.shape(qvel) != (nenv, nv):
        raise ValueError("Incompatible jacp or qvel shape")
    sources = target.shape[:2]
    values = (xpos, jacp, qvel, mass, target, target_vel, kp, kd, timestep, confidence, force_min, force_max)
    shapes = ((nenv, 3), (nenv, nv, 3), (nenv, nv), mass.shape, target.shape, target.shape, sources, sources,
              (nenv,), (*sources, 3, 3), (nenv, nv), (nenv, nv))
    arrays = [np.broadcast_to(np.asarray(value, np.float32), shape)
              for value, shape in zip(values, shapes, strict=True)]
    mask = np.broadcast_to(enabled, sources)
    if not all(np.isfinite(value).all() for value in arrays[:10]) or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected finite inputs and binary mask")
    if (arrays[6] < 0).any() or (arrays[7] < 0).any() or (arrays[8] <= 0).any():
        raise ValueError("Expected nonnegative gains and positive timestep")
    lower, upper = arrays[-2:]
    if not ((lower <= upper) & (lower < np.inf) & (upper > -np.inf)).all():
        raise ValueError("Invalid force bounds")
    for matrix in (mass, arrays[9]):
        if not np.array_equal(matrix, matrix.swapaxes(-1, -2)):
            raise ValueError("Expected symmetric matrices")
    return _Data(nenv, np.float32, *arrays, mask.astype(np.int32), np.empty_like(target),
                 *(np.empty_like(arrays[2]) for _ in range(3)), np.empty_like(arrays[0]),
                 np.empty_like(target), np.empty_like(target))


def step(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> FusionResult:
    data = bind(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep, confidence,
                force_min, force_max, enabled)
    result = build(nv=data.qvel.shape[1], nsource=data.kp.shape[1]).simulate(data)
    return FusionResult(*(getattr(result, name) for name in BINDING.writes))
