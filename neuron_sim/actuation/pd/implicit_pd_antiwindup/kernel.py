"""Coupled implicit PD with force-limited response and integral feedback."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "implicit_pd_antiwindup",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep",
     "integral", "ki", "integral_min", "integral_max", "backcalc", "conditional", "force_min", "force_max",
     "enabled", "reset"),
    ("unlimited_force", "actuator_force", "qacc", "saturated", "next_integral"),
)
_MASKS = ("conditional", "enabled", "reset", "saturated")
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _clip(cx, dst, value, low, high):
    mask = cx.binary("greater", low, value)
    if dst != value:
        cx.issue("copy", dst, value)
    cx.issue("copy_if", dst, low, mask)
    cx.issue("greater", mask, dst, high)
    cx.issue("copy_if", dst, high, mask)
    cx.release(mask)


def _solve(cx, inertia, rhs, diagonal=None):
    work = cx.binary("copy", inertia)
    if diagonal is not None:
        for axis in range(inertia.shape[0]):
            pivot = work.rows(axis, 1).cols(axis)
            cx.issue("add", pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, work)
    _chol.emit_solve(cx, work, inverse, rhs)
    for tile in (work, inverse, failed):
        cx.release(tile)


def emit(cx, model, constants):
    """Emit one frame for SPD inertia. Rebind next_integral to integral between frames."""
    (mass, pos, vel, goal, speed, kp, kd, load, dt, history, ki, low, high, backcalc, conditional,
     force_min, force_max, enabled, reset) = (cx.fields[name] for name in BINDING.reads)
    raw, force, acc, saturated, updated = (cx.fields[name] for name in BINDING.writes)
    zero = cx.temp(*pos.shape)
    cx.issue("fill", zero, zero, 0.)
    active = cx.binary("greater", ki, zero)
    advance = cx.select(enabled, active, 0.)
    cx.release(active)
    cx.issue("copy_if", advance, zero, reset)
    bias = cx.select(advance, history, 0.)
    _clip(cx, bias, bias, low, high)

    stiffness = cx.select(enabled, kp, 0.)
    damping = cx.select(enabled, kd, 0.)
    diagonal = cx.binary("mul_rows", stiffness, dt)
    cx.issue("add", diagonal, damping, diagonal)
    cx.issue("mul_rows", diagonal, diagonal, dt)
    cx.issue("sub", raw, goal, pos)
    cx.issue("mul_rows", force, vel, dt)
    cx.issue("sub", raw, raw, force)
    cx.issue("mul", raw, stiffness, raw)
    cx.issue("sub", force, speed, vel)
    cx.issue("mul", force, damping, force)
    cx.issue("add", raw, raw, force)
    cx.issue("add", raw, raw, bias)
    cx.release(stiffness)
    cx.release(damping)
    cx.issue("add", acc, raw, load)
    _solve(cx, mass, acc, diagonal)
    cx.issue("mul", acc, diagonal, acc)
    cx.issue("sub", raw, raw, acc)
    cx.release(diagonal)

    _clip(cx, updated, raw, force_min, force_max)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, updated, enabled)
    cx.issue("add", acc, force, load)
    _solve(cx, mass, acc)

    error = cx.binary("mul_rows", acc, dt)
    cx.issue("add", error, vel, error)
    cx.issue("mul_rows", error, error, dt)
    cx.issue("add", error, pos, error)
    cx.issue("sub", error, goal, error)
    residual = cx.binary("sub", force, raw)
    above = cx.binary("greater", zero, residual)
    below = cx.binary("greater", residual, zero)
    cx.issue("add", saturated, above, below)
    outward = cx.binary("greater", error, zero)
    cx.issue("mul", above, above, outward)
    cx.issue("greater", outward, zero, error)
    cx.issue("mul", below, below, outward)
    cx.issue("add", outward, above, below)
    cx.release(above)
    cx.release(below)
    cx.issue("mul", error, ki, error)
    cx.issue("copy", updated, error)
    cx.issue("copy_if", updated, zero, outward)
    cx.issue("copy_if", error, updated, conditional)
    cx.release(outward)
    cx.issue("mul", residual, backcalc, residual)
    cx.issue("add", error, error, residual)
    cx.issue("mul_rows", error, error, dt)
    cx.issue("add", bias, bias, error)
    _clip(cx, bias, bias, low, high)
    cx.issue("copy", updated, history)
    cx.issue("copy_if", updated, bias, advance)
    cx.issue("copy_if", updated, zero, reset)
    for tile in (zero, advance, bias, residual, error):
        cx.release(tile)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError("expected a positive integer nv")
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        rows = 1 if name == "timestep" else nv
        width = nv if name == "inertia" else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               integral, ki, integral_min, integral_max, backcalc, conditional, force_min, force_max, enabled, reset):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  integral, ki, integral_min, integral_max, backcalc, conditional, force_min, force_max, enabled, reset)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         integral, ki, integral_min, integral_max, *, backcalc=0, conditional=False,
         force_min=-np.inf, force_max=np.inf, enabled=True, reset=False):
    """Pack broadcast inputs only; pass the previous next_integral unchanged on subsequent launches."""
    values = locals()
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError("expected symmetric inertia batch")
    shape = mass.shape[:2]
    fields = [mass]
    for name in BINDING.reads[1:]:
        array = np.asarray(values[name], None if name in _MASKS else np.float32)
        if name in _MASKS and array.dtype != np.bool_:
            raise ValueError("expected boolean masks")
        if name in ("timestep", "reset") and array.ndim == 1:
            array = array[:, None]
        fields.append(np.broadcast_to(array, (shape[0], 1) if name == "timestep" else shape))
    outputs = [np.empty(shape, bool if name in _MASKS else np.float32) for name in BINDING.writes]
    return _Data(shape[0], np.float32, *fields, *outputs)
