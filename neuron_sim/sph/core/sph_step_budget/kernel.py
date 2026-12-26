"""Standalone SPH stability reduction and full-interval substep planning."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    "sph_step_budget",
    ("smoothing_length", "sound_speed", "relative_speed", "acceleration", "kinematic_viscosity", "valid",
     "dt", "max_substeps"),
    ("acoustic_dt", "acceleration_dt", "viscous_dt", "dt_limit", "has_particles", "substeps", "substep_dt",
     "over_budget"),
)
_INTEGER = {"valid", "max_substeps", "has_particles", "substeps", "over_budget"}


def _exact(cx, value):
    return cx.binary("recip_exact", value)


def _candidate(cx, output, numerator, denominator, scale, root=False):
    disabled = cx.binary("le", denominator, 0.)
    unit = cx.binary("fill", denominator, 1.)
    cx.issue("copy_if", denominator, unit, disabled)
    cx.release(unit)
    ratio = emit_div(cx, numerator, denominator, seed=_exact, steps=0)
    cx.release(denominator)
    if root:
        finite = cx.binary("lt", ratio, float("inf"))
        zero = cx.binary("le", ratio, 0.)
        normal = cx.binary("sub", finite, zero)
        cx.release(finite)
        cx.release(zero)
        safe = cx.select(normal, ratio, 1.)
        inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary("rsqrt_exact", value), steps=0)
        cx.issue("mul", safe, safe, inverse)
        cx.issue("copy_if", ratio, safe, normal)
        cx.release(normal)
        cx.release(safe)
        cx.release(inverse)
    cx.issue("scale", output, ratio, scale)
    cx.issue("fill", ratio, ratio, float("inf"))
    cx.issue("copy_if", output, ratio, disabled)
    cx.release(ratio)
    cx.release(disabled)


def _allocate(cx):
    fields = cx.fields
    limit = fields["dt_limit"]
    requested = cx.select(fields["has_particles"], fields["dt"], 0.)
    bounded = cx.binary("lt", limit, float("inf"))
    inverse = emit_recip_or(cx, limit, bounded, 0., seed=_exact, steps=0)
    cx.release(bounded)
    quotient = cx.binary("mul", requested, inverse)
    cx.release(inverse)
    count = fields["substeps"]
    cx.issue("copy", count, quotient)
    rounded = cx.binary("copy", count)
    increment = cx.binary("greater", quotient, rounded)
    cx.release(quotient)
    cx.issue("add", rounded, rounded, increment)
    cx.release(increment)
    idle = cx.binary("le", requested, 0.)
    one = cx.binary("fill", rounded, 1.)
    zero = cx.binary("le", rounded, 0.)
    cx.issue("copy_if", rounded, one, zero)
    cx.release(one)
    cx.release(zero)
    duration = fields["substep_dt"]
    for attempt in range(2):
        inverse = emit_recip(cx, rounded, seed=_exact, steps=0)
        cx.issue("mul", duration, requested, inverse)
        cx.release(inverse)
        if not attempt:
            too_long = cx.binary("greater", duration, limit)
            cx.issue("add", rounded, rounded, too_long)
            cx.release(too_long)
    cx.issue("sub", rounded, rounded, idle)
    cx.release(idle)
    cx.issue("copy", count, rounded)
    cx.issue("greater", fields["over_budget"], rounded, fields["max_substeps"])
    cx.release(rounded)
    cx.release(requested)


def emit(cx, model, constants):
    fields = cx.fields
    valid = fields["valid"]
    length = cx.select(valid, fields["smoothing_length"], 1.)
    speed = cx.select(valid, fields["sound_speed"], 0.)
    relative = cx.select(valid, fields["relative_speed"], 0.)
    cx.issue("add", speed, speed, relative)
    cx.release(relative)
    _candidate(cx, fields["acoustic_dt"], length, speed, .25)
    acceleration = cx.select(valid, fields["acceleration"], 0.)
    _candidate(cx, fields["acceleration_dt"], length, acceleration, .25, root=True)
    viscosity = cx.select(valid, fields["kinematic_viscosity"], 0.)
    cx.issue("mul", length, length, length)
    _candidate(cx, fields["viscous_dt"], length, viscosity, .125)
    cx.release(length)

    limit = fields["dt_limit"]
    cx.issue("min_cols", limit, fields["acoustic_dt"])
    minimum = cx.temp(1, 1)
    for name in ("acceleration_dt", "viscous_dt"):
        cx.issue("min_cols", minimum, fields[name])
        smaller = cx.binary("greater", limit, minimum)
        cx.issue("copy_if", limit, minimum, smaller)
        cx.release(smaller)
    mask = cx.binary("copy", valid)
    cx.issue("sum_cols", minimum, mask)
    cx.issue("ge", fields["has_particles"], minimum, 1.)
    cx.release(mask)
    cx.release(minimum)
    _allocate(cx)


def build(m, G=1):
    """Specialize for m slots; a zero-width input uses one disabled lane."""
    if type(m) is not int or m < 0:
        raise ValueError("expected a nonnegative particle count")
    cx = conv.Context(G)
    particles = BINDING.reads[:6] + BINDING.writes[:3]
    for name in BINDING.reads + BINDING.writes:
        width = max(1, m) if name in particles else 1
        cx.fields[name] = cx.temp(1, width, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}")

    @nki.jit
    def kernel(smoothing_length, sound_speed, relative_speed, acceleration, kinematic_viscosity, valid,
               dt, max_substeps):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (smoothing_length, sound_speed, relative_speed, acceleration, kinematic_viscosity, valid,
                  dt, max_substeps)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(types)], types)


def _inputs(smoothing_length, sound_speed, relative_speed, acceleration, kinematic_viscosity, valid, dt, max_substeps):
    length = np.asarray(smoothing_length)
    mask = np.asarray(valid, bool)
    if length.ndim != 2 or length.dtype != np.float32 or mask.shape != length.shape:
        raise ValueError("expected float32 smoothing_length and matching valid (E,N)")
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)) or max_substeps < 0:
        raise ValueError("max_substeps must be a nonnegative integer")
    dt = np.broadcast_to(np.asarray(dt, np.float32), length.shape[:1])
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError("dt must be finite and nonnegative")
    budget = np.full(len(length), min(max_substeps, 2**31 - 1), np.int32)
    data = SimpleNamespace(nenv=len(length), dt=dt, max_substeps=budget)
    values = length, sound_speed, relative_speed, acceleration, kinematic_viscosity, mask
    for name, value in zip(BINDING.reads[:6], values, strict=True):
        array = np.broadcast_to(np.asarray(value, bool if name == "valid" else np.float32), length.shape)
        active = array[mask]
        if not np.all(np.isfinite(active) & (active >= 0)) or (name == "smoothing_length" and np.any(active == 0)):
            raise ValueError("invalid active particle input")
        setattr(data, name, array if length.shape[1] else np.zeros((len(length), 1), array.dtype))
    return data


def sph_step_budget(smoothing_length, sound_speed, relative_speed, acceleration, kinematic_viscosity, valid, dt,
                    max_substeps):
    """Run the standalone float32 kernel and restore logical shapes and dtypes."""
    data = _inputs(smoothing_length, sound_speed, relative_speed, acceleration, kinematic_viscosity, valid, dt,
                   max_substeps)
    particles = np.shape(smoothing_length)[1]
    leaf = build(particles)
    batches = [leaf.simulate_batch(*args) for args in leaf.batches(data)]
    result = {}
    for index, name in enumerate(leaf.writes):
        shape = (data.nenv, particles) if index < 3 else (data.nenv,)
        dtype = np.int64 if name == "substeps" else bool if name in _INTEGER else np.float32
        output = np.empty(shape, dtype)
        if batches:
            values = np.concatenate([batch[index] for batch in batches])[:data.nenv]
            output[:] = values[:, 0, 0, :particles] if index < 3 else values[:, 0, 0, 0]
        result[name] = output
    if np.any(result["substeps"] == np.iinfo(np.int32).max):
        raise OverflowError("substep count exceeds device int32 range")
    return result
