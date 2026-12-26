"""Standalone, unsaturated implicit PD for independent scalar DoFs."""

from itertools import zip_longest

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd",
    summary="Standalone unsaturated implicit PD step for independent scalar degrees of freedom.",
    reference=(),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="ports",
)

BINDING = Binding(
    "implicit_pd",
    ("inertia", "qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_applied", "timestep"),
    ("next_qpos", "next_qvel", "actuator_force"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _vector_seed(cx, denominator):
    """Avoid LUT rounding amplified by stiff end-state feedback."""
    return cx.binary("recip_exact", denominator)


def emit(cx, model, constants):
    """Share the implicit denominator; eliminate both end states from the force numerator."""
    mass, pos, vel, goal, speed, kp, kd, load, dt = (cx.fields[name] for name in BINDING.reads)
    next_pos, next_vel, force = (cx.fields[name] for name in BINDING.writes)
    drag = cx.binary("mul", dt, kp)
    cx.issue("add", drag, kd, drag)
    cx.issue("mul", drag, dt, drag)
    denominator = cx.binary("add", mass, drag)
    inverse = emit_recip(cx, denominator, seed=_vector_seed, steps=0)
    cx.release(denominator)

    error = cx.binary("sub", goal, pos)
    cx.issue("mul", next_vel, kp, error)
    cx.issue("mul", next_pos, kd, speed)
    cx.issue("add", next_vel, next_vel, next_pos)
    cx.issue("add", next_vel, next_vel, load)
    cx.issue("mul", next_vel, dt, next_vel)
    cx.issue("mul", next_pos, mass, vel)
    cx.issue("add", next_vel, next_pos, next_vel)
    cx.issue("mul", next_vel, next_vel, inverse)
    cx.issue("mul", next_pos, dt, next_vel)
    cx.issue("add", next_pos, pos, next_pos)

    cx.issue("mul", force, dt, vel)
    cx.issue("sub", error, error, force)
    cx.issue("mul", error, kp, error)
    cx.issue("sub", force, speed, vel)
    cx.issue("mul", force, kd, force)
    cx.issue("add", force, error, force)
    cx.release(error)
    cx.issue("mul", force, mass, force)
    cx.issue("mul", drag, drag, load)
    cx.issue("sub", force, force, drag)
    cx.release(drag)
    cx.issue("mul", force, force, inverse)
    cx.release(inverse)


def build(m=None, G=1) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(1, 1)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep)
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


def _pack(inputs):
    arrays = tuple(np.asarray(value, np.float32) for value in inputs)
    if (arrays[0] <= 0).any() or (arrays[8] <= 0).any():
        raise ValueError("inertia and timestep must be positive")
    if (arrays[5] < 0).any() or (arrays[6] < 0).any():
        raise ValueError("kp and kd must be nonnegative")
    axes = zip_longest(*(reversed(array.shape) for array in arrays), fillvalue=1)
    shape = tuple(next((dim for dim in axis if dim != 1), 1) for axis in axes)[::-1]
    fields = [np.broadcast_to(array, shape).reshape(-1) for array in arrays]
    outputs = [np.empty_like(fields[0]) for name in BINDING.writes]
    return _Data(fields[0].size, np.float32, *fields, *outputs), shape


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep):
    """Pack fresh runtime inputs for a previously built Kernel."""
    return _pack((inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep))[0]


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep):
    """Simulate one step, returning position, velocity and drive force in broadcast shape."""
    inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep)
    data, shape = _pack(inputs)
    result = build().simulate(data)
    return tuple(getattr(result, name).reshape(shape)[()] for name in BINDING.writes)
