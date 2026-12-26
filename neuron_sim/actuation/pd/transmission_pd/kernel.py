"""Implicit transmission feedback and post-limit momentum solve."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "transmission_pd",
    ("inertia", "actuator_moment", "actuator_length", "actuator_velocity", "target_length", "target_velocity",
     "kp", "kd", "timestep", "force_min", "force_max", "enabled", "qfrc_applied"),
    ("unlimited_force", "actuator_force", "qfrc_actuator", "delta_qvel"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _matvec(cx, matrix, vector, dest, *, transpose=False):
    rows, cols = matrix.shape
    height, width = (cols, rows) if transpose else (rows, cols)
    product = cx.temp(height, width)
    row_stride, col_stride = (1, cols) if transpose else (cols, 1)
    left = _chol._pattern(cx, matrix, height, width, row_stride, col_stride)
    right = _chol._pattern(cx, vector, height, width, 0, cx.shapes[vector.slot][-1])
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, product, height, width, width, 1), left, right)
    cx.issue("sum_cols", dest, product)
    cx.release(product)


def _solve(cx, matrix, load, delta):
    cx.issue("add", delta, load, cx.fields["qfrc_applied"])
    cx.issue("mul_rows", delta, delta, cx.fields["timestep"])
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, delta)
    cx.release(inverse)
    cx.release(failed)


def _feedback(cx, matrix, load, delta):
    fields = cx.fields
    moment = fields["actuator_moment"]
    nu, nv = moment.shape
    raw, force = fields["unlimited_force"], fields["actuator_force"]
    dt, velocity = fields["timestep"], fields["actuator_velocity"]
    kp = cx.select(fields["enabled"], fields["kp"], 0.)
    kd = cx.select(fields["enabled"], fields["kd"], 0.)
    cx.issue("sub", raw, fields["target_length"], fields["actuator_length"])
    cx.issue("mul_rows", force, velocity, dt)
    cx.issue("sub", raw, raw, force)
    cx.issue("mul", raw, raw, kp)
    cx.issue("sub", force, fields["target_velocity"], velocity)
    cx.issue("mul", force, force, kd)
    cx.issue("add", raw, raw, force)
    damping = cx.binary("mul_rows", kp, dt)
    cx.issue("add", damping, damping, kd)
    cx.release(kp)
    cx.release(kd)

    cx.issue("mul_rows", force, damping, dt)
    weighted = cx.temp(nu, 1)
    for column in range(nv):
        cx.issue("mul", weighted, force, moment.cols(column))
        _matvec(cx, moment, weighted, matrix.cols(column), transpose=True)
    cx.release(weighted)
    cx.issue("add", matrix, fields["inertia"], matrix)
    _matvec(cx, moment, raw, load, transpose=True)
    _solve(cx, matrix, load, delta)
    _matvec(cx, moment, delta, force)
    cx.issue("mul", force, damping, force)
    cx.release(damping)
    cx.issue("sub", raw, raw, force)

    low, high = fields["force_min"], fields["force_max"]
    mask = cx.binary("greater", low, raw)
    clipped = cx.select(mask, low, raw)
    cx.issue("greater", mask, clipped, high)
    cx.issue("copy_if", clipped, high, mask)
    cx.release(mask)
    cx.issue("fill", force, force, 0.)
    cx.issue("copy_if", force, clipped, fields["enabled"])
    cx.release(clipped)
    _matvec(cx, moment, force, load, transpose=True)


def emit(cx, model, constants):
    inertia = cx.fields["inertia"]
    matrix = cx.temp(*inertia.shape)
    load, delta = cx.fields["qfrc_actuator"], cx.fields["delta_qvel"]
    if "actuator_moment" in cx.fields:
        _feedback(cx, matrix, load, delta)
    else:
        cx.issue("fill", load, load, 0.)
    cx.issue("copy", matrix, inertia)
    _solve(cx, matrix, load, delta)
    cx.release(matrix)


def build(m=None, G=1, *, nv=None, nu=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv, nu=m.nu))
    if type(nv) is not int or nv < 1 or type(nu) is not int or nu < 0:
        raise ValueError("expected positive nv and nonnegative nu")
    cx = _conv.Context(G)
    reads = BINDING.reads if nu else ("inertia", "timestep", "qfrc_applied")
    writes = BINDING.writes if nu else BINDING.writes[2:]
    sizes = {"inertia": (nv, nv), "actuator_moment": (nu, nv), "timestep": (1, 1),
             "qfrc_applied": (nv, 1), "qfrc_actuator": (nv, 1), "delta_qvel": (nv, 1)}
    for name in reads + writes:
        dtype = nl.int32 if name == "enabled" else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype=dtype)
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions["DMA"] = len(reads) + len(writes)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    @nki.jit
    def kernel(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
               kp, kd, timestep, force_min, force_max, enabled, qfrc_applied):
        return launch((inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
                       kp, kd, timestep, force_min, force_max, enabled, qfrc_applied))

    @nki.jit
    def passive(inertia, timestep, qfrc_applied):
        return launch((inertia, timestep, qfrc_applied))

    types = tuple(np.int32 if name == "enabled" else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if nu else passive, shapes[:len(reads)], types, reads, writes)


def bind(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
         kp, kd, timestep, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Broadcast frame inputs without precomputing any dynamics."""
    inertia = np.asarray(inertia, np.float32)
    moment = np.asarray(actuator_moment, np.float32)
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("expected symmetric inertia batch")
    if moment.ndim != 3 or moment.shape[::2] != inertia.shape[:2]:
        raise ValueError("expected (nenv, nu, nv) moment")
    nenv, nu, nv = moment.shape
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (nenv, 1))
    vectors = (actuator_length, actuator_velocity, target_length, target_velocity, kp, kd, force_min, force_max)
    length, velocity, goal, speed, kp, kd, low, high = (
        np.broadcast_to(np.asarray(value, np.float32), (nenv, nu)) for value in vectors)
    if (dt <= 0).any() or (kp < 0).any() or (kd < 0).any() or (low > high).any():
        raise ValueError("expected positive timestep, nonnegative gains and ordered limits")
    mask = np.broadcast_to(np.asarray(enabled, bool), (nenv, nu))
    load = np.broadcast_to(np.asarray(qfrc_applied, np.float32), (nenv, nv))
    return _Data(nenv, np.float32, inertia, moment, length, velocity, goal, speed, kp, kd, dt, low, high, mask,
                 load, np.empty_like(length), np.empty_like(length), np.empty_like(load), np.empty_like(load))


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], nu=data.actuator_moment.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
