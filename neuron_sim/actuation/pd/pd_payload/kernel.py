"""Runtime rigid-tool transport and coupled, force-limited implicit joint PD."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

_VECTORS = ("qpos", "qvel", "target_qpos", "target_qvel", "kp", "kd", "qfrc_bias", "qfrc_applied",
            "target_qacc", "force_min", "force_max")
_FLAGS = ("enabled", "passive", "feedforward")
BINDING = Binding(
    "pd_payload",
    ("inertia", "jac", "xmat", "gravity", "tools", "timestep", *_VECTORS, "tool_id", *_FLAGS),
    ("added_inertia", "qfrc_gravity", "feedforward_force", "unlimited_force", "qfrc_actuator", "qacc",
     "qpos_error", "qvel_error", "qacc_error"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
PayloadResult = namedtuple("PayloadResult", BINDING.writes)


def _expand(cx, source, rows, cols, row_stride=0, col_stride=1):
    result = cx.temp(rows, cols)
    pattern = _chol._pattern(cx, source, rows, cols, row_stride, col_stride)
    _chol._binary(cx, "copy_pattern", result.ref(), pattern, None)
    return result


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op == "copy_pattern":
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _tool(cx, table, ids):
    count, width = table.shape
    selected = cx.temp(1, width)
    cx.issue("fill", selected, selected, 0.)
    indices = _expand(cx, ids, 1, width, 0, 0)
    for index in range(count):
        mask = cx.binary("ge", indices, float(index))
        cx.issue("copy_if", selected, table.rows(index, 1), mask)
        cx.release(mask)
    cx.release(indices)
    mass = _expand(cx, selected.cols(0), 1, width, 0, 0)
    empty = cx.binary("le", mass, 0.)
    cx.issue("copy_if", selected, mass, empty)
    cx.release(mass)
    cx.release(empty)
    return selected


def _project(cx, left, right):
    size = left.shape[0]
    result = cx.temp(size, size)
    term = cx.temp(size, size)
    for axis in range(3):
        dst = result if axis == 0 else term
        _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, dst, size, size, size, 1),
                      _chol._pattern(cx, left.cols(axis), size, size, cx.shapes[left.slot][-1], 0),
                      _chol._pattern(cx, right.cols(axis), size, size, 0, cx.shapes[right.slot][-1]))
        if axis:
            cx.issue("add", result, result, term)
    cx.release(term)
    return result


def _transport(cx):
    fields = cx.fields
    jac, rotation = fields["jac"], fields["xmat"]
    size = jac.shape[0]
    tool = _tool(cx, fields["tools"], fields["tool_id"])
    offset = _math.emit_mat_vec(cx, rotation, tool.cols(1, 3))
    center = _expand(cx, offset, size, 3)
    cx.release(offset)
    angular = jac.cols(3, 3)
    linear = _math.emit_cross(cx, angular, center)
    cx.release(center)
    cx.issue("add", linear, jac.cols(0, 3), linear)
    mass = _expand(cx, tool.cols(0), size, 3, 0, 0)
    weighted = cx.binary("mul", mass, linear)
    cx.release(mass)
    gravity = cx.binary("mul_rows", weighted, fields["gravity"])
    cx.issue("sum_cols", fields["qfrc_gravity"], gravity)
    cx.release(gravity)
    projected = _project(cx, weighted, linear)
    cx.release(weighted)
    cx.release(linear)

    rotated = _math.emit_mat_mat(cx, rotation, tool.cols(4, 9))
    cx.release(tool)
    transpose = _math.emit_mat_t(cx, rotation)
    world = _math.emit_mat_mat(cx, rotated, transpose)
    cx.release(rotated)
    cx.release(transpose)
    matrices = _expand(cx, world, size, 9)
    cx.release(world)
    moment = _math.emit_mat_t_vec(cx, matrices, angular)
    cx.release(matrices)
    spin = _project(cx, moment, angular)
    cx.release(moment)
    cx.issue("add", projected, projected, spin)
    cx.release(spin)
    reverse = _expand(cx, projected, size, size, 1, size)
    cx.issue("add", projected, projected, reverse)
    cx.release(reverse)
    cx.issue("scale", fields["added_inertia"], projected, .5)
    cx.release(projected)


def _solve(cx, matrix, rhs):
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.release(failed)
    cx.release(matrix)


def emit(cx, model=None, constants=()):
    """Borrow resident inputs and outputs; lower with this module's execute_ops."""
    _transport(cx)
    fields = cx.fields
    added, weight, ff, raw, force, acc, pos_err, vel_err, acc_err = (fields[name] for name in BINDING.writes)
    size = added.shape[0]
    total = cx.binary("add", fields["inertia"], added)
    bias = cx.binary("sub", fields["qfrc_bias"], weight)
    load = cx.binary("sub", fields["qfrc_applied"], bias)
    active = cx.binary("greater", fields["enabled"], fields["passive"])
    use_ff = cx.binary("mul", active, fields["feedforward"])
    target = _expand(cx, fields["target_qacc"], size, size)
    cx.issue("mul", target, total, target)
    cx.issue("sum_cols", ff, target)
    cx.release(target)
    cx.issue("add", ff, ff, bias)
    cx.release(bias)
    cx.issue("fill", acc, acc, 0.)
    cx.issue("copy_if", acc, ff, use_ff)
    cx.issue("copy", ff, acc)
    cx.release(use_ff)

    dt = _expand(cx, fields["timestep"], size, 1)
    kp = cx.binary("mul", fields["kp"], active)
    kd = cx.binary("mul", fields["kd"], active)
    cx.issue("sub", pos_err, fields["target_qpos"], fields["qpos"])
    cx.issue("mul", acc, dt, fields["qvel"])
    cx.issue("sub", pos_err, pos_err, acc)
    cx.issue("mul", pos_err, pos_err, kp)
    cx.issue("sub", vel_err, fields["target_qvel"], fields["qvel"])
    cx.issue("mul", vel_err, vel_err, kd)
    cx.issue("add", raw, ff, pos_err)
    cx.issue("add", raw, raw, vel_err)
    diagonal = cx.binary("mul", dt, kp)
    cx.release(kp)
    cx.issue("add", diagonal, kd, diagonal)
    cx.release(kd)
    cx.issue("mul", diagonal, dt, diagonal)
    effective = cx.binary("copy", total)
    for axis in range(size):
        entry = effective.rows(axis, 1).cols(axis)
        cx.issue("add", entry, entry, diagonal.rows(axis, 1))
    cx.issue("add", acc, raw, load)
    _solve(cx, effective, acc)
    cx.issue("mul", acc, diagonal, acc)
    cx.release(diagonal)
    cx.issue("sub", raw, raw, acc)
    cx.issue("copy", force, raw)
    for limit, left, right in ((fields["force_min"], fields["force_min"], raw),
                               (fields["force_max"], raw, fields["force_max"])):
        hit = cx.binary("greater", left, right)
        cx.issue("copy_if", force, limit, hit)
        cx.release(hit)
    cx.issue("fill", acc, acc, 0.)
    cx.issue("copy_if", acc, force, active)
    cx.issue("copy", force, acc)
    cx.release(active)
    cx.issue("add", acc, force, load)
    cx.release(load)
    _solve(cx, total, acc)
    cx.issue("mul", vel_err, dt, acc)
    cx.issue("add", vel_err, fields["qvel"], vel_err)
    cx.issue("mul", pos_err, dt, vel_err)
    cx.release(dt)
    cx.issue("add", pos_err, fields["qpos"], pos_err)
    cx.issue("sub", pos_err, fields["target_qpos"], pos_err)
    cx.issue("sub", vel_err, fields["target_qvel"], vel_err)
    cx.issue("sub", acc_err, fields["target_qacc"], acc)


def build(m=None, G=1, *, nv=None, ntool=1):
    if m is not None:
        return m.cache((__name__, G, ntool), lambda: build(G=G, nv=m.nv, ntool=ntool))
    if type(nv) is not int or type(ntool) is not int or min(nv, ntool) < 1:
        raise ValueError("Expected positive nv and tool table capacity")
    cx = _conv.Context(G)
    sizes = dict(inertia=(nv, nv), added_inertia=(nv, nv), jac=(nv, 6), xmat=(1, 9), gravity=(1, 3),
                 tools=(ntool, 13), timestep=(1, 1), tool_id=(1, 1))
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*sizes.get(name, (nv, 1)))
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, jac, xmat, gravity, tools, timestep, qpos, qvel, target_qpos, target_qvel, kp, kd,
               qfrc_bias, qfrc_applied, target_qacc, force_min, force_max, tool_id, enabled, passive, feedforward):
        inputs = (inertia, jac, xmat, gravity, tools, timestep, qpos, qvel, target_qpos, target_qvel, kp, kd,
                  qfrc_bias, qfrc_applied, target_qacc, force_min, force_max, tool_id, enabled, passive, feedforward)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in ("tool_id", *_FLAGS) else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, *, jac, xmat, gravity,
         tool_id, body_mass, body_ipos, body_inertia, qfrc_bias=0, qfrc_applied=0, target_qacc=0,
         feedforward=False, force_min=-np.inf, force_max=np.inf, enabled=True, passive=False):
    """Pack bare state and the entire unselected runtime table, without evaluating dynamics."""
    inertia = np.asarray(inertia)
    if inertia.dtype != np.float32 or inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError("Expected float32 inertia (E,nv,nv)")
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError("Expected symmetric inertia")
    count, size = inertia.shape[:2]
    jac = np.asarray(jac, np.float32)
    if jac.shape != (count, size, 6):
        raise ValueError("Expected jac (E,nv,6)")
    mass, offset, central = (np.asarray(arg, np.float32) for arg in (body_mass, body_ipos, body_inertia))
    if mass.ndim != 1 or offset.shape != (mass.size, 3) or central.shape != (mass.size, 3, 3):
        raise ValueError("Expected matching tool tables")
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Expected finite nonnegative masses")
    ids = np.broadcast_to(np.asarray(tool_id), (count,))
    if ids.dtype.kind not in "iu" or (ids < -1).any() or (ids >= mass.size).any():
        raise ValueError("Expected tool indices or -1")
    table = np.concatenate((mass[:, None], offset, central.reshape(mass.size, 9)), axis=1)
    if not mass.size:
        table = np.zeros((1, 13), np.float32)
    tools = np.broadcast_to(table, (count, *table.shape))
    rotation = np.broadcast_to(np.asarray(xmat, np.float32), (count, 3, 3))
    gravity = np.broadcast_to(np.asarray(gravity, np.float32), (count, 3))
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (count, 1))
    values = (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_bias, qfrc_applied, target_qacc, force_min, force_max)
    vectors = [np.broadcast_to(np.asarray(value, np.float32), (count, size)) for value in values]
    if (dt <= 0).any() or (vectors[4] < 0).any() or (vectors[5] < 0).any() or (vectors[-2] > vectors[-1]).any():
        raise ValueError("Expected positive timesteps, nonnegative gains and ordered limits")
    flags = [np.broadcast_to(np.asarray(value, bool), (count, size)) for value in (enabled, passive, feedforward)]
    outputs = [np.empty_like(inertia)] + [np.empty_like(vectors[0]) for name in BINDING.writes[1:]]
    return _Data(count, np.float32, inertia, jac, rotation, gravity, tools, dt, *vectors, ids, *flags, *outputs)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], ntool=data.tools.shape[1]).simulate(data)
    return PayloadResult(*(getattr(result, name) for name in BINDING.writes))
