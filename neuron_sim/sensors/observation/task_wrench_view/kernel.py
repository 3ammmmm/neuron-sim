"""Runtime task selection, point-load transport and virtual work on resident tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class


class TaskWrenchView(NamedTuple):
    valid: np.ndarray
    wrench_world: np.ndarray
    task_qfrc: np.ndarray
    qfrc: np.ndarray
    task_power: np.ndarray
    generalized_power: np.ndarray


BINDING = Binding("task_wrench_view", ("jacp", "jacr", "xpos", "qvel", "task_ids", "point", "wrench",
                                      "local", "xmat", "selected"), TaskWrenchView._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = ("task_ids", "local", "selected", "valid")


def _zero(cx, tile):
    cx.issue("fill", tile, tile, 0.)
    return tile


def _masked(cx, dest, source, mask):
    cx.ops.append(("masked_rows", dest.ref(), source.ref(), mask.ref()))
    cx.instructions["Vector"] += 1


def _gather(cx):
    fields = cx.fields
    ids = fields["task_ids"]
    slots = ids.shape[0]
    tables = [fields[name] for name in ("xpos", "xmat", "jacp", "jacr")]
    gathered = [_zero(cx, cx.temp(slots, table.shape[1])) for table in tables]
    valid = _zero(cx, cx.temp(slots, 1))
    for task in range(tables[0].shape[0]):
        match = cx.temp(slots, 1)
        cx.ops.append(("match", match.ref(), ids.ref(), task))
        cx.instructions["Vector"] += 1
        take = cx.select(fields["selected"], match, 0.)
        cx.issue("add", valid, valid, take)
        for dest, table in zip(gathered, tables, strict=True):
            _masked(cx, dest, table.rows(task, 1), take)
        _math._release(cx, match, take)
    cx.issue("copy", fields["valid"], valid)
    return valid, *gathered


def _transport(cx, valid, origin, rotation):
    fields = cx.fields
    world = fields["wrench_world"]
    force, moment = world.cols(0, 3), world.cols(3, 3)
    point = _zero(cx, cx.temp(*origin.shape))
    _masked(cx, point, fields["point"], valid)
    _masked(cx, _zero(cx, world), fields["wrench"], valid)
    offset = cx.binary("sub", point, origin)
    for dest, vector in ((offset, point), (force, force), (moment, moment)):
        rotated = _math.emit_mat_vec(cx, rotation, vector)
        _masked(cx, dest, rotated, fields["local"])
        cx.release(rotated)
    torque = _math.emit_cross(cx, offset, force)
    cx.issue("add", moment, moment, torque)
    _math._release(cx, point, offset, torque)
    return force, moment


def _sum_rows(cx, dest, source):
    cx.issue("copy", dest, source.rows(0, 1))
    for index in range(1, source.shape[0]):
        cx.issue("add", dest, dest, source.rows(index, 1))


def emit(cx, model=None, constants=()):
    """Emit both power paths independently, reducing slots only for generalized loads."""
    fields = cx.fields
    valid, origin, rotation, jacp, jacr = _gather(cx)
    force, moment = _transport(cx, valid, origin, rotation)
    _math._release(cx, origin, rotation)
    branch, total = fields["task_qfrc"], fields["qfrc"]
    slots, nv = branch.shape
    speed = _zero(cx, cx.temp(slots, nv))
    _masked(cx, speed, fields["qvel"], valid)
    linear = _zero(cx, cx.temp(slots, 3))
    angular = _zero(cx, cx.temp(slots, 3))
    term = cx.temp(slots, 3)
    for dof in range(nv):
        translation, rotation_axis = jacp.cols(3 * dof, 3), jacr.cols(3 * dof, 3)
        push = _math.emit_dot3(cx, translation, force)
        twist = _math.emit_dot3(cx, rotation_axis, moment)
        cx.issue("add", branch.cols(dof), push, twist)
        _math._release(cx, push, twist)
        for vector, velocity in ((translation, linear), (rotation_axis, angular)):
            cx.ops.append(("scale_rows", term.ref(), vector.ref(), speed.cols(dof).ref()))
            cx.instructions["Vector"] += 1
            cx.issue("add", velocity, velocity, term)
    _math._release(cx, term, speed, jacp, jacr)
    cx.issue("mul", linear, linear, force)
    cx.issue("mul", angular, angular, moment)
    cx.issue("add", linear, linear, angular)
    cx.issue("sum_cols", fields["task_power"], linear)
    _math._release(cx, linear, angular)
    _sum_rows(cx, total, branch)
    active = cx.temp(1, 1)
    _sum_rows(cx, active, valid)
    velocity = _zero(cx, cx.temp(1, nv))
    _masked(cx, velocity, fields["qvel"], active)
    cx.issue("mul", velocity, velocity, total)
    cx.issue("sum_cols", fields["generalized_power"], velocity)
    _math._release(cx, valid, active, velocity)


def execute_ops(tiles, ops):
    for op, dest, left, right in ops:
        target, source = _conv._view(tiles, dest), _conv._view(tiles, left)
        if op == "match":
            nisa.tensor_scalar(dst=target, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == "masked_rows":
            mask = _conv._view(tiles, right).view(nl.uint32)
            if source.shape[2] != target.shape[2]:
                source = source.broadcast(2, target.shape[2])
            nisa.tensor_copy_predicated(dst=target, src=source, predicate=mask.broadcast(3, target.shape[3]))
        elif op == "scale_rows":
            scale = _conv._view(tiles, right).broadcast(3, target.shape[3])
            nisa.tensor_tensor(dst=target, data1=source, data2=scale, op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, ((op, dest, left, right),))


def build(m=None, G=1, *, ntask=None, nslot=None, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G, ntask, nslot), lambda: build(
            G=G, nv=m.nv, ntask=m.ntask if ntask is None else ntask, nslot=m.nslot if nslot is None else nslot))
    if not all(type(size) is int and size > 0 for size in (ntask, nslot, nv)):
        raise ValueError("expected positive ntask, nslot and nv")
    cx = _conv.Context(G)
    jac, scalar = (ntask, 3 * nv), (nslot, 1)
    sizes = (jac, jac, (ntask, 3), (1, nv), scalar, (nslot, 3), (nslot, 6), scalar, (ntask, 9), scalar,
             scalar, (nslot, 6), (nslot, nv), (1, nv), scalar, (1, 1))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(sizes)

    @nki.jit
    def kernel(jacp, jacr, xpos, qvel, task_ids, point, wrench, local, xmat, selected):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((jacp, jacr, xpos, qvel, task_ids, point, wrench, local, xmat, selected)):
            nisa.dma_copy(dst=tiles[index], src=arg)
        execute_ops(tiles, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def bind(jacp, jacr, xpos, qvel, task_ids, point, wrench, *, local=False, xmat=None, env_ids=None):
    """Pack inputs only; wide IDs outside int32 use a nonmatching sentinel."""
    qvel, task_ids = np.asarray(qvel), np.asarray(task_ids)
    if qvel.ndim != 2 or qvel.dtype != np.float32:
        raise ValueError("expected float32 qvel (nenv, nv)")
    nenv, nv = qvel.shape
    if task_ids.ndim != 2 or task_ids.shape[0] != nenv or task_ids.dtype.kind not in "iu":
        raise ValueError("expected integer task_ids (nenv, nslot)")
    slots = task_ids.shape
    local = np.broadcast_to(local, slots)
    if local.dtype.kind != "b":
        raise TypeError("local must be boolean")
    selected = np.full(nenv, env_ids is None)
    if env_ids is not None:
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise TypeError("expected one-dimensional integer env_ids")
        if (ids < 0).any() or (ids >= nenv).any():
            raise IndexError("env_ids out of range")
        if np.unique(ids).size != ids.size:
            raise ValueError("duplicate env_ids")
        selected[ids.astype(np.int64)] = True
    if task_ids.dtype.itemsize > 4:
        limits = np.iinfo(np.int32)
        packed = np.full(slots, -1, np.int32)
        representable = (task_ids >= limits.min) & (task_ids <= limits.max)
        packed[representable] = task_ids[representable]
        task_ids = packed
    xpos = np.asarray(xpos, np.float32)
    if xpos.ndim != 3 or xpos.shape[::2] != (nenv, 3):
        raise ValueError("expected xpos (nenv, ntask, 3)")
    tasks = xpos.shape[:2]
    if xmat is None:
        if local.any() and (local & selected[:, None] & (task_ids >= 0) & (task_ids < tasks[1])).any():
            raise ValueError("local frames require xmat")
        xmat = np.zeros((*tasks, 3, 3), np.float32)
    jac = (*tasks, nv, 3)
    arrays = {}
    for name, value, shape in (("jacp", jacp, jac), ("jacr", jacr, jac), ("point", point, (*slots, 3)),
                               ("wrench", wrench, (*slots, 6)), ("xmat", xmat, (*tasks, 3, 3))):
        arrays[name] = np.asarray(value, np.float32)
        if arrays[name].shape != shape:
            raise ValueError(f"expected {name} shape {shape}")
    tails = (slots, (*slots, 6), (*slots, nv), qvel.shape, slots, (nenv,))
    for name, shape in zip(BINDING.writes, tails, strict=True):
        arrays[name] = np.empty(shape, bool if name == "valid" else np.float32)
    return _Data(nenv, np.float32, xpos=xpos, qvel=qvel, task_ids=task_ids, local=local,
                 selected=np.broadcast_to(selected[:, None], slots), **arrays)


def task_wrench_view(jacp, jacr, xpos, qvel, task_ids, point, wrench, *, local=False, xmat=None, env_ids=None):
    data = bind(jacp, jacr, xpos, qvel, task_ids, point, wrench, local=local, xmat=xmat, env_ids=env_ids)
    result = build(ntask=data.xpos.shape[1], nslot=data.task_ids.shape[1], nv=data.qvel.shape[1]).simulate(data)
    return TaskWrenchView(*(getattr(result, name) for name in BINDING.writes))
