"""Runtime scalar joint selection and two-sided limit observations."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, JointType, make_data_class


class JointMargins(NamedTuple):
    valid: np.ndarray
    margin: np.ndarray
    approach_speed: np.ndarray
    predicted_qpos: np.ndarray
    predicted_violation: np.ndarray


BINDING = Binding('view_joint_margins', ('qpos', 'qvel', 'horizon', 'joint_ids', 'jnt_qposadr', 'jnt_dofadr',
                                         'jnt_limited', 'lower', 'upper'), JointMargins._fields)
Inputs = make_data_class(BINDING.reads)


def _gather(cx, table, indices):
    result = cx.temp(*indices.shape, cx.dtypes[table.slot])
    cx.ops.append(('gather', result.ref(), table.ref(), indices.ref()))
    cx.instructions['GpSimd'] += cx.G
    return result


def emit(cx, qpos, qvel, horizon, joint_ids, qadr, dadr, limited, lower, upper):
    position_ids = _gather(cx, qadr, joint_ids)
    velocity_ids = _gather(cx, dadr, joint_ids)
    position = _gather(cx, qpos, position_ids)
    velocity = _gather(cx, qvel, velocity_ids)
    cx.release(position_ids)
    cx.release(velocity_ids)
    enabled = _gather(cx, limited, joint_ids)
    predicted = cx.binary('mul_rows', velocity, horizon)
    cx.issue('add', predicted, position, predicted)
    count = joint_ids.shape[0]
    valid = cx.temp(count, 2, nl.int32)
    margin = cx.temp(count, 2)
    speed = cx.temp(count, 2)
    violation = cx.temp(count, 2, nl.int32)
    cx.issue('fill', margin, margin, float('inf'))
    cx.issue('fill', speed, speed, 0.)
    negative = cx.binary('neg', velocity)
    for side, table in enumerate((lower, upper)):
        bound = _gather(cx, table, joint_ids)
        finite = cx.binary('mask_bits', bound, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        cx.issue('mul', valid.cols(side), finite, enabled)
        delta = cx.binary('sub', bound, position) if side else cx.binary('sub', position, bound)
        outside = cx.binary('greater', predicted, bound) if side else cx.binary('greater', bound, predicted)
        cx.issue('copy_if', margin.cols(side), delta, valid.cols(side))
        cx.issue('copy_if', speed.cols(side), velocity if side else negative, valid.cols(side))
        cx.issue('mul', violation.cols(side), outside, valid.cols(side))
        for tile in (bound, finite, delta, outside):
            cx.release(tile)
    for tile in (position, velocity, enabled, negative):
        cx.release(tile)
    return valid, margin, speed, predicted, violation


def _execute(slots, ops, group):
    for op, dst, left, right in ops:
        if op == 'gather':
            for lane in range(group):
                nisa.nc_n_gather(dst=_conv._view(slots, dst)[:, lane, :, 0],
                                 data=_conv._view(slots, left)[:, lane, :, 0],
                                 indices=_conv._view(slots, right)[:, lane, :, 0])
        else:
            _conv.execute_ops(slots, ((op, dst, left, right),))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.nq, m.nv, m.njnt, G))


def _build(nq, nv, count, group):
    cx = _conv.Context(group)
    widths = (nq, nv, 1, count, count, count, count, count, count)
    types = (nl.float32,) * 3 + (nl.uint32,) * 3 + (nl.int32, nl.float32, nl.float32)
    inputs = [cx.temp(width, 1, dtype) for width, dtype in zip(widths, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(qpos, qvel, horizon, joint_ids, qadr, dadr, limited, lower, upper):
        args = (qpos, qvel, horizon, joint_ids, qadr, dadr, limited, lower, upper)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        _execute(slots, ops, group)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    host_types = (np.float32,) * 3 + (np.uint32,) * 3 + (np.int32, np.float32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(inputs)], host_types)


def _ids(values, size):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise ValueError('expected a one-dimensional integer selection')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean IDs are not allowed')
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise IndexError('selection outside available IDs')
    return ids.astype(np.int64, copy=False)


def run(model, data, horizon, *, env_ids=None, joint_ids=None, kernel=None):
    """Run a compatible fixed-width build, tiling arbitrarily long selections."""
    horizon = np.asarray(horizon)
    if model.dtype != np.float32 or data.dtype != np.float32 or horizon.dtype != np.float32:
        raise ValueError('expected float32 model, state and horizon')
    if horizon.shape != (data.nenv,) or data.qpos.shape != (data.nenv, model.nq) or data.qvel.shape != (
            data.nenv, model.nv):
        raise ValueError('state or horizon dimensions do not match model')
    scalar = (model.jnt_type == JointType.HINGE) | (model.jnt_type == JointType.SLIDE)
    joints = np.flatnonzero(scalar) if joint_ids is None else _ids(joint_ids, model.njnt)
    if not scalar[joints].all():
        raise ValueError('expected hinge or slide joints')
    envs = np.arange(data.nenv) if env_ids is None else _ids(env_ids, data.nenv)
    duration = horizon[envs]
    if not np.isfinite(duration).all() or (duration.size and duration.min() < 0):
        raise ValueError('expected finite nonnegative horizons')
    lower, upper = model.jnt_range[joints[model.jnt_limited[joints].astype(bool)]].T
    if not (lower <= upper).all() or (lower == np.inf).any() or (upper == -np.inf).any():
        raise ValueError('invalid joint range')
    shape = (envs.size, joints.size)
    result = JointMargins(*(np.empty(shape if name == 'predicted_qpos' else (*shape, 2), dtype)
                            for name, dtype in zip(BINDING.writes, (bool, np.float32, np.float32, np.float32, bool),
                                                   strict=True)))
    if not envs.size or not joints.size:
        return result
    qpos, qvel = data.qpos[envs], data.qvel[envs]
    for state, addresses in ((qpos, model.jnt_qposadr), (qvel, model.jnt_dofadr)):
        if not np.isfinite(state).all() and not np.isfinite(state[:, addresses[joints]]).all():
            raise ValueError('selected joint state must be finite')
    if kernel is None:
        kernel = build(model)
    tables = (model.jnt_qposadr, model.jnt_dofadr, model.jnt_limited, *model.jnt_range.T)
    for start in range(0, joints.size, model.njnt):
        selected = joints[start:start + model.njnt]
        padded = np.full(model.njnt, selected[0], np.uint32)
        padded[:selected.size] = selected
        inputs = Inputs(envs.size, np.float32, qpos, qvel, duration,
                        *(np.broadcast_to(table, (envs.size, model.njnt)) for table in (padded, *tables)))
        for batch, args in enumerate(kernel.batches(inputs)):
            offset = batch * 128 * kernel.G
            rows = min(128 * kernel.G, envs.size - offset)
            for dest, raw in zip(result, kernel.simulate_batch(*args), strict=True):
                values = raw.reshape(-1, model.njnt, *dest.shape[2:])
                dest[offset:offset + rows, start:start + selected.size] = values[:rows, :selected.size]
    return result
