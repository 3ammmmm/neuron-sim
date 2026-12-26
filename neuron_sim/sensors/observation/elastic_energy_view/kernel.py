"""Float32 spring and damper view over runtime-addressed scalar elements."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, DisableBit, JointType, make_data_class


class ElasticEnergyView(NamedTuple):
    extension: np.ndarray
    elastic_force: np.ndarray
    energy: np.ndarray
    dissipation_rate: np.ndarray
    dissipated: np.ndarray
    group_energy: np.ndarray
    group_dissipation_rate: np.ndarray
    group_dissipated: np.ndarray


BINDING = Binding('elastic_energy_view', (
    'positions', 'velocities', 'position_id', 'velocity_id', 'tendon', 'lower', 'upper',
    'stiffness', 'damping', 'side', 'group_ids', 'dt', 'history', 'reset'), ElasticEnergyView._fields)
_Frame = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = {'position_id', 'velocity_id', 'tendon', 'side', 'group_ids', 'reset'}


def _equal(cx, source, value):
    mask = cx.temp(*source.shape)
    cx.ops.append(('equal', mask.ref(), source.ref(), value))
    cx.instructions['Vector'] += 1
    return mask


def _gather(cx, indices, *banks):
    outputs = tuple(cx.temp(*indices.shape) for _ in banks)
    for values in outputs:
        cx.issue('fill', values, values, 0.)
    for index in range(banks[0].shape[1]):
        match = _equal(cx, indices, index)
        for bank, values in zip(banks, outputs, strict=True):
            cx.ops.append(('gather', values.ref(), bank.cols(index).ref(), match.ref()))
            cx.instructions['Vector'] += 1
        cx.release(match)
    return outputs


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name == 'equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif name == 'gather':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(3, dst.shape[3]),
                                        predicate=_conv._view(slots, right).view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx):
    """Read raw banks and element descriptors; reserve one group slot per element."""
    fields = cx.fields
    op = cx.binary
    length, lower = _gather(cx, fields['position_id'], fields['positions'], fields['lower'])
    speed, damping = _gather(cx, fields['velocity_id'], fields['velocities'], fields['damping'])
    upper = cx.select(fields['tendon'], fields['upper'], lower)
    extension = cx.temp(*length.shape)
    cx.issue('fill', extension, extension, 0.)
    for bound, allowed, high in ((upper, 'ge', True), (lower, 'le', False)):
        outside = op('greater', length, bound) if high else op('greater', bound, length)
        enabled = op(allowed, fields['side'], 0)
        cx.issue('mul', outside, outside, enabled)
        delta = op('sub', length, bound)
        cx.issue('copy_if', extension, delta, outside)
        for tile in (enabled, delta, outside):
            cx.release(tile)
    for tile in (length, lower, upper):
        cx.release(tile)

    stiffness = fields['stiffness']
    slack = _equal(cx, extension, 0.)
    zero = cx.temp(*extension.shape)
    cx.issue('fill', zero, zero, 0.)
    force = op('neg', stiffness)
    cx.issue('mul', force, force, extension)
    cx.issue('copy_if', force, zero, slack)
    cx.issue('copy_if', speed, zero, slack)
    cx.release(slack)
    for target, coefficient in ((force, stiffness), (speed, damping)):
        disabled = _equal(cx, coefficient, 0.)
        cx.issue('copy_if', target, zero, disabled)
        cx.release(disabled)
    energy = op('scale', stiffness, .5)
    cx.issue('mul', energy, energy, extension)
    cx.issue('mul', energy, energy, extension)
    rate = op('mul', damping, speed)
    cx.release(damping)
    cx.issue('mul', rate, rate, speed)
    cx.release(speed)
    previous = cx.select(fields['reset'], zero, fields['history'])
    cx.release(zero)
    loss = op('mul', rate, fields['dt'])
    cx.issue('add', loss, previous, loss)
    cx.release(previous)
    fields.update(extension=extension, elastic_force=force, energy=energy, dissipation_rate=rate, dissipated=loss)

    count = extension.shape[1]
    totals = [cx.temp(1, count) for _ in range(3)]
    for group in range(count):
        member = _equal(cx, fields['group_ids'], group)
        for source, total in zip((energy, rate, loss), totals, strict=True):
            terms = cx.select(member, source, 0.)
            cx.issue('sum_cols', total.cols(group), terms)
            cx.release(terms)
        cx.release(member)
    fields.update(group_energy=totals[0], group_dissipation_rate=totals[1], group_dissipated=totals[2])


def _joints(model):
    return np.flatnonzero((model.jnt_type == JointType.SLIDE) | (model.jnt_type == JointType.HINGE))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, G):
    count = len(_joints(model)) + model.ntendon
    if not count:
        raise ValueError('empty view has no physical batch')
    widths = dict(positions=model.nq + model.ntendon, velocities=model.nv + model.ntendon)
    widths.update(lower=widths['positions'], damping=widths['velocities'])
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1, widths.get(name, count), nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(positions, velocities, position_id, velocity_id, tendon, lower, upper, stiffness,
               damping, side, group_ids, dt, history, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (positions, velocities, position_id, velocity_id, tendon, lower, upper, stiffness,
                  damping, side, group_ids, dt, history, reset)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(inputs)], inputs)


def prepare(model, data, dt, *, side=0, group_ids=None, history=None, reset=None):
    """Pack raw joint/tendon banks and descriptors, without sampling any element."""
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    joints = _joints(model)
    positions, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    tendons = np.arange(model.ntendon)
    count = len(joints) + model.ntendon
    shape = (data.nenv, count)
    side = np.broadcast_to(side, (count,))
    if any(value not in (-1, 0, 1) for value in side):
        raise ValueError('invalid side')
    groups = np.zeros(count, np.int32) if group_ids is None else np.asarray(group_ids)
    unique = np.unique(groups)
    if groups.shape != (count,) or groups.dtype.kind not in 'iu' or not np.array_equal(unique, np.arange(unique.size)):
        raise ValueError('expected dense zero-based group IDs')
    step = np.broadcast_to(np.asarray(dt, np.float32), (data.nenv,))
    if not (np.isfinite(step) & (step >= 0)).all():
        raise ValueError('invalid dt')
    history = np.zeros(shape, np.float32) if history is None else np.asarray(history)
    if history.shape != shape or history.dtype != np.float32:
        raise ValueError('expected float32 element history')
    reset = np.zeros(data.nenv, bool) if reset is None else np.asarray(reset)
    if reset.shape != (data.nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected boolean reset vector')
    stiffness = np.concatenate((model.jnt_stiffness[joints], model.tendon_stiffness))
    damping = np.concatenate((model.dof_damping, model.tendon_damping))
    if model.opt.disableflags & DisableBit.SPRING:
        stiffness.fill(0)
    if model.opt.disableflags & DisableBit.DAMPER:
        damping.fill(0)
    descriptors = (
        np.concatenate((positions, model.nq + tendons)), np.concatenate((dofs, model.nv + tendons)),
        np.arange(count) >= len(joints), np.concatenate((model.qpos_spring, model.tendon_lengthspring[:, 0])),
        np.concatenate((np.zeros(len(joints)), model.tendon_lengthspring[:, 1])), stiffness, damping,
        side, groups, step[:, None], history, reset[:, None])
    fields = []
    for name, value in zip(BINDING.reads[2:], descriptors, strict=True):
        width = value.size if name in ('lower', 'damping') else count
        array = np.asarray(value, np.int32 if name in _INTEGER else np.float32)
        fields.append(np.broadcast_to(array, (data.nenv, width)))
    frame = _Frame(data.nenv, data.dtype, np.concatenate((data.qpos, data.ten_length), axis=1),
                   np.concatenate((data.qvel, data.ten_velocity), axis=1), *fields,
                   *(np.empty(shape, np.float32) for _ in BINDING.writes))
    return frame, unique.size


def unpack(frame, groups):
    return ElasticEnergyView(*(getattr(frame, name)[:, :groups] if name.startswith('group_') else getattr(frame, name)
                               for name in BINDING.writes))


def run(model, data, dt, **options):
    """Pass the previous result's dissipated array as history, in element order."""
    frame, groups = prepare(model, data, dt, **options)
    if groups and data.nenv:
        frame, _ = _conv.run_segment(model, frame, BINDING.segment)
    return unpack(frame, groups)
