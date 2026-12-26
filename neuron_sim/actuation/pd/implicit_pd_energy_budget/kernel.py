"""Coupled implicit PD with runtime group allocation and end-velocity settlement."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.pd.implicit_pd import _vector_seed
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'implicit_pd_energy_budget',
    ('inertia', 'actuator_moment', 'actuator_length', 'qvel', 'target_length', 'target_velocity',
     'kp', 'kd', 'timestep', 'group_slots', 'energy', 'capacity', 'regen_limit', 'enabled', 'qfrc_applied'),
    ('unlimited_force', 'predicted_qvel', 'predicted_work', 'demand', 'scale', 'actuator_force',
     'qfrc_actuator', 'qvel', 'actual_work', 'spent', 'recovered', 'dissipated', 'energy'),
)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)
EnergyResult = namedtuple('EnergyResult', BINDING.writes)


def _shapes(nv, nu, ngroup, nslot):
    shapes = dict.fromkeys(_FIELDS, (nu, 1))
    shapes.update(inertia=(nv, nv), actuator_moment=(nu, nv), timestep=(1, 1), group_slots=(ngroup, nslot))
    for name in ('qvel', 'predicted_qvel', 'qfrc_applied', 'qfrc_actuator'):
        shapes[name] = (nv, 1)
    for name in ('energy', 'capacity', 'regen_limit', 'demand', 'scale', 'spent', 'recovered', 'dissipated'):
        shapes[name] = (ngroup, 1)
    return shapes


def _matvec(cx, matrix, vector, transpose=False, dst=None):
    rows, width = matrix.shape
    pitch = cx.shapes[matrix.slot][-1]
    strides = (1, pitch) if transpose else (pitch, 1)
    if transpose:
        rows, width = width, rows
    product = cx.temp(rows, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, product, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, *strides),
                  _chol._pattern(cx, vector, rows, width, 0, cx.shapes[vector.slot][-1]))
    if dst is None:
        dst = cx.temp(rows, 1)
    cx.issue('sum_cols', dst, product)
    cx.release(product)
    return dst


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('min', 'max'):
            func = nl.minimum if op == 'min' else nl.maximum
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _membership(cx, slots, enabled):
    groups, width = slots.shape
    drives = enabled.shape[0]
    membership = cx.temp(groups, drives)
    match = cx.temp(groups, width)
    for drive in range(drives):
        _chol._binary(cx, 'equal', match.ref(), slots.ref(), drive)
        cx.issue('sum_cols', membership.cols(drive), match)
    cx.release(match)
    ones = cx.binary('fill', membership.cols(0), 1.)
    listed = _matvec(cx, membership, ones, True)
    cx.release(ones)
    active = cx.select(enabled, listed, 0.)
    cx.release(listed)
    return membership, active


def _feedback(cx, moment, mass, dt, active):
    fields = cx.fields
    kp = cx.binary('mul', fields['kp'], active)
    kd = cx.binary('mul', fields['kd'], active)
    speed = _matvec(cx, moment, fields['qvel'])
    error = cx.binary('sub', fields['target_length'], fields['actuator_length'])
    advance = cx.binary('mul_rows', speed, dt)
    cx.issue('sub', error, error, advance)
    cx.release(advance)
    cx.issue('sub', speed, fields['target_velocity'], speed)
    cx.issue('mul', speed, speed, kd)
    free = fields['unlimited_force']
    cx.issue('mul', free, kp, error)
    cx.issue('add', free, free, speed)
    cx.release(error)
    cx.release(speed)
    drag = cx.binary('mul_rows', kp, dt)
    cx.issue('add', drag, drag, kd)
    cx.release(kp)
    cx.release(kd)
    weight = cx.binary('mul_rows', drag, dt)
    effective = cx.temp(*mass.shape)
    for column in range(mass.shape[0]):
        weighted = cx.binary('mul', moment.cols(column), weight)
        _matvec(cx, moment, weighted, True, effective.cols(column))
        cx.release(weighted)
    cx.release(weight)
    cx.issue('add', effective, effective, mass)
    inverse, failed = _chol.emit_factor(cx, effective)
    cx.release(failed)
    delta = _matvec(cx, moment, free, True)
    cx.issue('add', delta, delta, fields['qfrc_applied'])
    cx.issue('mul_rows', delta, delta, dt)
    _chol.emit_solve(cx, effective, inverse, delta)
    cx.release(effective)
    cx.release(inverse)
    change = _matvec(cx, moment, delta)
    cx.release(delta)
    cx.issue('mul', change, change, drag)
    cx.issue('sub', free, free, change)
    cx.release(change)
    cx.release(drag)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    mass, moment, _, velocity, _, _, _, _, dt, slots, energy, capacity, limit, enabled, applied = (
        fields[name] for name in BINDING.reads)
    raw, predicted, work, demand, scale, force, load, _, actual, spent, recovered, dissipated, _ = (
        fields[name] for name in BINDING.writes)
    membership, active = _membership(cx, slots, enabled)
    _feedback(cx, moment, mass, dt, active)
    cx.release(active)
    lower = cx.binary('copy', mass)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.release(failed)

    def response(drive, end, signed):
        _matvec(cx, moment, drive, True, load)
        delta = cx.binary('add', load, applied)
        cx.issue('mul_rows', delta, delta, dt)
        _chol.emit_solve(cx, lower, inverse, delta)
        cx.issue('add', end, velocity, delta)
        cx.release(delta)
        _matvec(cx, moment, end, dst=signed)
        impulse = cx.binary('mul_rows', drive, dt)
        cx.issue('mul', signed, impulse, signed)
        cx.release(impulse)

    response(raw, predicted, work)
    zero = cx.binary('fill', work, 0.)
    positive = cx.binary('greater', work, zero)
    need = cx.select(positive, work, 0.)
    _matvec(cx, membership, need, dst=demand)
    cx.release(need)
    limited = cx.binary('greater', demand, energy)
    safe = cx.select(limited, demand, 1.)
    ratio = emit_div(cx, energy, safe, seed=_vector_seed, steps=0)
    cx.release(safe)
    cx.issue('fill', scale, scale, 1.)
    cx.issue('copy_if', scale, ratio, limited)
    cx.release(ratio)
    cx.release(limited)
    factor = _matvec(cx, membership, scale, True)
    cx.issue('mul', factor, factor, raw)
    cx.issue('copy', force, raw)
    cx.issue('copy_if', force, factor, positive)
    cx.release(factor)
    cx.release(positive)
    response(force, velocity, actual)
    cx.release(lower)
    cx.release(inverse)
    debit = cx.temp(*actual.shape)
    _chol._binary(cx, 'max', debit.ref(), actual.ref(), zero.ref())
    _matvec(cx, membership, debit, dst=spent)
    cx.issue('sub', debit, zero, actual)
    _chol._binary(cx, 'max', debit.ref(), debit.ref(), zero.ref())
    _matvec(cx, membership, debit, dst=dissipated)
    cx.release(membership)
    cx.release(debit)
    cx.release(zero)
    cx.issue('sub', energy, energy, spent)
    cx.issue('fill', recovered, recovered, 0.)
    _chol._binary(cx, 'max', energy.ref(), energy.ref(), recovered.ref())
    cx.issue('sub', recovered, capacity, energy)
    _chol._binary(cx, 'min', recovered.ref(), recovered.ref(), limit.ref())
    _chol._binary(cx, 'min', recovered.ref(), recovered.ref(), dissipated.ref())
    cx.issue('sub', dissipated, dissipated, recovered)
    cx.issue('add', energy, energy, recovered)


def build(m=None, G=1, *, nv=None, nu=None, ngroup=1, nslot=None):
    if m is not None:
        nv, nu = m.nv, m.nu
        return m.cache((__name__, G, ngroup, nslot),
                       lambda: build(G=G, nv=nv, nu=nu, ngroup=ngroup, nslot=nslot))
    if nslot is None:
        nslot = nu
    if any(type(size) is not int or size < 1 for size in (nv, nu, ngroup, nslot)):
        raise ValueError('Expected positive static dimensions')
    cx = _conv.Context(G)
    for name, shape in _shapes(nv, nu, ngroup, nslot).items():
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('group_slots', 'enabled') else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity,
               kp, kd, timestep, group_slots, energy, capacity, regen_limit, enabled, qfrc_applied):
        inputs = (inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity,
                  kp, kd, timestep, group_slots, energy, capacity, regen_limit, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    input_types = tuple(np.int32 if dt == nl.int32 else np.float32 for dt in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], input_types)


def bind(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd,
         timestep, group_slots, energy, capacity, regen_limit=0, enabled=True, qfrc_applied=0):
    """Broadcast runtime inputs; group membership and all physics remain on device."""
    moment = np.asarray(actuator_moment, np.float32)
    nenv, nu, nv = moment.shape
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or (slots < -1).any() or (slots >= nu).any():
        raise ValueError('Invalid group slots')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('Duplicate drive in group slots')
    if np.shape(inertia) != (nenv, nv, nv) or np.shape(qvel) != (nenv, nv):
        raise ValueError('Invalid inertia or velocity shape')
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    shapes = _shapes(nv, nu, *slots.shape)
    inputs = (inertia, moment, actuator_length, qvel, target_length, target_velocity, kp, kd, timestep,
              slots, energy, capacity, regen_limit, enabled, qfrc_applied)
    fields = {}
    for name, (rows, width) in shapes.items():
        shape = (nenv, rows, width) if name in ('inertia', 'actuator_moment', 'group_slots') else (nenv, rows)
        if name in BINDING.reads:
            dtype = np.int32 if name in ('group_slots', 'enabled') else np.float32
            fields[name] = np.broadcast_to(np.asarray(inputs[BINDING.reads.index(name)], dtype), shape)
        else:
            fields[name] = np.empty(shape, np.float32)
    valid = (fields['energy'] >= 0) & (fields['energy'] <= fields['capacity']) & (fields['regen_limit'] >= 0)
    if not valid.all():
        raise ValueError('Invalid energy or regeneration limit')
    if (timestep <= 0).any() or (fields['kp'] < 0).any() or (fields['kd'] < 0).any():
        raise ValueError('Expected positive timestep and nonnegative gains')
    return _Data(nenv, np.float32, **fields)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    _, nu, nv = data.actuator_moment.shape
    _, groups, width = data.group_slots.shape
    result = build(nv=nv, nu=nu, ngroup=groups, nslot=width).simulate(data)
    return EnergyResult(*(getattr(result, name) for name in BINDING.writes))
