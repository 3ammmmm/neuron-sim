"""Runtime geared rotor groups with implicit shaft drag."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class ShaftResult(NamedTuple):
    effective_inertia: np.ndarray
    effective_damping: np.ndarray
    drive_torque: np.ndarray
    shaft_acceleration: np.ndarray
    shaft_velocity: np.ndarray
    support_torque: np.ndarray
    rotor_velocity: np.ndarray
    reaction_torque: np.ndarray
    drive_power: np.ndarray
    transmitted_power: np.ndarray


BINDING = Binding('drive_common_shaft', ('shaft_velocity', 'load_inertia', 'load_torque', 'shaft_id', 'gear',
                                         'rotor_inertia', 'rotor_torque', 'timestep', 'rotor_damping', 'load_damping',
                                         'enabled', 'fixed'), ShaftResult._fields)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))
_ROTOR = ('shaft_id', 'gear', 'rotor_inertia', 'rotor_torque', 'rotor_damping', 'enabled')
_INTEGER = ('shaft_id', 'enabled', 'fixed')


def _solve(cx, mass, drag, drive):
    fields = cx.fields
    fixed = fields['fixed']
    initial = cx.binary('copy', fields['shaft_velocity'])
    zero = cx.binary('fill', initial, 0.)
    cx.issue('copy_if', initial, zero, fixed)
    net = cx.binary('add', fields['load_torque'], drive)
    loss = cx.binary('mul', drag, initial)
    cx.issue('sub', net, net, loss)
    cx.release(loss)
    opposite = cx.binary('neg', net)
    support = cx.select(fixed, opposite, 0.)
    cx.release(opposite)
    cx.issue('copy_if', net, zero, fixed)
    cx.release(zero)
    denominator = cx.binary('mul_rows', drag, fields['timestep'])
    cx.issue('add', denominator, mass, denominator)
    one = cx.binary('fill', mass, 1.)
    cx.issue('copy_if', denominator, one, fixed)
    cx.release(one)
    acceleration = emit_div(cx, net, denominator)
    cx.release(net)
    cx.release(denominator)
    velocity = cx.binary('mul_rows', acceleration, fields['timestep'])
    cx.issue('add', velocity, initial, velocity)
    cx.release(initial)
    fields.update(effective_inertia=mass, effective_damping=drag, drive_torque=drive,
                  shaft_acceleration=acceleration, shaft_velocity=velocity, support_torque=support)


def emit(cx):
    fields = cx.fields
    ids = fields['shaft_id']
    active = cx.binary('ge', ids, 0)
    connected = cx.select(fields['enabled'], active, 0.)
    cx.release(active)
    ratio, inertia, damping, effort = (cx.select(connected, fields[name], 0.) for name in
                                      ('gear', 'rotor_inertia', 'rotor_damping', 'rotor_torque'))
    squared = cx.binary('mul', ratio, ratio)
    terms = (cx.binary('mul', squared, inertia), cx.binary('mul', squared, damping), cx.binary('mul', ratio, effort))
    cx.release(squared)
    mass = cx.binary('copy', fields['load_inertia'])
    drag = cx.binary('copy', fields['load_damping'])
    drive = cx.binary('fill', mass, 0.)
    masks = []
    for shaft in range(mass.shape[0]):
        lower = cx.binary('ge', ids, shaft)
        upper = cx.binary('lt', ids, shaft + 1)
        cx.issue('mul', lower, lower, upper)
        cx.issue('mul', lower, lower, connected)
        cx.release(upper)
        masks.append(lower)
        for total, term in zip((mass, drag, drive), terms, strict=True):
            contributions = cx.select(lower, term, 0.)
            target = total.rows(shaft, 1)
            for rotor in range(ids.shape[0]):
                cx.issue('add', target, target, contributions.rows(rotor, 1))
            cx.release(contributions)
    cx.release(connected)
    for term in terms:
        cx.release(term)
    _solve(cx, mass, drag, drive)

    omega = cx.binary('fill', ratio, 0.)
    reaction = cx.binary('fill', ratio, 0.)
    cx.issue('mul', inertia, inertia, ratio)
    for shaft, mask in enumerate(masks):
        for source, factor, output in (('shaft_velocity', ratio, omega), ('shaft_acceleration', inertia, reaction)):
            product = cx.binary('mul_rows', factor, fields[source].rows(shaft, 1))
            cx.issue('copy_if', output, product, mask)
            cx.release(product)
        cx.release(mask)
    cx.release(ratio)
    cx.release(inertia)
    cx.issue('mul', damping, damping, omega)
    cx.issue('add', reaction, reaction, damping)
    cx.release(damping)
    cx.issue('sub', reaction, reaction, effort)
    power = cx.binary('mul', effort, omega)
    cx.release(effort)
    transmitted = cx.binary('neg', reaction)
    cx.issue('mul', transmitted, transmitted, omega)
    fields.update(rotor_velocity=omega, reaction_torque=reaction, drive_power=power, transmitted_power=transmitted)


def build(nshaft, nrotor, G=1):
    """Specialize counts only; all memberships and coefficients are runtime inputs."""
    if any(type(size) is not int or size < 1 for size in (nshaft, nrotor)):
        raise ValueError('expected positive physical shaft and rotor counts')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nrotor if name in _ROTOR else (1 if name == 'timestep' else nshaft)
        cx.fields[name] = cx.temp(rows, 1, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)

    @nki.jit
    def kernel(shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia, rotor_torque,
               timestep, rotor_damping, load_damping, enabled, fixed):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia,
                                        rotor_torque, timestep, rotor_damping, load_damping, enabled, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def prepare(shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia, rotor_torque,
            timestep, rotor_damping=0, load_damping=0, enabled=True, fixed=False):
    """Broadcast and validate input fields, without forming shaft aggregates."""
    speed, torque = map(np.asarray, (shaft_velocity, rotor_torque))
    if speed.dtype != np.float32 or torque.dtype != np.float32:
        raise ValueError('expected float32 state')
    if speed.ndim != 2 or torque.ndim != 2 or speed.shape[0] != torque.shape[0]:
        raise ValueError('expected two matrices with matching environment counts')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    ids = np.broadcast_to(shaft_id, torque.shape)
    enabled = np.broadcast_to(enabled, torque.shape)
    fixed = np.broadcast_to(fixed, speed.shape)
    if ids.dtype.kind not in 'iu' or enabled.dtype.kind != 'b' or fixed.dtype.kind != 'b':
        raise ValueError('expected integer shaft ids and boolean masks')
    active = enabled & (ids != -1)
    if any(not 0 <= index < speed.shape[1] for index in ids[active]):
        raise ValueError('invalid shaft id')
    inputs = dict(shaft_velocity=speed, rotor_torque=torque, shaft_id=ids, enabled=enabled, fixed=fixed,
                  timestep=np.broadcast_to(dt, (len(speed), 1)))
    for name, value in (('load_inertia', load_inertia), ('load_torque', load_torque), ('load_damping', load_damping),
                        ('gear', gear), ('rotor_inertia', rotor_inertia), ('rotor_damping', rotor_damping)):
        inputs[name] = np.broadcast_to(np.asarray(value, np.float32), torque.shape if name in _ROTOR else speed.shape)
    for name, value in inputs.items():
        if value.dtype.kind == 'f':
            valid = value[active] if name in _ROTOR else value
            minimum = 0 if name.endswith(('inertia', 'damping')) else -np.inf
            if any(not np.isfinite(item) or item < minimum for item in valid.flat):
                raise ValueError(f'invalid {name}')
    if not torque.shape[1]:
        for name in _ROTOR:
            inputs[name] = np.zeros((len(speed), 1), inputs[name].dtype)
    for name in BINDING.writes:
        if name not in inputs:
            inputs[name] = np.empty_like(inputs['rotor_torque'] if name in ShaftResult._fields[6:] else speed)
    return _Data(len(speed), np.float32, **inputs)


def run(shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia, rotor_torque,
        timestep, rotor_damping=0, load_damping=0, enabled=True, fixed=False):
    data = prepare(shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia, rotor_torque,
                   timestep, rotor_damping, load_damping, enabled, fixed)
    kernel = build(data.shaft_velocity.shape[1], data.rotor_torque.shape[1])
    result = kernel.simulate(data)
    if any(value <= 0 for value in result.effective_inertia[~data.fixed]):
        raise ValueError('free shaft requires positive effective inertia')
    count = np.shape(rotor_torque)[1]
    return ShaftResult(*(getattr(result, name) for name in BINDING.writes[:6]),
                       *(getattr(result, name)[:, :count] for name in BINDING.writes[6:]))
