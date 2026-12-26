"""One dual-encoder frame and implicit rotor/load update on independent axes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'dual_encoder_elastic',
    ('angle', 'sample_time', 'valid', 'zero', 'rotor_velocity', 'deflection', 'qvel', 'ctrl', 'target_load', 'gain',
     'qfrc_applied', 'load_invweight', 'timestep', 'gear', 'rotor_inertia', 'stiffness', 'damping', 'ctrlrange',
     'old_angle', 'old_time', 'old_paired', 'reset'),
    ('next_angle', 'next_time', 'paired', 'usable', 'rate_valid', 'common_time', 'observed_deflection', 'rate',
     'spring_torque', 'damping_torque', 'load_torque', 'unlimited', 'next_rotor_velocity', 'next_deflection',
     'next_qvel', 'motor_torque', 'actuator_force', 'qfrc_actuator'))
_PAIR = {'angle', 'sample_time', 'valid', 'zero', 'ctrlrange', 'old_angle', 'old_time', 'next_angle', 'next_time'}
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _seed(cx, denominator):
    return cx.binary('recip_exact', denominator)


def _divide(cx, numerator, denominator):
    inverse = emit_recip(cx, denominator, seed=_seed, steps=0)
    result = cx.binary('mul', numerator, inverse)
    cx.release(inverse)
    return result


def _observe(cx, fields, keep):
    op = cx.binary
    angle, time = fields['angle'], fields['sample_time']

    def both(value):
        pair = cx.temp(*angle.shape)
        for side in range(2):
            cx.issue('copy', pair.cols(side), value)
        return pair

    keep_pair = both(keep)
    previous = cx.select(keep_pair, fields['old_time'], -float('inf'))
    fresh = op('greater', time, previous)
    cx.issue('mul', fresh, fresh, fields['valid'])
    for sample in (angle, time):
        finite = op('mask_bits', sample, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        cx.issue('mul', fresh, fresh, finite)
        cx.release(finite)
    position = cx.select(keep_pair, fields['old_angle'], 0.)
    cx.release(keep_pair)
    cx.issue('copy_if', position, angle, fresh)
    stamp = cx.select(fresh, time, previous)
    paired, common = cx.temp(*keep.shape), cx.temp(*keep.shape)
    cx.issue('min_cols', paired, fresh)
    cx.release(fresh)
    cx.issue('min_cols', common, stamp)
    rate_valid = op('mul', paired, fields['old_paired'])
    cx.issue('mul', rate_valid, rate_valid, keep)
    for side in range(2):
        gap = op('greater', previous.cols(side), common)
        cx.issue('lt', gap, gap, 1.)
        cx.issue('mul', rate_valid, rate_valid, gap)
        cx.release(gap)
    skew = op('add', op('greater', stamp.cols(0), stamp.cols(1)), op('greater', stamp.cols(1), stamp.cols(0)))
    usable = cx.select(skew, rate_valid, paired)
    cx.release(skew)
    aligned = op('sub', position, fields['zero'])
    active = both(rate_valid)
    end = cx.select(active, stamp, 0.)
    start = cx.select(active, previous, 0.)
    cx.release(previous)
    cx.issue('sub', start, end, start)
    elapsed = cx.select(active, start, 1.)
    cx.release(start)
    delta = cx.select(active, op('sub', position, fields['old_angle']), 0.)
    velocity = _divide(cx, delta, elapsed)
    cx.release(delta)
    cx.release(elapsed)
    lag = both(cx.select(rate_valid, common, 0.))
    cx.issue('sub', lag, end, lag)
    cx.issue('mul', lag, velocity, lag)
    cx.issue('sub', aligned, aligned, lag)
    for tile in (lag, end, active):
        cx.release(tile)

    def relative(pair):
        return op('sub', pair.cols(0), op('mul', fields['gear'], pair.cols(1)))

    stretch = cx.select(usable, relative(aligned), 0.)
    rate = relative(velocity)
    cx.release(aligned)
    cx.release(velocity)
    spring = op('mul', fields['stiffness'], stretch)
    damper = op('mul', fields['damping'], rate)
    load = op('mul', fields['gear'], op('add', spring, damper))
    observed_time = cx.select(usable, common, 0.)
    cx.release(common)
    return position, stamp, paired, usable, rate_valid, observed_time, stretch, rate, spring, damper, load


def emit(cx, fields):
    op = cx.binary
    keep = op('lt', fields['reset'], 1.)
    observation = _observe(cx, fields, keep)
    _, _, _, _, rate_valid, _, _, rate, spring, _, _ = observation
    gear, dt, stiffness = fields['gear'], fields['timestep'], fields['stiffness']
    applied, mobility = fields['qfrc_applied'], fields['load_invweight']
    rotor_step = _divide(cx, dt, fields['rotor_inertia'])
    impedance = op('add', fields['damping'], op('mul', dt, stiffness))

    def solve(elastic, speed, compliance):
        numerator = op('add', elastic, op('mul', impedance, speed))
        denominator = op('offset', op('mul', impedance, compliance), 1.)
        return _divide(cx, numerator, denominator)

    feedback = cx.select(rate_valid, fields['gain'], 0.)
    drive = op('add', fields['ctrl'], _divide(cx, op('mul', feedback, fields['target_load']), gear))
    geared_step = op('mul', op('mul', dt, gear), mobility)
    speed = op('sub', op('add', rate, op('mul', rotor_step, drive)), op('mul', geared_step, applied))
    compliance = op('add', op('mul', rotor_step, op('offset', feedback, 1.)), op('mul', gear, geared_step))
    predicted = solve(spring, speed, compliance)
    unlimited = cx.select(rate_valid, op('sub', drive, op('mul', feedback, predicted)), fields['ctrl'])
    lower, upper = fields['ctrlrange'].cols(0), fields['ctrlrange'].cols(1)
    motor = cx.select(op('greater', lower, unlimited), lower, unlimited)
    cx.issue('copy_if', motor, upper, op('greater', motor, upper))

    load_step = op('mul', dt, mobility)
    start = cx.select(keep, fields['deflection'], 0.)
    free_rotor = op('add', cx.select(keep, fields['rotor_velocity'], 0.), op('mul', rotor_step, motor))
    free_load = op('add', cx.select(keep, fields['qvel'], 0.), op('mul', load_step, applied))
    response = op('add', rotor_step, op('mul', op('mul', gear, gear), load_step))
    force = solve(op('mul', stiffness, start), op('sub', free_rotor, op('mul', gear, free_load)), response)
    transmitted = op('mul', gear, force)
    rotor = op('sub', free_rotor, op('mul', rotor_step, force))
    load = op('add', free_load, op('mul', load_step, transmitted))
    stretch = op('add', start, op('mul', dt, op('sub', rotor, op('mul', gear, load))))
    return (*observation, unlimited, rotor, stretch, load, motor, force, transmitted)


def build(m=None, G=1, *, nu=None):
    if m is not None:
        axes = m.nu if nu is None else nu
        return m.cache((__name__, G, axes), lambda: build(G=G, nu=axes))
    if type(nu) is not int or nu < 1:
        raise ValueError('expected a positive axis count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nu, 2 if name in _PAIR else 1)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(angle, time, valid, zero, rotor_velocity, deflection, qvel, ctrl, target_load, gain, qfrc_applied,
               load_invweight, timestep, gear, rotor_inertia, stiffness, damping, ctrlrange, old_angle, old_time,
               old_paired, reset):
        inputs = (angle, time, valid, zero, rotor_velocity, deflection, qvel, ctrl, target_load, gain, qfrc_applied,
                  load_invweight, timestep, gear, rotor_inertia, stiffness, damping, ctrlrange, old_angle, old_time,
                  old_paired, reset)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count])


def bind(angle, time, valid, zero, rotor_velocity, deflection, qvel, ctrl, target_load, gain, qfrc_applied,
         load_invweight, timestep, gear, rotor_inertia, stiffness, damping, ctrlrange, state=None, *, reset=False):
    """Pack inputs; the three history arrays are in next_angle, next_time, paired order."""
    nenv, nu, sides = angle.shape
    if sides != 2 or angle.dtype != np.float32:
        raise ValueError('expected float32 (nenv, nu, 2) angles')
    if state is None:
        state = (0., -np.inf, False)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    values = (angle, time, valid, zero, rotor_velocity, deflection, qvel, ctrl, target_load, gain, qfrc_applied,
              load_invweight, timestep, gear, rotor_inertia, stiffness, damping, ctrlrange, *state, reset)

    def shape(name):
        return (nenv, nu, 2) if name in _PAIR else (nenv, nu)

    inputs = [np.broadcast_to(np.asarray(value, np.float32), shape(name))
              for name, value in zip(BINDING.reads, values, strict=True)]
    outputs = [np.empty(shape(name), np.float32) for name in BINDING.writes]
    return _Data(nenv, np.float32, *inputs, *outputs)
