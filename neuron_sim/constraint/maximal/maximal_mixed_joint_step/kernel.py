"""Free motion, resident ordered joint sweeps and one final pose commit."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal.maximal_ball_joint import kernel as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_limit import kernel as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_motor import kernel as maximal_motor
from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_mixed_joint_step',
                  ('xpos', 'xquat', 'velocity', 'omega', 'inv_inertia', 'inv_mass', 'dt', 'beta',
                   'local_anchor', 'local_axis', 'refquat', 'limits', 'reference', 'target_speed',
                   'max_force', 'valid', 'limit_impulse', 'motor_impulse'),
                  ('velocity', 'omega', 'limit_impulse', 'motor_impulse', 'no_response'))
POSE = Binding('maximal_mixed_joint_pose', ('xpos', 'xquat', 'velocity', 'omega', 'inv_mass', 'dt'),
               ('xpos', 'xquat'))
MixedJointStepResult = namedtuple('MixedJointStepResult', (
    'velocity', 'omega', 'xpos', 'xquat', 'velocity_history', 'omega_history',
    'limit_impulse', 'motor_impulse', 'no_response'))


def _project(cx, index, kind, ends):
    fields = cx.fields

    def pair(name):
        return _conv.gather_static(cx, fields[name], ends)

    def row(name):
        return fields[name].rows(index, 1)

    pose = pair('xpos'), pair('xquat'), fields['local_anchor'].rows(2 * index, 2)
    velocity, omega = pair('velocity'), pair('omega')
    inertia, mass = pair('inv_inertia'), pair('inv_mass')
    beta, dt, valid = fields['beta'], fields['dt'], row('valid')
    stops, motor = row('limit_impulse'), row('motor_impulse')
    if kind == 'ball':
        result = maximal_ball_joint.emit(cx, *pose, velocity, omega, inertia, mass, beta, dt,
                                         cx.binary('copy', valid))
        linear, spin, inactive = result[-3:]
        respond = cx.binary('lt', inactive, .5)
        for total in (stops, motor):
            cx.issue('fill', total, total, 0.)
    else:
        axes = fields['local_axis'].rows(2 * index, 2)
        if kind == 'hinge':
            result = maximal_hinge.emit(cx, *pose, axes, velocity, omega, inertia, mass, beta, dt, valid)
            linear, spin, inactive = result[-3:]
            respond = cx.binary('lt', inactive, .5)
        else:
            packed = _math._join(cx, mass.rows(0, 1), mass.rows(1, 1))
            result = maximal_slider.emit(cx, *pose, axes.rows(0, 1), row('refquat'), velocity, omega,
                                         inertia, packed, beta, dt, valid)
            linear, spin, respond = result.velocity, result.omega, result.committed
            inactive = cx.binary('lt', respond, .5)
        axis, _ = emit_normalize3(cx, axes.rows(0, 1))
        hinge = cx.binary('fill', beta, float(kind == 'hinge'))
        axial = inertia, mass, axis, hinge, row('limits'), row('reference')
        limit = maximal_joint_limit.emit(cx, *pose, linear, spin, *axial, beta, dt, respond, stops)
        drive = maximal_motor.emit(cx, *pose, limit[6], limit[7], *axial, row('target_speed'),
                                   row('max_force'), dt, respond, motor)
        cx.issue('copy', stops, limit[5])
        cx.issue('copy', motor, drive[5])
        linear, spin = drive[8:10]
    cx.issue('copy', row('no_response'), inactive)
    mobile = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    cx.issue('mul_rows', mobile, mobile, respond)
    for name, update in (('velocity', linear), ('omega', spin)):
        for side, body in enumerate(ends):
            target = fields[name].rows(body, 1)
            for col in range(3):
                cx.issue('copy_if', target.cols(col), update.rows(side, 1).cols(col), mobile.rows(side, 1))


def emit(cx, links):
    resident = set(range(len(cx.shapes))) - cx.free
    for index, (kind, ends) in enumerate(links):
        _project(cx, index, kind, ends)
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _pose(cx):
    fields = cx.fields
    mass, quat = fields['inv_mass'], fields['xquat']
    mobile = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    step = cx.binary('fill', mass, 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    position = _math.emit_scale_add(cx, fields['xpos'], step, fields['velocity'])
    axis, speed = emit_normalize3(cx, fields['omega'])
    delta = _math.emit_axis_angle_to_quat(cx, axis, cx.binary('mul', speed, step))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, quat))
    maximal_free_motion._update(cx, fields['xpos'], position, mobile)
    maximal_free_motion._update(cx, quat, orientation, mobile)


def _leaf(cx, binding):
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] = len(binding.reads) + len(outputs)

    def execute(inputs):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    @nki.jit
    def sweep(xpos, xquat, velocity, omega, inv_inertia, inv_mass, dt, beta, local_anchor, local_axis,
              refquat, limits, reference, target_speed, max_force, valid, limit_impulse, motor_impulse):
        return execute((xpos, xquat, velocity, omega, inv_inertia, inv_mass, dt, beta, local_anchor, local_axis,
                        refquat, limits, reference, target_speed, max_force, valid, limit_impulse, motor_impulse))

    @nki.jit
    def pose(xpos, xquat, velocity, omega, inv_mass, dt):
        return execute((xpos, xquat, velocity, omega, inv_mass, dt))

    dtypes = tuple(np.int32 if name == 'valid' else np.float32 for name in binding.reads)
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, cx.slot_bytes,
                        pose if binding is POSE else sweep, shapes[:len(dtypes)], dtypes)


def build(nbody, joints, G=1):
    """Build one sweep; only topology and body count specialize the graph."""
    links = []
    for joint in joints:
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or ends.dtype.kind not in 'iu' or ends[0] == ends[1]
                or any(not 0 <= body < nbody for body in ends)):
            raise ValueError('expected distinct in-range integer endpoints')
        if joint.kind not in ('ball', 'hinge', 'slider'):
            raise ValueError('expected ball, hinge or slider')
        links.append((joint.kind, tuple(map(int, ends))))
    count = len(links)
    cx = _conv.Context(G)
    tails = ((nbody, 3), (nbody, 4), (nbody, 3), (nbody, 3), (nbody, 9), (nbody, 1), (1, 1), (1, 1),
             (2 * count, 3), (2 * count, 3), (count, 4), (count, 2), *((count, 1),) * 4, (count, 2), (count, 1))
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name == 'valid' else nl.float32)
    cx.fields['no_response'] = cx.temp(count, 1, nl.int32)
    emit(cx, links)
    return _leaf(cx, BINDING)


def build_pose(nbody, G=1):
    cx = _conv.Context(G)
    for name, width in zip(POSE.reads, (3, 4, 3, 3, 1, 1), strict=True):
        cx.fields[name] = cx.temp(1 if name == 'dt' else nbody, width)
    _pose(cx)
    return _leaf(cx, POSE)


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
        joints, beta, iterations, fixed=False, kinematic=False, *, G=1, launch=None):
    """Schedule float32 leaves, preserving the initial pose until the final launch."""
    if iterations < 0:
        raise ValueError('expected nonnegative iterations')
    if any(field.dtype != np.float32 for field in (xpos, xquat, velocity, omega, mass, inertia, force, torque)):
        raise TypeError('expected float32 state')
    nenv, nbody = xpos.shape[:2]
    count = len(joints)
    free = maximal_free_motion.build(nbody, G)
    sweep = build(nbody, joints, G) if count else None
    pose = build_pose(nbody, G)

    def expand(value, *tail):
        return np.broadcast_to(value, (nenv, *tail))

    state = SimpleNamespace(nenv=nenv, xpos=xpos, xquat=xquat, velocity=velocity, omega=omega,
                            mass=expand(mass, nbody), body_inertia=expand(inertia, nbody, 3, 3),
                            force=force, torque=torque, gravity=expand(gravity, 3), dt=expand(dt),
                            fixed=expand(fixed, nbody), kinematic=expand(kinematic, nbody), beta=expand(beta))
    if count:
        for name, tail in zip(BINDING.reads[8:16], ((2, 3), (2, 3), (4,), (2,), (), (), (), ()), strict=True):
            values = []
            for joint in joints:
                if joint.kind == 'ball' and name not in ('local_anchor', 'valid'):
                    value = 0
                elif joint.kind == 'hinge' and name == 'refquat':
                    value = 0
                else:
                    value = getattr(joint, name)
                if joint.kind == 'slider' and name == 'local_axis':
                    value = expand(value, 3)[:, None, :]
                values.append(expand(value, *tail))
            setattr(state, name, np.stack(values, axis=1))

    def dispatch(leaf):
        parts = []
        for args in leaf.batches(state):
            outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
            parts.append(outputs)
        for name, chunks in zip(leaf.writes, zip(*parts, strict=True), strict=True):
            if leaf is free and name in ('xpos', 'xquat', 'inertia'):
                continue
            value = np.concatenate(chunks).reshape(-1, *chunks[0].shape[2:])[:nenv]
            setattr(state, name, value)

    dispatch(free)
    shape = (nenv, iterations + 1)
    speeds = np.empty((*shape, nbody, 3), np.float32)
    spins = np.empty_like(speeds)
    stops = np.zeros((*shape, count, 2), np.float32)
    motors = np.zeros((*shape, count), np.float32)
    inactive = np.empty((nenv, iterations, count), bool)
    state.limit_impulse, state.motor_impulse = stops[:, 0], motors[:, 0]
    for turn in range(iterations + 1):
        if turn and count:
            dispatch(sweep)
            inactive[:, turn - 1] = state.no_response[..., 0]
            stops[:, turn], motors[:, turn] = state.limit_impulse, state.motor_impulse[..., 0]
        speeds[:, turn], spins[:, turn] = state.velocity, state.omega
    dispatch(pose)
    return MixedJointStepResult(state.velocity, state.omega, state.xpos, state.xquat,
                                speeds, spins, stops, motors, inactive)
