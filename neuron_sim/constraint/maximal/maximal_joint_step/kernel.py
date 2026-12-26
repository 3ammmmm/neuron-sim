"""Resident ordered joint projections with one world-frame pose commit."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.maximal.maximal_ball_joint import kernel as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_fixed import kernel as maximal_fixed
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge
from neuron_sim.constraint.maximal.maximal_mixed_joint_step import kernel as maximal_mixed_joint_step
from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING

JointStepResult = namedtuple('JointStepResult', BINDING.writes)


def _project(cx, index, kind, ends):
    fields = cx.fields

    def pair(name):
        return _conv.gather_static(cx, fields[name], ends)

    def flat(tile):
        return _math._join(cx, tile.rows(0, 1), tile.rows(1, 1))

    def split(tile):
        result = cx.temp(2, 3)
        for side in range(2):
            cx.issue('copy', result.rows(side, 1), tile.cols(3 * side, 3))
        return result

    geometry = fields['joints'].rows(index, 1)
    valid = fields['active'].rows(index, 1)
    position, quat = pair('xpos'), pair('xquat')
    velocity, omega = pair('velocity'), pair('omega')
    inertia, mass = pair('inv_inertia'), pair('inv_mass')
    offsets = split(geometry.cols(0, 6))
    arms = _math.emit_rotate(cx, offsets, quat)
    rates = _math.emit_cross(cx, omega, arms)
    cx.issue('add', fields['anchor_velocity'].rows(2 * index, 2), velocity, rates)
    beta, dt = fields['beta'], fields['dt']
    pose = position, quat, offsets
    motion = velocity, omega, inertia, mass
    if kind == 'ball':
        result = maximal_ball_joint.emit(cx, *pose, *motion, beta, dt, cx.binary('copy', valid))
    elif kind == 'hinge':
        axes = split(geometry.cols(6, 6))
        result = maximal_hinge.emit(cx, *pose, axes, *motion, beta, dt, valid)
    elif kind == 'slider':
        result = maximal_slider.emit(cx, *pose, geometry.cols(6, 3), geometry.cols(17, 4), velocity,
                                     omega, inertia, flat(mass), beta, dt, valid)
    else:
        result = maximal_fixed.emit(cx, flat(position), flat(quat), geometry.cols(0, 6), geometry.cols(6, 8),
                                    geometry.cols(14, 3), geometry.cols(17, 4), *map(flat, motion), beta, dt, valid)

    anchors = fields['anchors'].rows(2 * index, 2)
    if kind == 'fixed':
        cx.issue('add', anchors, position, arms)
    else:
        cx.issue('copy', anchors, result[0])
    if kind == 'slider':
        impulse, linear, spin = result.impulse, result.velocity, result.omega
        inactive = cx.binary('lt', result.committed, .5)
    else:
        impulse, linear, spin, inactive = result[-4:]
    if kind == 'fixed':
        linear, spin = split(linear), split(spin)
        inactive = cx.binary('copy', inactive)
    cx.issue('copy', fields['no_response'].rows(index, 1), inactive)
    target = fields['impulse'].rows(index, 1)
    if impulse.shape[0] == 1:
        cx.issue('copy', target.cols(0, impulse.shape[1]), impulse)
    else:
        for row in range(impulse.shape[0]):
            cx.issue('copy', target.cols(row), impulse.rows(row, 1))

    mobile = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    cx.issue('mul_rows', mobile, mobile, cx.binary('lt', inactive, .5))
    for name, value in (('velocity', linear), ('omega', spin)):
        for side, body in enumerate(ends):
            for col in range(3):
                cx.issue('copy_if', fields[name].rows(body, 1).cols(col), value.rows(side, 1).cols(col),
                         mobile.rows(side, 1))


def emit(cx, links):
    fields = cx.fields
    count = fields['mass'].shape[0]
    fields['inv_mass'] = cx.temp(count, 1)
    fields['inv_inertia'] = cx.temp(count, 9)
    fields['body_inertia'] = fields['inertia']
    initial = {name: fields[name] for name in ('xpos', 'xquat')}
    if links:
        for name, value in initial.items():
            fields[name] = cx.binary('copy', value)
    maximal_free_motion.emit(cx, None, ())
    cx.release(fields['inertia'])
    fields['inertia'] = fields.pop('body_inertia')
    cx.issue('fill', fields['impulse'], fields['impulse'], 0.)
    if not links:
        for name in ('anchors', 'anchor_velocity', 'no_response'):
            cx.issue('fill', fields[name], fields[name], 0.)
        return
    for name, value in initial.items():
        cx.release(fields[name])
        fields[name] = value
    resident = set(range(len(cx.shapes))) - cx.free
    for index, (kind, ends) in enumerate(links):
        _project(cx, index, kind, ends)
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
    maximal_mixed_joint_step._pose(cx)


def build(nbody, joints, G=1):
    """Specialize the ordered endpoint table, never activity or joint geometry."""
    if nbody < 1:
        raise ValueError('expected at least one body')
    links = []
    for joint in joints:
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or ends.dtype.kind not in 'iu' or ends[0] == ends[1]
                or any(not 0 <= body < nbody for body in ends)):
            raise ValueError('expected two distinct in-range integer body IDs')
        if joint.kind not in ('ball', 'hinge', 'slider', 'fixed'):
            raise ValueError('unknown joint kind')
        links.append((joint.kind, tuple(map(int, ends))))
    slots = max(1, len(links))
    cx = _conv.Context(G)
    widths = (3, 4, 3, 3, 1, 9, 3, 3, 3, 1, 21, 1, 1, 1, 1)
    types = (np.float32,) * 12 + (np.int32,) * 3
    for name, width, dtype in zip(BINDING.reads, widths, types, strict=True):
        rows = slots if name in ('active', 'joints') else 1 if name in ('dt', 'gravity', 'beta') else nbody
        cx.fields[name] = cx.temp(rows, width, nl.int32 if dtype == np.int32 else nl.float32)
    cx.fields['anchors'] = cx.temp(2 * slots, 3)
    cx.fields['anchor_velocity'] = cx.temp(2 * slots, 3)
    cx.fields['impulse'] = cx.temp(slots, 6)
    cx.fields['no_response'] = cx.temp(slots, 1, nl.int32)
    emit(cx, links)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(types) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, joints, beta,
               active, fixed, kinematic):
        inputs = (xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, joints, beta,
                  active, fixed, kinematic)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=source)
        _chol.execute_ops(tiles, ops)
        result = []
        for slot in outputs:
            target = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tiles[slot])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _geometry(joints):
    """Pack two anchors, an axes/local-frames union, reference offset and quaternion."""
    packed = np.zeros((max(1, len(joints)), 21), np.float32)
    for index, joint in enumerate(joints):
        row = packed[index]
        row[:6].reshape(2, 3)[:] = joint.local_anchor
        if joint.kind == 'hinge':
            row[6:12].reshape(2, 3)[:] = joint.local_axis
        elif joint.kind == 'slider':
            row[6:9] = joint.local_axis
        elif joint.kind == 'fixed':
            row[6:14].reshape(2, 4)[:] = joint.local_quat
            row[14:17] = joint.ref_pos
        if joint.kind in ('fixed', 'slider'):
            row[17:] = joint.refquat
    return packed


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
        joints, beta, active=True, fixed=False, kinematic=False, *, G=1, launch=None):
    """Pack the fields, run each physical batch and restore the logical axes."""
    if any(value.dtype != np.float32 for value in (xpos, xquat, velocity, omega, mass, inertia, force, torque)):
        raise TypeError('expected float32 body arrays')
    nenv, nbody, width = xpos.shape
    if width != 3 or xquat.shape != (nenv, nbody, 4) or any(
            value.shape != xpos.shape for value in (velocity, omega, force, torque)):
        raise ValueError('expected three-vector body fields and wxyz quaternions')
    count = len(joints)
    kernel = build(nbody, joints, G)

    def expand(value, *tail):
        return np.broadcast_to(value, (nenv, *tail))

    active, fixed, kinematic = expand(active, count), expand(fixed, nbody), expand(kinematic, nbody)
    if any(mask.dtype != np.bool_ for mask in (active, fixed, kinematic)):
        raise ValueError('expected boolean activity and body masks')
    if not (mass >= 0).all() or not (np.asarray(dt) > 0).all():
        raise ValueError('expected nonnegative mass and positive dt')
    state = SimpleNamespace(nenv=nenv, xpos=xpos, xquat=xquat, velocity=velocity, omega=omega,
                            mass=expand(mass, nbody), inertia=expand(inertia, nbody, 3, 3), force=force,
                            torque=torque, gravity=expand(gravity, 3), dt=expand(dt), beta=expand(beta),
                            joints=expand(_geometry(joints), max(1, count), 21), fixed=fixed, kinematic=kinematic,
                            active=active if count else expand(False, 1))
    tails = ((nbody, 3), (nbody, 4), (nbody, 3), (nbody, 3), (count, 2, 3), (count, 2, 3), (count, 6), (count,))
    result = JointStepResult(*(np.empty((nenv, *tail), bool if name == 'no_response' else np.float32)
                               for name, tail in zip(BINDING.writes, tails, strict=True)))
    batch = 128 * G
    for index, args in enumerate(kernel.batches(state)):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        for target, source in zip(result, outputs, strict=True):
            if target.size:
                rows = target[index * batch:(index + 1) * batch]
                rows[:] = source.reshape(batch, *target.shape[1:])[:len(rows)]
    return result
