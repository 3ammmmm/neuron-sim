"""Fused TGS sweeps over runtime pairs, with resident world velocities."""

from collections import namedtuple
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_tangent_response import kernel as tgs_tangent_response
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

_BODY = dict(xpos=3, xquat=4, linear=3, angular=3, inv_mass=1, inv_inertia=9)
_CONTACT = dict(body=2, anchor=6, frame=9, gap0=1, friction=1, valid=1, restitution=1, threshold=1)
_JOINT = dict(joint_body=2, local_anchor=6, local_axis=3, target=1, side=1, joint_valid=1, beta=1, max_impulse=1)
_INTEGER = ('body', 'valid', 'joint_body', 'joint_valid', 'side')
_TRACE = dict(xpos=(3,), xquat=(4,), linear=(3,), angular=(3,), arm=(2, 3), gap=(), normal_response=(),
              tangent_response=(2, 2), contact_target=(), contact_active=(), contact_impulse=(3,),
              contact_residual=(3,), joint_anchor=(2, 3), axis=(3,), error=(), joint_response=(),
              joint_active=(), joint_impulse=(), joint_residual=())
ContactJointTrace = namedtuple('ContactJointTrace', _TRACE)
BINDING = Binding('tgs_contact_joint', (*_BODY, *_CONTACT, *_JOINT, 'timestep'), tuple(_TRACE))


class _Work(_convex._Work):
    def finish_sweep(self, start, *impulses):
        scratch = self.owned[start:]
        del self.owned[start:]
        for tile in scratch:
            if tile not in impulses:
                self.cx.release(tile)
        self.owned.extend(impulses)

    def add(self, left, right):
        return self.op('add', left, right)

    def sub(self, left, right):
        return self.op('sub', left, right)

    def mul(self, left, right):
        return self.op('mul', left, right)

    def positive(self, value):
        return self.op('greater', value, self.zero)

    def neg(self, value):
        return self.op('neg', value)

    def join(self, *parts):
        return self.own(_math._join(self.cx, *parts))

    def dot(self, left, right):
        return self.own(_math.emit_dot3(self.cx, left, right))

    def total(self, value):
        result = self.temp(value.shape[0], 1)
        self.cx.issue('sum_cols', result, value)
        return result

    def cross(self, left, right):
        return self.own(_math.emit_cross(self.cx, left, right))

    def rotate(self, matrix, vector):
        return self.own(_math.emit_mat_vec(self.cx, matrix, vector))

    def inverse(self, value, mask):
        return self.own(emit_recip_or(self.cx, value, mask, 0.))

    def clamp(self, value, lower, upper):
        value = self.choose(self.op('greater', lower, value), lower, value)
        return self.choose(self.op('greater', value, upper), upper, value)


class _Pair:
    def __init__(self, work, fields, ids, valid, velocity):
        self.work = work
        self.velocity = velocity
        self.valid = valid
        self.masks = []
        for end in range(2):
            index = ids.cols(end)
            self.masks.append([work.choose(valid, work.mul(work.op('ge', index, body),
                                                           work.op('lt', index, body + 1)), 0.)
                               for body in range(velocity.shape[0])])
        self.mass = self.read(fields.inv_mass)
        self.inertia = self.read(fields.inv_inertia)

    def read(self, table):
        work = self.work
        pair = []
        for masks in self.masks:
            value = work.op('fill', table.rows(0, 1), 0.)
            for body, mask in enumerate(masks):
                work.cx.issue('copy_if', value, table.rows(body, 1), work.expand(mask, value.shape))
            pair.append(value)
        return pair

    def commit(self, pair):
        work = self.work
        for masks, value in zip(self.masks, pair, strict=True):
            for body, mask in enumerate(masks):
                work.cx.issue('copy_if', self.velocity.rows(body, 1), value, work.expand(mask, value.shape))

    def push(self, end, direction, torque):
        work = self.work
        return work.join(work.mul(self.mass[end], direction), work.rotate(self.inertia[end], torque))


class _Joint(_Pair):
    def prepare(self, row, position, matrix, inv_dt):
        work = self.work
        basis = self.read(matrix)
        offset = [work.rotate(basis[end], work.choose(self.valid, row.local_anchor.cols(3 * end, 3), 0.))
                  for end in range(2)]
        points = [work.add(center, arm) for center, arm in zip(self.read(position), offset, strict=True)]
        self.anchor = work.join(*points)
        self.axis = work.rotate(basis[0], work.choose(self.valid, row.local_axis, 0.))
        separation = work.sub(points[1], points[0])
        self.error = work.choose(self.valid, work.sub(work.dot(self.axis, separation), row.target), 0.)
        lower, upper = work.op('ge', row.side, 1), work.op('le', row.side, -1)
        self.active = work.choose(self.valid, work.op('le', work.mul(work.sub(lower, upper), self.error), 0.), 0.)
        self.bias = work.choose(self.active, work.mul(work.mul(work.neg(row.beta), self.error), inv_dt), 0.)
        self.lower = work.choose(lower, work.zero, work.neg(row.max_impulse))
        self.upper = work.choose(upper, work.zero, row.max_impulse)
        offset[0] = work.add(offset[0], separation)
        self.jac, self.response = [], []
        for end, direction in enumerate((work.neg(self.axis), self.axis)):
            torque = work.cross(offset[end], direction)
            self.jac.append(work.join(direction, torque))
            self.response.append(self.push(end, direction, torque))
        self.weight = self.speed(self.response)
        self.solve = work.mul(self.active, work.positive(self.weight))
        self.effective = work.inverse(self.weight, self.solve)
        self.impulse = work.zero

    def speed(self, pair):
        work = self.work
        return work.add(*(work.total(work.mul(jac, value))
                          for jac, value in zip(self.jac, pair, strict=True)))

    def sweep(self):
        work = self.work
        start = len(work.owned)
        pair = self.read(self.velocity)
        trial = work.add(self.impulse, work.mul(work.sub(self.bias, self.speed(pair)), self.effective))
        new = work.choose(self.solve, work.clamp(trial, self.lower, self.upper), 0.)
        change = work.sub(new, self.impulse)
        self.commit([work.add(pair[end], work.mul(change, self.response[end])) for end in range(2)])
        self.impulse = new
        work.finish_sweep(start, new)

    def trace(self):
        work = self.work
        residual = work.choose(self.active, work.sub(self.speed(self.read(self.velocity)), self.bias), 0.)
        return self.anchor, self.axis, self.error, self.weight, self.active, self.impulse, residual


class _Contact(_Pair):
    def prepare(self, row, displacement, matrix, duration, inv_dt, initial, closed):
        work = self.work
        self.frame = work.choose(self.valid, row.frame, 0.)
        self.normal = self.frame.cols(0, 3)
        self.friction = work.choose(self.valid, row.friction, 0.)
        self.arm = [work.rotate(basis, work.choose(self.valid, row.anchor.cols(3 * end, 3), 0.))
                    for end, basis in enumerate(self.read(matrix))]
        self.arms = work.join(*self.arm)
        if initial is None:
            initial = self.arms
        motion = [work.add(shift, work.sub(self.arm[end], initial.cols(end * 3, 3)))
                  for end, shift in enumerate(self.read(displacement))]
        change = work.dot(self.normal, work.sub(motion[1], motion[0]))
        self.gap = work.choose(self.valid, work.add(row.gap0, change), 0.)
        masses, inertia = work.join(*self.mass), work.join(*self.inertia)
        response, effective = tgs_normal_mass.emit(work.cx, self.arms, work.op('fill', self.arms, 0.),
                                                   masses, inertia, self.normal, self.valid)
        self.response = work.own(response)
        product = work.mul(response, work.own(effective))
        residual = work.sub(work.op('fill', product, 1.), product)
        self.effective = work.add(effective, work.mul(effective, residual))
        tangent, mobile = tgs_tangent_response.emit(work.cx, masses, inertia, self.arms,
                                                    self.frame.cols(3, 6), self.valid)
        work.cx.release(mobile)
        self.tangent = work.own(tangent)
        self.first, self.cross_term, self.second = tangent.cols(0), tangent.cols(1), tangent.cols(3)
        determinant = work.sub(work.mul(self.first, self.second), work.mul(self.cross_term, self.cross_term))
        self.solve = work.mul(work.positive(self.first), work.positive(determinant))
        self.inverse = work.inverse(determinant, self.solve)
        incoming = work.dot(self.normal, self.relative(self.read(self.velocity)))
        closing = work.op('le', work.add(self.gap, work.mul(duration, incoming)), 0.)
        first = work.mul(work.mul(work.positive(response), work.op('lt', incoming, 0.)), closing)
        first = work.choose(closed, work.zero, first)
        hit = work.mul(first, work.mul(work.op('greater', work.neg(row.threshold), incoming),
                                      work.positive(row.restitution)))
        bound = work.mul(work.neg(self.gap), inv_dt)
        bounce = work.mul(work.neg(incoming), row.restitution)
        self.goal = work.choose(work.mul(hit, work.op('greater', bounce, bound)), bounce, bound)
        self.load = work.zero
        self.shear = work.op('fill', self.frame.cols(0, 2), 0.)
        return initial, work.add(closed, first)

    def relative(self, pair):
        work = self.work
        points = [work.add(value.cols(0, 3), work.cross(value.cols(3, 3), self.arm[end]))
                  for end, value in enumerate(pair)]
        return work.sub(points[1], points[0])

    def apply(self, pair, impulse):
        work = self.work
        for end, direction in enumerate((work.neg(impulse), impulse)):
            delta = self.push(end, direction, work.cross(self.arm[end], direction))
            pair[end] = work.add(pair[end], delta)

    def sweep(self):
        work = self.work
        start = len(work.owned)
        pair = self.read(self.velocity)
        speed = work.dot(self.normal, self.relative(pair))
        load, change = tgs_normal_impulse.emit(work.cx, speed, self.goal, self.effective, self.load, self.valid)
        self.load = work.own(load)
        self.apply(pair, work.mul(self.normal, work.own(change)))
        relative = self.relative(pair)
        axes = self.frame.cols(3, 3), self.frame.cols(6, 3)
        first, second = (work.dot(axis, relative) for axis in axes)
        correction = work.join(work.sub(work.mul(self.cross_term, second), work.mul(self.second, first)),
                               work.sub(work.mul(self.cross_term, first), work.mul(self.first, second)))
        trial = work.add(self.shear, work.mul(correction, self.inverse))
        radius = work.mul(load, self.friction)
        squared = work.total(work.mul(trial, trial))
        outside = work.op('greater', squared, work.mul(radius, radius))
        inverse = work.own(emit_rsqrt(work.cx, work.choose(outside, squared, 1.)))
        projected = work.mul(trial, work.choose(outside, work.mul(radius, inverse), 1.))
        new = work.choose(self.solve, work.choose(work.positive(radius), projected, 0.), self.shear)
        delta = work.sub(new, self.shear)
        self.shear = new
        self.apply(pair, work.add(*(work.mul(axis, delta.cols(index)) for index, axis in enumerate(axes))))
        self.commit(pair)
        work.finish_sweep(start, self.load, self.shear)

    def trace(self):
        work = self.work
        residual = work.rotate(self.frame, self.relative(self.read(self.velocity)))
        work.cx.issue('sub', residual.cols(0), residual.cols(0), self.goal)
        return (self.arms, self.gap, self.response, self.tangent, self.goal, work.positive(self.load),
                work.join(self.load, self.shear), residual)


def emit(cx, fields, substeps, iterations):
    """Borrow input tiles and return history tiles in Binding order."""
    bodies, contacts, joints = (tile.shape[0] for tile in (fields.xpos, fields.valid, fields.joint_valid))
    sizes = [bodies] * 4 + [contacts] * 8 + [joints] * 7
    outputs = [cx.temp(size, substeps * prod(tail), nl.int32 if name.endswith('_active') else nl.float32)
               for size, (name, tail) in zip(sizes, _TRACE.items(), strict=True)]
    work = _Work(cx)
    work.zero = work.op('fill', fields.timestep, 0.)
    duration = work.op('scale', fields.timestep, 1. / substeps)
    inv_dt = work.own(emit_recip(cx, duration))
    velocity = work.join(fields.linear, fields.angular)
    displacement = work.op('fill', fields.xpos, 0.)
    position, quat = fields.xpos, fields.xquat
    initial, closed = [None] * contacts, [work.zero] * contacts

    def store(step, start, values, slot=None):
        for index, value in enumerate(values, start):
            width = value.shape[1]
            dst = outputs[index].cols(step * width, width)
            cx.issue('copy', dst if slot is None else dst.rows(slot, 1), value)

    def row(names, slot):
        return SimpleNamespace(**{name: getattr(fields, name).rows(slot, 1) for name in names})

    for step in range(substeps):
        matrix = work.own(_math.emit_quat_to_mat(cx, quat))
        contact_rows, joint_rows = [], []
        for slot in range(contacts):
            data = row(_CONTACT, slot)
            contact = _Contact(work, fields, data.body, data.valid, velocity)
            initial[slot], closed[slot] = contact.prepare(data, displacement, matrix, duration, inv_dt,
                                                         initial[slot], closed[slot])
            contact_rows.append(contact)
        for slot in range(joints):
            data = row(_JOINT, slot)
            joint = _Joint(work, fields, data.joint_body, data.joint_valid, velocity)
            joint.prepare(data, position, matrix, inv_dt)
            joint_rows.append(joint)
        for _ in range(iterations):
            for constraint in (*joint_rows, *contact_rows):
                constraint.sweep()
        for slot, contact in enumerate(contact_rows):
            store(step, 4, contact.trace(), slot)
        for slot, joint in enumerate(joint_rows):
            store(step, 12, joint.trace(), slot)
        linear, angular = velocity.cols(0, 3), velocity.cols(3, 3)
        displacement = work.add(displacement, work.mul(duration, linear))
        position = work.add(fields.xpos, displacement)
        axis, speed = emit_normalize3(cx, angular)
        turn = work.own(_math.emit_axis_angle_to_quat(cx, work.own(axis), work.mul(work.own(speed), duration)))
        rotated = work.own(_math.emit_quat_mul(cx, turn, quat))
        quat = work.choose(work.positive(speed), work.own(_math._normalize_quat(cx, rotated)), quat)
        store(step, 0, (position, quat, linear, angular))
        work.keep(work.zero, duration, inv_dt, velocity, displacement, position, quat, *initial, *closed)
    work.keep()
    return outputs


def build(nbody, ncontact, njoint, substeps, iterations, G=1):
    """Specialize capacities and sweep counts only; pair ids remain runtime inputs."""
    if any(isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1
           for count in (nbody, ncontact, njoint, substeps, iterations)):
        raise ValueError('expected positive capacities and sweep counts')
    cx = _conv.Context(G)
    inputs = {}
    for size, group in ((nbody, _BODY), (ncontact, _CONTACT), (njoint, _JOINT), (1, {'timestep': 1})):
        for name, width in group.items():
            inputs[name] = cx.temp(size, width, nl.int32 if name in _INTEGER else nl.float32)
    ports = tuple(tile.slot for tile in emit(cx, SimpleNamespace(**inputs), substeps, iterations))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(ports)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
               restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid, beta,
               max_impulse, timestep):
        args = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
                restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid, beta,
                max_impulse, timestep)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _convex.execute_ops(slots, ops)
        outputs = []
        for port in ports:
            output = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes)


def pack(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
         joint_body, local_anchor, local_axis, target, side, joint_valid, timestep, substeps, iterations,
         beta=1, max_impulse=np.inf, restitution=0, threshold=0):
    """Validate tensor ports and broadcast scalar parameters, with one disabled row for empty tables."""
    arguments = locals().copy()
    nenv, nbody = xpos.shape[:2]
    if any(value.dtype != np.float32 for value in (xpos, xquat, linear, angular, inv_mass, inv_inertia,
                                                    anchor, frame, gap0, local_anchor, local_axis)):
        raise TypeError('expected float32 state and geometry')
    if np.ndim(timestep) or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    for ids, mask in ((body, valid), (joint_body, joint_valid)):
        if mask.dtype != np.bool_ or ids.dtype.kind not in 'iu' or ids.shape != (*mask.shape, 2):
            raise ValueError('expected boolean masks and integer body pairs')
        active = ids[mask]
        if any(not (0 <= first < nbody and 0 <= second < nbody and first != second) for first, second in active):
            raise ValueError('expected distinct in-range bodies')
    limits = np.broadcast_to(side, joint_valid.shape)
    caps = np.broadcast_to(max_impulse, joint_valid.shape)
    for limit, cap, enabled in zip(limits.flat, caps.flat, joint_valid.flat, strict=True):
        if enabled and (limit not in (-1, 0, 1) or not cap >= 0):
            raise ValueError('invalid joint side or impulse cap')
    for group, mask in ((_CONTACT, valid), (_JOINT, joint_valid)):
        for name, width in group.items():
            if width == 1:
                arguments[name] = np.broadcast_to(arguments[name], mask.shape)
            if not mask.shape[1]:
                arguments[name] = np.zeros((nenv, 1, width), np.int32 if name in _INTEGER else np.float32)
    arguments['timestep'] = np.full(nenv, timestep, np.float32)
    return SimpleNamespace(nenv=nenv, ncontact=valid.shape[1], njoint=joint_valid.shape[1], **arguments)


def unpack(data, batches):
    """Restore logical time, endpoint and component axes after trimming the physical batch."""
    sizes = [data.xpos.shape[1]] * 4 + [data.ncontact] * 8 + [data.njoint] * 7
    results = []
    for index, (name, tail) in enumerate(_TRACE.items()):
        shape = (data.nenv, sizes[index], data.substeps, *tail)
        dtype = np.bool_ if name.endswith('_active') else np.float32
        if not data.nenv or not sizes[index]:
            results.append(np.empty(shape, dtype))
        else:
            physical = np.concatenate([batch[index] for batch in batches])
            results.append(physical.reshape(-1, *shape[1:])[:data.nenv].astype(dtype, copy=False))
    return ContactJointTrace(*results)


def tgs_contact_joint(*args, G=1, **kwargs):
    data = pack(*args, **kwargs)
    kernel = build(data.xpos.shape[1], max(1, data.ncontact), max(1, data.njoint), data.substeps, data.iterations, G)
    return unpack(data, [kernel.simulate_batch(*batch) for batch in kernel.batches(data)])
