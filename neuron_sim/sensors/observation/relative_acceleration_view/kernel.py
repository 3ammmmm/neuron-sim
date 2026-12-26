"""Batched acceleration of body-fixed points in moving reference axes."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.observation.relative_observation.kernel import _ids
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('relative_acceleration_view',
                  ('xpos', 'xquat', 'linvel', 'angvel', 'linacc', 'angacc',
                   'ref_id', 'body_id', 'ref_point', 'body_point'),
                  ('rel_linacc', 'rel_angacc'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class RelativeAcceleration(NamedTuple):
    linacc: np.ndarray
    angacc: np.ndarray


def bind(xpos, xquat, linvel, angvel, linacc, angacc, ref_id, body_id, ref_point, body_point):
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xpos.dtype != np.float32:
        raise ValueError('expected float32 xpos (E, B, 3)')
    nenv, nbody, _ = xpos.shape
    for field, shape in ((xquat, (nenv, nbody, 4)), (linvel, xpos.shape), (angvel, xpos.shape),
                         (linacc, xpos.shape), (angacc, xpos.shape),
                         (ref_point, (nenv, 3)), (body_point, (nenv, 3))):
        if field.shape != shape or field.dtype != xpos.dtype:
            raise ValueError('inconsistent state or local point shape or precision')
    refs = _ids('ref_id', ref_id, -1, nbody, (nenv,))
    bodies = _ids('body_id', body_id, 0, nbody, (nenv,))
    return _Data(nenv, np.float32, xpos, xquat, linvel, angvel, linacc, angacc, refs, bodies,
                 ref_point, body_point, np.empty_like(ref_point), np.empty_like(body_point))


def _point_pair(cx):
    fields = cx.fields
    ids = cx.temp(2, 1, nl.int32)
    points = cx.temp(2, 3)
    for row, prefix in enumerate(('ref', 'body')):
        cx.issue('copy', ids.rows(row, 1), fields[prefix + '_id'])
        cx.issue('copy', points.rows(row, 1), fields[prefix + '_point'])
    present = cx.binary('ge', ids, 0)
    pair = gather.emit(cx, present, ids, *(fields[name] for name in BINDING.reads[:6]))
    cx.release(present)
    cx.release(ids)
    pos, quat, vel, omega, acc, alpha = pair
    world = cx.binary('lt', fields['ref_id'], 0)
    one = cx.binary('fill', world, 1.)
    cx.issue('copy_if', quat.rows(0, 1).cols(0), one, world)
    cx.release(one)
    cx.release(world)
    arm = _math.emit_rotate(cx, points, quat)
    cx.release(points)
    tangent = _math.emit_cross(cx, omega, arm)
    change = _math.emit_cross(cx, alpha, arm)
    normal = _math.emit_cross(cx, omega, tangent)
    cx.issue('add', change, change, normal)
    cx.issue('add', acc, acc, change)
    cx.issue('add', vel, vel, tangent)
    cx.issue('add', pos, pos, arm)
    for tile in (arm, tangent, change, normal):
        cx.release(tile)
    return pair


def emit(cx, model, constants=()):
    """Transport both derivatives from world axes using the reference in row zero."""
    pos, quat, vel, omega, acc, alpha = _point_pair(cx)
    spin, angular_acc = omega.rows(0, 1), alpha.rows(0, 1)

    def difference(pair):
        return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))

    def subtract_cross(dst, left, right, factor=1.):
        term = _math.emit_cross(cx, left, right)
        if factor != 1.:
            cx.issue('scale', term, term, factor)
        cx.issue('sub', dst, dst, term)
        cx.release(term)

    offset = difference(pos)
    cx.release(pos)
    relative_vel = difference(vel)
    cx.release(vel)
    transport = _math.emit_cross(cx, spin, offset)
    cx.issue('sub', relative_vel, relative_vel, transport)
    linear = difference(acc)
    cx.release(acc)
    subtract_cross(linear, angular_acc, offset)
    subtract_cross(linear, spin, transport)
    subtract_cross(linear, spin, relative_vel, 2.)
    for tile in (offset, transport, relative_vel):
        cx.release(tile)
    angular = difference(alpha)
    delta_spin = difference(omega)
    subtract_cross(angular, spin, delta_spin)
    for tile in (alpha, omega, delta_spin):
        cx.release(tile)

    ref, body = cx.fields['ref_id'], cx.fields['body_id']
    distinct = cx.binary('greater', ref, body)
    reverse = cx.binary('greater', body, ref)
    cx.issue('add', distinct, distinct, reverse)
    cx.release(reverse)
    inverse = _math.emit_quat_inv(cx, quat.rows(0, 1))
    cx.release(quat)
    out = cx.fields['rel_linacc']
    cx.issue('fill', out, out, 0.)
    for axis in range(3):
        cx.issue('copy_if', out.cols(axis), linear.cols(axis), distinct)
    cx.release(distinct)
    cx.release(linear)
    for vector, name in zip((out, angular), BINDING.writes, strict=True):
        local = _math.emit_rotate(cx, vector, inverse)
        cx.issue('copy', cx.fields[name], local)
        cx.release(local)
    cx.release(angular)
    cx.release(inverse)


def build(m, G=1):
    nbody = getattr(m, 'nbody', m)
    if nbody < 1:
        raise ValueError('a physical batch requires at least one body')
    cx = _conv.Context(G)
    for name in BINDING.reads[:6]:
        cx.fields[name] = cx.temp(nbody, 4 if name == 'xquat' else 3)
    for name in BINDING.reads[6:8]:
        cx.fields[name] = cx.temp(1, 1, nl.int32)
    for name in BINDING.reads[8:] + BINDING.writes:
        cx.fields[name] = cx.temp(1, 3)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(BINDING.writes)

    @nki.jit
    def kernel(xpos, xquat, linvel, angvel, linacc, angacc, ref_id, body_id, ref_point, body_point):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, linvel, angvel, linacc, angacc, ref_id, body_id, ref_point, body_point)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        gather.execute_ops(slots, ops)
        linear = nl.ndarray(shapes[10], nl.float32, buffer=nl.shared_hbm)
        angular = nl.ndarray(shapes[11], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=linear, src=slots[10])
        nisa.dma_copy(dst=angular, src=slots[11])
        return linear, angular

    inputs = (np.float32,) * 6 + (np.int32,) * 2 + (np.float32,) * 2
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:10], inputs)


def relative_acceleration_view(xpos, xquat, linvel, angvel, linacc, angacc, ref_id, body_id, ref_point, body_point):
    data = bind(xpos, xquat, linvel, angvel, linacc, angacc, ref_id, body_id, ref_point, body_point)
    if data.nenv:
        data = build(xpos.shape[1]).simulate(data)
    return RelativeAcceleration(data.rel_linacc, data.rel_angacc)
