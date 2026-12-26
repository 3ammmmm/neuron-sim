"""Straight spatial tendon armature forces on resident environment tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_motion_cross
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.support.static import body_dof_mask, quaternion_dofs
from neuron_sim.rigid.tendons.tendon_bias.static import BINDING, tables


def _at_point(cx, motion, offset):
    value = emit_cross(cx, motion.cols(0, 3), offset)
    cx.issue('add', value, value, motion.cols(3, 3))
    return value


def _pair(cx, model, start, end):
    fields = cx.fields
    bodies = model.site_bodyid[[start, end]]
    points = [fields['site_xpos'].rows(site, 1) for site in (start, end)]
    offsets = [cx.binary('sub', point, fields['subtree_com'].rows(int(model.body_rootid[body]), 1))
               for point, body in zip(points, bodies, strict=True)]
    velocities = [_at_point(cx, fields['cvel'].rows(int(body), 1), offset)
                  for body, offset in zip(bodies, offsets, strict=True)]
    delta = cx.binary('sub', points[1], points[0])
    unit, length = emit_normalize3(cx, delta)
    cx.release(delta)
    tiny_limit = cx.binary('fill', length, 1e-15)
    valid = cx.binary('greater', length, tiny_limit)
    inverse = emit_recip_or(cx, length, valid, 0.)
    for tile in (length, tiny_limit, valid):
        cx.release(tile)
    tangent = cx.binary('sub', velocities[1], velocities[0])
    parallel = emit_dot3(cx, unit, tangent)
    for axis in range(3):
        component = tangent.cols(axis)
        projected = cx.binary('mul', unit.cols(axis), parallel)
        cx.issue('sub', component, component, projected)
        cx.issue('mul', component, component, inverse)
        cx.release(projected)
    cx.release(parallel)
    cx.release(inverse)

    mask = body_dof_mask(model)[bodies]
    quaternion = quaternion_dofs(model)
    moment = cx.temp(model.nv, 1)
    cx.issue('fill', moment, moment, 0.)
    for index in np.flatnonzero(mask.any(axis=0)):
        dof = int(index)
        axis = fields['cdof'].rows(dof, 1)
        derivative = (emit_motion_cross(cx, fields['cvel'].rows(int(model.dof_bodyid[dof]), 1), axis)
                      if quaternion[dof] else fields['cdof_dot'].rows(dof, 1))
        differences = []
        for endpoint in range(2):
            if not mask[endpoint, dof]:
                continue
            jac = _at_point(cx, axis, offsets[endpoint])
            jacdot = _at_point(cx, derivative, offsets[endpoint])
            extra = emit_cross(cx, axis.cols(0, 3), velocities[endpoint])
            cx.issue('add', jacdot, jacdot, extra)
            cx.release(extra)
            if endpoint == 0:
                for tile in (jac, jacdot):
                    cx.issue('neg', tile, tile)
            if differences:
                for target, tile in zip(differences, (jac, jacdot), strict=True):
                    cx.issue('add', target, target, tile)
                    cx.release(tile)
            else:
                differences = [jac, jacdot]
        if quaternion[dof]:
            cx.release(derivative)
        first = emit_dot3(cx, differences[1], unit)
        second = emit_dot3(cx, differences[0], tangent)
        cx.issue('add', moment.rows(dof, 1), first, second)
        for tile in (*differences, first, second):
            cx.release(tile)
    for tile in (*offsets, *velocities, unit, tangent):
        cx.release(tile)
    return moment


def emit(cx, model, constants):
    """Consume resident inputs; rebind qfrc_bias without overwriting its input slot."""
    model = model.cast(np.float32)
    active, tendons, starts, ends, divisors = tables(model)
    if not len(tendons) or not model.nv:
        return
    bias = cx.fields['qfrc_bias']
    total = cx.binary('fill', bias, 0.)
    previous = moment = None
    for tendon in active:
        pairs = np.flatnonzero(tendons == tendon)
        if not len(pairs):
            continue
        row = cx.temp(model.nv, 1)
        cx.issue('fill', row, row, 0.)
        for pair in pairs:
            sites = int(starts[pair]), int(ends[pair])
            if sites != previous:
                if moment is not None:
                    cx.release(moment)
                moment = _pair(cx, model, *sites)
                previous = sites
            if divisors[pair] == 1:
                cx.issue('add', row, row, moment)
            else:
                weighted = cx.binary('scale', moment, float(1. / divisors[pair]))
                cx.issue('add', row, row, weighted)
                cx.release(weighted)
        cx.issue('mul', row, row, cx.fields['qvel'])
        coef = cx.binary('copy', row.rows(0, 1))
        for dof in range(1, model.nv):
            cx.issue('add', coef, coef, row.rows(dof, 1))
        cx.release(row)
        cx.issue('scale', coef, coef, float(model.tendon_armature[tendon]))
        jac = cx.fields['ten_J'].rows(int(tendon), 1)
        for dof in range(model.nv):
            term = cx.binary('mul', coef, jac.cols(dof))
            target = total.rows(dof, 1)
            cx.issue('add', target, target, term)
            cx.release(term)
        cx.release(coef)
    cx.release(moment)
    cx.issue('add', total, bias, total)
    cx.fields['qfrc_bias'] = total


@nki.jit
def _unchanged(bias):
    return bias


def _build(model, group):
    cx = conv.Context(group)
    bias_shape = (128, group, model.nv)
    if not len(tables(model)[1]) or not model.nv:
        if not model.nv:
            return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                               _unchanged, ((128, group, model.nbody, 3),), input_names=('subtree_com',),
                               output_names=('_empty',))
        return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                           _unchanged, (bias_shape,), input_names=('qfrc_bias',))
    sizes = ((model.nv, 1), (model.nv, 1), (model.ntendon, model.nv), (model.nbody, 6),
             (model.nv, 6), (model.nv, 6), (model.nsite, 3), (model.nbody, 3))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, model, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destination = cx.fields['qfrc_bias'].slot
    cx.instructions['DMA'] += len(sizes) + 1

    @nki.jit
    def kernel(bias, qvel, moment, cvel, cdof, cdof_dot, points, com):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, arg in enumerate((bias, qvel, moment, cvel, cdof, cdof_dot, points, com)):
            nisa.dma_copy(dst=slots[index], src=arg.reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        result = nl.ndarray(bias_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[destination].reshape(bias_shape))
        return result

    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       kernel, (bias_shape, bias_shape, *shapes[2:8]))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
