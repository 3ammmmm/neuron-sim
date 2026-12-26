"""Static transmission groups lowered to resident actuator length and moment tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.actuation.core.transmission.static import BINDING, tables
from neuron_sim.types import JointType, TrnType


def _constant(cx, values):
    tile = cx.temp(1, len(values))
    for col, value in enumerate(values):
        part = tile.cols(col)
        cx.issue('fill', part, part, float(value))
    return tile


def _residual(cx, value, left, right):
    """Compute value-left*right near cancellation without rounding the product first."""
    high = cx.binary('mask_bits', left, 0xfffff000)
    other = cx.binary('mask_bits', right, 0xfffff000)
    low = cx.binary('sub', left, high)
    tail = cx.binary('sub', right, other)
    product = cx.binary('mul', high, other)
    result = cx.binary('sub', value, product)
    for first, second in ((high, tail), (low, other), (low, tail)):
        cx.issue('mul', product, first, second)
        cx.issue('sub', result, result, product)
    math._release(cx, high, low, other, tail, product)
    return result


def _normalize(cx, quat):
    """Round the norm before division; parent-frame wrench rotation magnifies 1-ULP errors.

    Refine the rsqrt-based root using a split product, then bracket the midpoint:
    (lower + step/2)^2 exceeds lower^2 + lower*step by just step^2/4.
    The last residual correction divides each component by that rounded norm.
    """
    total = cx.temp(1, 1)
    math._products(cx, total, ((quat.cols(col), quat.cols(col)) for col in range(4)))
    tiny = cx.binary('lt', total, float.fromhex('0x1.4484bep-100'))
    one = _constant(cx, (1,))
    cx.issue('copy_if', total, one, tiny)
    inverse = emit_rsqrt(cx, total)
    root = cx.binary('mul', total, inverse)
    residual = _residual(cx, total, root, root)
    cx.issue('mul', residual, residual, inverse)
    cx.issue('scale', residual, residual, .5)
    cx.issue('add', root, root, residual)
    math._release(cx, residual, inverse)

    residual = _residual(cx, total, root, root)
    above = cx.binary('lt', residual, 0.)
    exponent = cx.binary('mask_bits', root, 0x7f800000)
    step = cx.binary('scale', exponent, 2.**-23)
    smaller = cx.binary('scale', step, .5)
    interior = cx.binary('greater', root, exponent)
    cx.issue('copy_if', smaller, step, interior)
    lower = cx.binary('sub', root, smaller)
    cx.issue('copy_if', root, lower, above)
    cx.issue('copy_if', step, smaller, above)
    math._release(cx, above, smaller, interior, lower, exponent, residual)
    residual = _residual(cx, total, root, root)
    threshold = cx.binary('mul', root, step)
    round_up = cx.binary('greater', residual, threshold)
    upper = cx.binary('add', root, step)
    cx.issue('copy_if', root, upper, round_up)
    math._release(cx, total, residual, threshold, step, round_up, upper)

    inverse = emit_recip(cx, root)
    unit = cx.temp(1, 4)
    for col in range(4):
        part = unit.cols(col)
        cx.issue('mul', part, quat.cols(col), inverse)
        error = _residual(cx, quat.cols(col), part, root)
        cx.issue('mul', error, error, inverse)
        cx.issue('add', part, part, error)
        cx.issue('fill', one, one, float(col == 0))
        cx.issue('copy_if', part, one, tiny)
        cx.release(error)
    math._release(cx, root, inverse, one, tiny)
    return unit


def _joint(cx, kind, parent, qstart, start, gear, length, row):
    if kind in (JointType.SLIDE, JointType.HINGE):
        cx.issue('scale', length, cx.fields['qpos'].cols(qstart), float(gear[0]))
        cx.issue('fill', row.cols(start), row.cols(start), float(gear[0]))
        return
    free = kind == JointType.FREE
    offset = 3 if free else 0
    if free:
        for col in range(3):
            cx.issue('fill', row.cols(start + col), row.cols(start + col), float(gear[col]))
    axis = _constant(cx, gear[offset:offset + 3])
    if parent or not free:
        quat = _normalize(cx, cx.fields['qpos'].cols(qstart + offset, 4))
        if parent:
            inverse = math.emit_quat_inv(cx, quat)
            rotated = math.emit_rotate(cx, axis, inverse)
            math._release(cx, axis, inverse)
            axis = rotated
        if not free:
            identity = _constant(cx, (1, 0, 0, 0))
            rotation = math.emit_quat_sub(cx, quat, identity)
            projection = math.emit_dot3(cx, rotation, axis)
            cx.issue('copy', length, projection)
            math._release(cx, rotation, identity, projection)
        cx.release(quat)
    cx.issue('copy', row.cols(start + offset, 3), axis)
    cx.release(axis)


def _site(cx, model, site, ref, gear, allowed, length, row):
    fields = cx.fields
    body = int(model.site_bodyid[site])
    relative = ref >= 0
    point = fields['site_xpos'].rows(site, 1)
    frame = fields['site_xmat'].rows(ref if relative else site, 1)
    linear = _constant(cx, gear[:3])
    angular = _constant(cx, gear[3:])
    if relative:
        refbody = int(model.site_bodyid[ref])
        refpoint = fields['site_xpos'].rows(ref, 1)
        delta = cx.binary('sub', point, refpoint)
        local = math.emit_mat_t_vec(cx, frame, delta)
        position = math.emit_dot3(cx, local, linear)
        math._release(cx, delta, local)

        def orientation(index, owner):
            fixed = _constant(cx, model.site_quat[index])
            world = math.emit_quat_mul(cx, fields['xquat'].rows(owner, 1), fixed)
            cx.release(fixed)
            return world

        target = orientation(site, body)
        reference = orientation(ref, refbody)
        rotation = math.emit_quat_sub(cx, target, reference)
        projection = math.emit_dot3(cx, rotation, angular)
        cx.issue('add', length, position, projection)
        math._release(cx, target, reference, rotation, projection, position)
    if model.nv:
        motion = fields['cdof']
        com = fields['subtree_com']
        jac = math.emit_site_jac(cx, model, motion, com, point, (body,))
        if relative:
            refjac = math.emit_site_jac(cx, model, motion, com, refpoint, (refbody,))
            cx.issue('sub', jac, jac, refjac)
            cx.release(refjac)
        force = math.emit_mat_vec(cx, frame, linear)
        torque = math.emit_mat_vec(cx, frame, angular)
        mask = body_dof_mask(model)
        for dof in range(model.nv):
            primary = bool(mask[body, dof])
            secondary = relative and bool(mask[refbody, dof])
            if not allowed[dof] or not (primary or secondary):
                continue
            part = row.cols(dof)
            translation = math.emit_dot3(cx, jac.rows(dof, 1), force)
            if primary != secondary:
                spin = math.emit_dot3(cx, motion.rows(dof, 1).cols(0, 3), torque)
                cx.issue('add' if primary else 'sub', part, translation, spin)
                cx.release(spin)
            else:
                cx.issue('copy', part, translation)
            cx.release(translation)
        math._release(cx, jac, force, torque)
    math._release(cx, linear, angular)


def emit(cx, model, constants):
    """Write resident outputs. qpos is (1,nq); scalar output rows have width one."""
    groups, allowed = tables(model)
    for name in BINDING.writes:
        if name in cx.fields:
            field = cx.fields[name]
            cx.issue('fill', field, field, 0.)
    for trn, kind, _, ids, targets, qids, dofs in groups:
        for index, actuator in enumerate(ids):
            actuator = int(actuator)
            target = int(targets[index])
            gear = model.actuator_gear[actuator]
            length = cx.fields['actuator_length'].rows(actuator, 1)
            row = cx.fields['actuator_moment'].rows(actuator, 1) if model.nv else None
            if trn == TrnType.SITE:
                _site(cx, model, target, int(model.actuator_trnid[actuator, 1]), gear, allowed[actuator], length, row)
            elif trn == TrnType.TENDON:
                cx.issue('scale', length, cx.fields['ten_length'].rows(target, 1), float(gear[0]))
                if model.nv:
                    cx.issue('scale', row, cx.fields['ten_J'].rows(target, 1), float(gear[0]))
            else:
                _joint(cx, kind, trn == TrnType.JOINTINPARENT, int(qids[index, 0]), int(dofs[index, 0]),
                       gear, length, row)


def _build(model, group):
    cx = conv.Context(group)
    groups, _ = tables(model)
    types = {entry[0] for entry in groups}
    site = TrnType.SITE in types
    tendon = TrnType.TENDON in types
    shapes = ((1, model.nq), (model.ntendon, 1), (model.ntendon, model.nv), (model.nsite, 3),
              (model.nsite, 9), (model.nbody, 4), (model.nv, 6), (model.nbody, 3))
    needed = (bool(types & {TrnType.JOINT, TrnType.JOINTINPARENT}), tendon, tendon, site, site,
              any(entry[0] == TrnType.SITE and not entry[2] for entry in groups), site, site)
    for name, (rows, width), used in zip(BINDING.reads, shapes, needed, strict=True):
        if used and rows and width:
            cx.fields[name] = cx.temp(rows, width)
    inputs = tuple(cx.fields)
    for name, width in zip(BINDING.writes, (1, model.nv), strict=True):
        if model.nu and width:
            cx.fields[name] = cx.temp(model.nu, width)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, model, {})
    slotspec, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    external = dict(zip(BINDING.reads, ((model.nq,), (model.ntendon,), (model.ntendon, model.nv), (model.nsite, 3),
                                       (model.nsite, 3, 3), (model.nbody, 4), (model.nv, 6), (model.nbody, 3)),
                        strict=True))
    input_shapes = tuple((128, group, *external[name]) for name in inputs)
    output_shapes = tuple((128, group, model.nu) if name == 'actuator_length' else (128, group, model.nu, model.nv)
                          for name in outputs)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def transmission_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None,
                            seventh=None, eighth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth)
        slots = [nl.ndarray(slotspec[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(slotspec))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(slotspec[index]))
        conv.execute_ops(slots, ops)
        results = []
        for number in range(len(destinations)):
            index, shape = destinations[number], output_shapes[number]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            results.append(result)
        return tuple(results)

    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       transmission_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
