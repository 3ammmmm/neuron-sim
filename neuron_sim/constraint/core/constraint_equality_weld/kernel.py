"""Resident six-row weld blocks; standalone batches transfer only the family's outputs."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.core.constraint_equality_connect.kernel import _FamilyKernel as _FamilyKernel
from neuron_sim.constraint.core.constraint_equality_connect.kernel import family_kernel
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.constraint.core.constraint_equality_weld.static import BINDING, groups
from neuron_sim.types import ObjType


def _constant(cx, values):
    tile = cx.temp(1, len(values))
    for index, value in enumerate(values):
        dst = tile.cols(index)
        cx.issue('fill', dst, dst, float(value))
    return tile


def _endpoint(cx, model, body, site, anchor, rotation):
    fields = cx.fields
    if site is None:
        local = _constant(cx, anchor)
        point = _math.emit_mat_vec(cx, fields['xmat'].rows(body, 1), local)
        cx.release(local)
        cx.issue('add', point, point, fields['xpos'].rows(body, 1))
    else:
        point = cx.binary('copy', fields['site_xpos'].rows(site, 1))
        rotation = model.site_quat[site]
    world = fields['xquat'].rows(body, 1)
    if rotation is None:
        quat = cx.binary('copy', world)
    else:
        local = _constant(cx, rotation)
        quat = _math.emit_quat_mul(cx, world, local)
        cx.release(local)
    return point, quat


def _broadcast(cx, dst, row):
    cx.ops.append(('spread', dst.ref(), row.ref(), dst.shape[0]))
    cx.instructions['Vector'] += 1


def _spread(cx, quat, nv):
    dst = cx.temp(nv, 4)
    _broadcast(cx, dst, quat)
    return dst


def _jacobian(cx, model, dst, points, bodies, inverse, quat, scale, mask):
    pairs = [_efc_jac.emit_jac(cx, model, cx.fields['cdof'], cx.fields['subtree_com'], point, (body,))
             for point, body in zip(points, bodies, strict=True)]
    (linear, angular), (other_linear, other_angular) = pairs
    cx.issue('sub', linear, linear, other_linear)
    cx.issue('sub', angular, angular, other_angular)
    _math._release(cx, other_linear, other_angular)
    left = _spread(cx, inverse, model.nv)
    pure = _math.emit_quat_mul_axis(cx, left, angular)
    _math._release(cx, left, angular)
    right = _spread(cx, quat, model.nv)
    mapped = _math.emit_quat_mul(cx, pure, right)
    _math._release(cx, pure, right)
    vector = mapped.cols(1, 3)
    cx.issue('scale', vector, vector, .5 * scale)
    for axis in range(6):
        component = (linear if axis < 3 else vector).cols(axis % 3)
        cx.issue('mul_rows', component, component, mask)
        cx.ops.append(('jac_row', dst.rows(axis, 1).ref(), component.ref(), None))
        cx.instructions['Vector'] += 1
    _math._release(cx, linear, mapped)


def _weld(cx, model, kind, base, eq, obj1, obj2, body1, body2, weight):
    data = model.eq_data[eq]
    scale = float(data[10])
    site = kind == ObjType.SITE
    pos1, quat1 = _endpoint(cx, model, body1, obj1 if site else None, data[3:6], data[6:10])
    pos2, quat2 = _endpoint(cx, model, body2, obj2 if site else None, data[:3], None)
    inverse = _math.emit_quat_inv(cx, quat2)
    cx.release(quat2)
    mask = cx.binary('ge', cx.fields['eq_active'].rows(eq, 1), 1.)
    fields = {name: cx.fields[name].rows(base, 6) for name in BINDING.writes if name in cx.fields}
    if model.nv:
        _jacobian(cx, model, fields['efc_J'], (pos1, pos2), (body1, body2), inverse, quat1, scale, mask)
    delta = cx.binary('sub', pos1, pos2)
    _math._release(cx, pos1, pos2)
    error = _math.emit_quat_mul(cx, inverse, quat1)
    _math._release(cx, inverse, quat1)
    rotation = error.cols(1, 3)
    cx.issue('scale', rotation, rotation, scale)
    total = _math.emit_dot3(cx, delta, delta)
    angular = _math.emit_dot3(cx, rotation, rotation)
    cx.issue('add', total, total, angular)
    cx.release(angular)
    zero = cx.binary('le', total, 0.)
    one = _constant(cx, (1.,))
    safe = cx.select(zero, one, total)
    factor = emit_rsqrt(cx, safe)
    finite = cx.binary('lt', total, float('inf'))
    guarded = cx.select(finite, factor, 1.)
    cx.issue('mul', total, total, guarded)
    cx.issue('mul', total, total, mask)
    _math._release(cx, safe, zero, one, factor, finite, guarded)
    _broadcast(cx, fields['efc_active'], mask)
    _broadcast(cx, fields['efc_pos_imp'], total)
    for name, values in (('efc_solref', model.eq_solref[eq]), ('efc_solimp', model.eq_solimp[eq])):
        scaled = cx.temp(1, len(values))
        for index, value in enumerate(values):
            cx.issue('scale', scaled.cols(index), mask, float(value))
        _broadcast(cx, fields[name], scaled)
        cx.release(scaled)
    for axis in range(6):
        component = (delta if axis < 3 else rotation).cols(axis % 3)
        cx.issue('mul', fields['efc_pos'].rows(axis, 1), component, mask)
        cx.issue('scale', fields['efc_invweight'].rows(axis, 1), mask, float(weight[axis]))
    for name in ('efc_margin', 'efc_frictionloss'):
        cx.issue('fill', fields[name], fields[name], 0.)
    _math._release(cx, error, delta, total, mask)


def emit(cx, model, *, row_origin=0):
    """Update resident layout rows, relative to the caller's first resident row."""
    for kind, rows, ids, obj1, obj2, body1, body2, weights in groups(model):
        for index, eq in enumerate(ids):
            _weld(cx, model, kind, int(rows[index, 0]) - row_origin, int(eq), int(obj1[index]), int(obj2[index]),
                  int(body1[index]), int(body2[index]), weights[index])


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'spread':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).broadcast(2, right),
                             engine=nisa.vector_engine)
        elif op == 'jac_row':
            nisa.tensor_copy(dst=slots[dest[0]][:, :, dest[1], dest[3]:dest[4]],
                             src=slots[left[0]][:, :, left[1]:left[2], left[3]], engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _build(model, group):
    model = model.cast(np.float32)
    table = groups(model)
    rows = [int(row) for _, blocks, *_ in table for row in blocks.flat]
    start, count = min(rows, default=0), len(rows)
    cx = _conv.Context(group)
    sizes = ((model.nbody, 3), (model.nbody, 9), (model.nbody, 4), (model.nsite, 3),
             (model.nv, 6), (model.nbody, 3), (model.neq, 1))
    inputs = []
    for name, (length, width) in zip(BINDING.reads[:7], sizes, strict=True):
        if length and count:
            inputs.append(name)
            cx.fields[name] = cx.temp(length, width, nl.int32 if name == 'eq_active' else nl.float32)
    for name, width in zip(BINDING.writes, (model.nv, 1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        if count and width:
            cx.fields[name] = cx.temp(count, width, nl.int32 if name == 'efc_active' else nl.float32)
    emit(cx, model, row_origin=start)
    return family_kernel(model, BINDING, cx, inputs, start, count, execute_ops)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m, G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nbody={m.nbody}, neq={m.neq}, nv={m.nv}, G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
