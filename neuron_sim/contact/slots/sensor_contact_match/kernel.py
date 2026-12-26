"""Build-time contact membership; lower the fused stream with execute_ops."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import ObjType


def _slot_row(cx, source, geom_id=None):
    """Read one strided column as [1,K]; wide IDs need an exact XOR before comparison."""
    count, _ = source.shape
    _, groups, height, width = cx.shapes[source.slot]
    pitch = height * width
    offset = source.first * width + source.col
    pattern = ((groups * pitch, 128), (pitch, groups), (1, 1), (width, count))
    dest = cx.temp(1, count)
    descriptor = (source.slot, offset, pattern)
    if geom_id is not None and abs(geom_id) >= 2**24:
        bits = cx.temp(1, count, nl.int32)
        cx.ops.append(('contact_xor', bits.ref(), descriptor, geom_id))
        cx.ops.append(('contact_eq_zero', dest.ref(), bits.ref(), None))
        cx.instructions['Vector'] += 2
        cx.release(bits)
    else:
        cx.ops.append(('contact_row', dest.ref(), descriptor, geom_id))
        cx.instructions['Vector'] += 1
    return dest


def _pieces(geom_source, geom_id):
    """The model geom ids a GEOM sensor id stands for: the pieces of its source geom when ``geom_source``
    (the ``geom_source`` table of a model with decomposed meshes) is given, else ``(geom_id,)``."""
    geom_id = int(geom_id)
    if geom_source is None:
        return (geom_id,)
    source = np.asarray(geom_source)
    if not 0 <= geom_id < source.size:
        return (geom_id,)
    return tuple(int(piece) for piece in np.flatnonzero(source == source[geom_id]))


def _any_row(cx, source, ids):
    """Read one strided column as a 0/1 [1,K] row that is 1 where it equals any of ``ids``."""
    mask = _slot_row(cx, source, ids[0])
    for geom_id in ids[1:]:
        other = _slot_row(cx, source, geom_id)
        cx.issue('copy_if', mask, other, other)
        cx.release(other)
    return mask


def execute_ops(slots, ops, lower=_conv.execute_ops):
    """Lower contact slot reads and delegate the rest of the caller's stream."""
    for op, dst, left, right in ops:
        if op in ('contact_row', 'contact_xor'):
            index, offset, pattern = left
            source = slots[index].ap(pattern=pattern, offset=offset)
            dest = _conv._view(slots, dst)
            if op == 'contact_xor':
                nisa.tensor_scalar(dst=dest, data=source, op0=nl.bitwise_xor, operand0=right, engine=nisa.vector_engine)
            elif right is None:
                nisa.tensor_copy(dst=dest, src=source, engine=nisa.vector_engine)
            else:
                nisa.tensor_scalar(dst=dest, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'contact_eq_zero':
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left), op0=nl.equal,
                               operand0=0, engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dst, left, right),))


def emit(cx, sensors, contact_geom, valid, geom_source=None):
    """Borrow int32 [K,2] and 0/1 [K,1]; return an owned float32 0/1 [S,K] tile.

    ``geom_source`` is the ``geom_source`` table of a model with decomposed meshes: a GEOM sensor id then
    matches a slot on any piece of its source geom. ``None`` (the default) compares the ids as they are.
    """
    count, width = contact_geom.shape
    if width != 2 or valid.shape != (count, 1) or cx.dtypes[contact_geom.slot] != nl.int32:
        raise ValueError('expected int32 contact_geom[K,2] and valid[K,1]')
    rows = []
    for obj, objid, ref, refid in zip(sensors.sensor_objtype, sensors.sensor_objid,
                                      sensors.sensor_reftype, sensors.sensor_refid, strict=True):
        if obj not in (ObjType.GEOM, ObjType.UNKNOWN) or ref not in (ObjType.GEOM, ObjType.UNKNOWN):
            raise ValueError('contact geometry matching supports only GEOM and UNKNOWN')
        rows.append(tuple(_pieces(geom_source, value) for kind, value in ((obj, objid), (ref, refid))
                          if kind == ObjType.GEOM))

    output = cx.temp(len(rows), count)
    if not rows or not count:
        return output
    active = _slot_row(cx, valid)
    first, second = contact_geom.cols(0), contact_geom.cols(1)
    for index, ids in enumerate(rows):
        dest = output.rows(index, 1)
        if not ids:
            cx.issue('copy', dest, active)
            continue
        forward, reverse = _any_row(cx, first, ids[0]), _any_row(cx, second, ids[0])
        if len(ids) == 2 and ids[0] == ids[1]:
            cx.issue('mul', forward, forward, reverse)
        else:
            if len(ids) == 2:
                for mask, endpoint in ((forward, second), (reverse, first)):
                    other = _any_row(cx, endpoint, ids[1])
                    cx.issue('mul', mask, mask, other)
                    cx.release(other)
            cx.issue('copy_if', forward, reverse, reverse)
        cx.issue('mul', dest, forward, active)
        cx.release(reverse)
        cx.release(forward)
    cx.release(active)
    return output
