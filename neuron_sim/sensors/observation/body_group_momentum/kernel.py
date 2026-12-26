"""Two resident reductions for overlapping, runtime-selected rigid body sets."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('body_group_momentum',
                  ('body_mass', 'body_inertia', 'xipos', 'xmat', 'body_linvel', 'angvel', 'membership'),
                  ('mass', 'com', 'linmom', 'linvel', 'angmom', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'relative':
            dst = _conv._view(slots, dest)
            bodies = _conv._view(slots, left).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            centers = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=bodies, data2=centers, op=nl.subtract, engine=nisa.vector_engine)
        else:
            _matvec.execute_ops(slots, ((op, dest, left, right),))


def _relative(cx, bodies, centers, weights=None):
    components = []
    for axis in range(3):
        delta = cx.temp(centers.shape[0], bodies.shape[0])
        cx.ops.append(('relative', delta.ref(), bodies.cols(axis).ref(), centers.cols(axis).ref()))
        cx.instructions['Vector'] += 1
        if weights is not None:
            cx.issue('mul', delta, delta, weights)
        components.append(delta)
    return components


def _weighted(cx, weights, vector, inverse=None):
    result = cx.temp(weights.shape[0], 3)
    for axis in range(3):
        total = _matvec.emit_jv(cx, weights, vector.cols(axis))
        if inverse is None:
            cx.issue('copy', result.cols(axis), total)
        else:
            cx.issue('mul', result.cols(axis), total, inverse)
        cx.release(total)
    return result


def emit(cx):
    mass, inertia, position, rotation, velocity, omega, members = (cx.fields[name] for name in BINDING.reads)
    groups = members.shape[0]
    mask = cx.binary('copy', members)
    weights = cx.binary('mul_rows', mask, mass)
    cx.release(mask)
    total = cx.temp(groups, 1)
    cx.issue('sum_cols', total, weights)
    valid = cx.temp(groups, 1, nl.int32)
    zero = cx.binary('fill', total, 0.)
    cx.issue('greater', valid, total, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, total, valid, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    center = _weighted(cx, weights, position, inverse)
    momentum = _weighted(cx, weights, velocity)
    mean = _math._scale(cx, inverse, momentum)
    cx.release(inverse)

    local = _math.emit_mat_t_vec(cx, rotation, omega)
    local_spin = _math.emit_mat_vec(cx, inertia, local)
    cx.release(local)
    spin = _math.emit_mat_vec(cx, rotation, local_spin)
    cx.release(local_spin)
    zero = cx.binary('fill', weights, 0.)
    active = cx.binary('greater', weights, zero)
    cx.release(zero)
    angular = _weighted(cx, active, spin)
    cx.release(active)
    cx.release(spin)

    offset = _relative(cx, position, center)
    relative = _relative(cx, velocity, mean, weights)
    cx.release(weights)
    orbital = cx.temp(groups, 1)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        first = cx.binary('mul', offset[head], relative[tail])
        second = cx.binary('mul', offset[tail], relative[head])
        cx.issue('sub', first, first, second)
        cx.release(second)
        cx.issue('sum_cols', orbital, first)
        cx.release(first)
        cx.issue('add', angular.cols(axis), angular.cols(axis), orbital)
    for tile in (*offset, *relative, orbital):
        cx.release(tile)
    return total, center, momentum, mean, angular, valid


def build(nbody, ngroup, G=1):
    if nbody < 1 or ngroup < 1:
        raise ValueError('expected positive body and group counts')
    cx = _conv.Context(G)
    cx.fields['body_mass'] = cx.temp(1, nbody)
    for name, width in zip(BINDING.reads[1:-1], (9, 3, 9, 3, 3), strict=True):
        cx.fields[name] = cx.temp(nbody, width)
    cx.fields['membership'] = cx.temp(ngroup, nbody, nl.int32)
    outputs = tuple(tile.slot for tile in emit(cx))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(body_mass, body_inertia, xipos, xmat, linvel, angvel, membership):
        inputs = (body_mass, body_inertia, xipos, xmat, linvel, angvel, membership)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], tuple(np.dtype(kind) for kind in types[:count]))


def bind(body_mass, body_inertia, xipos, xmat, linvel, angvel, membership):
    """Validate and expand shared inputs, without computing group quantities."""
    if xipos.ndim != 3 or xipos.shape[-1] != 3:
        raise ValueError('expected xipos of shape (E,B,3)')
    nenv, nbody, _ = xipos.shape
    if any(array.dtype != np.float32 for array in (body_mass, body_inertia, xipos, xmat, linvel, angvel)):
        raise TypeError('expected float32 body inputs')
    if xmat.shape != (*xipos.shape, 3) or linvel.shape != xipos.shape or angvel.shape != xipos.shape:
        raise ValueError('inconsistent body state shapes')
    if body_mass.shape not in ((nbody,), (nenv, nbody)) or not (np.isfinite(body_mass) & (body_mass >= 0)).all():
        raise ValueError('expected finite nonnegative mass per body')
    if body_inertia.shape not in ((nbody, 3, 3), xmat.shape):
        raise ValueError('expected full central inertia per body')
    if (membership.dtype != bool or membership.ndim not in (2, 3) or membership.shape[-1] != nbody
            or (membership.ndim == 3 and membership.shape[0] != nenv)):
        raise ValueError('expected boolean membership (G,B) or (E,G,B)')
    shape = (nenv, membership.shape[-2])
    outputs = {name: np.empty(shape if name in ('mass', 'valid') else (*shape, 3),
                              bool if name == 'valid' else np.float32) for name in BINDING.writes}
    return _Data(nenv, np.float32, np.broadcast_to(body_mass, (nenv, nbody)), np.broadcast_to(body_inertia, xmat.shape),
                 xipos, xmat, linvel, angvel, np.broadcast_to(membership, (*shape, nbody)), **outputs)


def body_group_momentum(body_mass, body_inertia, xipos, xmat, linvel, angvel, membership):
    data = bind(body_mass, body_inertia, xipos, xmat, linvel, angvel, membership)
    result = build(data.xipos.shape[1], data.membership.shape[1]).simulate(data)
    return {name: getattr(result, name) for name in BINDING.writes}
