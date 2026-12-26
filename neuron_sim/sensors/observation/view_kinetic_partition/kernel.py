"""Runtime set-wise kinetic decomposition, with independent symmetric Jacobi fits."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.actuation.pd.pd_rank_adaptation.kernel import _scratch
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_mat_vec
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('view_kinetic_partition',
                  ('xipos', 'velocity', 'omega', 'body_mass', 'body_inertia', 'membership', 'dynamic'),
                  ('mass', 'center', 'center_velocity', 'inertia', 'angular_momentum', 'rank',
                   'angular_velocity', 'total', 'translational', 'rotational', 'internal'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_WIDTHS = (1, 3, 3, 9, 3, 1, 3, 1, 1, 1, 1)


def _expand(cx, source, *, bodies=False):
    """Broadcast body rows over sets or set rows over bodies, in S,B order."""
    nset, nbody = cx.fields['mass'].shape[0], cx.fields['body_mass'].shape[0]
    width = source.shape[1]
    result = cx.temp(nset * nbody, width)
    for col in range(width):
        pitch = cx.shapes[source.slot][-1]
        strides = (0, pitch) if bodies else (pitch, 0)
        src = _chol._pattern(cx, source.cols(col), nset, nbody, *strides)
        dst = _chol._pattern(cx, result.cols(col), nset, nbody, nbody * width, width)
        _chol._binary(cx, 'expand', dst, src, None)
    return result


def _reduce(cx, source, kind='sum'):
    nset, nbody = cx.fields['mass'].shape[0], cx.fields['body_mass'].shape[0]
    width = source.shape[1]
    result = cx.temp(nset, width)
    pitch = cx.shapes[source.slot][-1]
    for col in range(width):
        src = _chol._pattern(cx, source.cols(col), nset, nbody, nbody * pitch, pitch)
        dst = _chol._pattern(cx, result.cols(col), nset, 1, width, 1)
        _chol._binary(cx, kind, dst, src, None)
    return result


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'expand':
            nisa.tensor_copy(dst=_chol._ap(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        elif op in ('sum', 'min'):
            nisa.tensor_reduce(dst=_chol._ap(slots, dst), data=_chol._ap(slots, left), axis=(3,),
                               op=nl.add if op == 'sum' else nl.min, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dst, left, right),))


def _masked(cx, field, mask, fill=0.):
    result = cx.temp(*field.shape)
    cx.issue('fill', result, result, fill)
    for col in range(field.shape[1]):
        cx.issue('copy_if', result.cols(col), field.cols(col), mask)
    return result


def _center(cx, values, active, weights, inverse, output):
    op = cx.binary
    centered = cx.temp(*values.shape)
    with _scratch(cx):
        minimum = _reduce(cx, _masked(cx, values, active, float('inf')), 'min')
        origin = _masked(cx, minimum, op('greater', inverse, op('fill', inverse, 0.)))
        local = _masked(cx, op('sub', values, _expand(cx, origin)), active)
        for col in range(3):
            moment = _reduce(cx, op('mul', weights, local.cols(col)))
            offset = op('mul', moment, inverse)
            cx.issue('add', output.cols(col), origin.cols(col), offset)
            delta = op('sub', local.cols(col), _expand(cx, offset))
            cx.issue('copy', centered.cols(col), cx.select(active, delta, 0.))
    return centered


def _rotate(cx, matrix, axes, scale, first, second, other):
    """Annihilate one off-diagonal element using the smaller Jacobi angle."""
    op = cx.binary
    left, right = matrix[first][first], matrix[second][second]
    off = matrix[first][second]
    gap = op('mul', op('sub', left, right), scale)
    cross = op('scale', op('mul', off, scale), 2.)
    norm = op('add', op('mul', gap), op('mul', cross))
    active = op('greater', op('mul', cross), op('fill', cross, 0.))
    radius = op('mul', norm, emit_rsqrt(cx, cx.select(active, norm, 1.)))
    denom = op('add', op('abs', gap), radius)
    signed = cx.select(op('lt', gap, 0.), op('neg', cross), cross)
    tangent = op('mul', signed, emit_recip_or(cx, denom, active, 0.))
    shift = op('mul', off, tangent)
    cx.issue('add', left, left, shift)
    cx.issue('sub', right, right, shift)
    cx.issue('fill', off, off, 0.)
    cosine = cx.select(active, emit_rsqrt(cx, op('offset', op('mul', tangent), 1.)), 1.)
    sine = op('mul', tangent, cosine)
    for row in (matrix[other], *axes):
        old, new = row[first], row[second]
        rotated = op('add', op('mul', cosine, old), op('mul', sine, new))
        cx.issue('sub', new, op('mul', cosine, new), op('mul', sine, old))
        cx.issue('copy', old, rotated)


def _largest(cx, values):
    largest = values[0]
    for value in values[1:]:
        largest = cx.select(cx.binary('greater', value, largest), value, largest)
    return largest


def _fit(cx):
    fields, op = cx.fields, cx.binary
    central, momentum = fields['inertia'], fields['angular_momentum']
    fit, rank = fields['angular_velocity'], fields['rank']
    work = op('copy', central)
    matrix = [[work.cols(3 * min(row, col) + max(row, col)) for col in range(3)] for row in range(3)]
    axes = [[op('fill', rank, float(row == col)) for col in range(3)] for row in range(3)]
    values = [matrix[index][index] for index in range(3)]
    peak = _largest(cx, values)
    scale = emit_recip_or(cx, peak, op('greater', peak, op('fill', peak, 0.)), 0.)
    for _ in range(4):
        for pair in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            with _scratch(cx):
                _rotate(cx, matrix, axes, scale, *pair)
    cutoff = op('scale', _largest(cx, values), 3 * 2.**-23)
    cx.issue('fill', rank, rank, 0.)
    cx.issue('fill', fit, fit, 0.)
    for index, value in enumerate(values):
        with _scratch(cx):
            keep = op('greater', value, cutoff)
            cx.issue('add', rank, rank, keep)
            axis = cx.temp(*fit.shape)
            for col in range(3):
                cx.issue('copy', axis.cols(col), axes[col][index])
            amplitude = op('mul', emit_dot3(cx, axis, momentum), emit_recip_or(cx, value, keep, 0.))
            for col in range(3):
                cx.issue('add', fit.cols(col), fit.cols(col), op('mul', amplitude, axis.cols(col)))


def emit(cx, model, constants):
    with _scratch(cx):
        _partition(cx)


def _partition(cx):
    fields, op = cx.fields, cx.binary
    mass = _expand(cx, fields['body_mass'], bodies=True)
    eligible = op('mul', fields['membership'], _expand(cx, fields['dynamic'], bodies=True))
    active = op('mul', eligible, op('greater', mass, op('fill', mass, 0.)))
    weights = cx.select(active, mass, 0.)
    total = fields['mass']
    cx.issue('copy', total, _reduce(cx, weights))
    inverse = emit_recip_or(cx, total, op('greater', total, op('fill', total, 0.)), 0.)

    def members(name):
        expanded = _expand(cx, fields[name], bodies=True)
        selected = _masked(cx, expanded, active)
        cx.release(expanded)
        return selected

    position, speed, spin, tensor = map(members, ('xipos', 'velocity', 'omega', 'body_inertia'))
    radius = _center(cx, position, active, weights, inverse, fields['center'])
    relative = _center(cx, speed, active, weights, inverse, fields['center_velocity'])
    intrinsic = emit_mat_vec(cx, tensor, spin)
    with _scratch(cx):
        weighted = cx.temp(*relative.shape)
        for col in range(3):
            cx.issue('mul', weighted.cols(col), relative.cols(col), weights)
        orbital = emit_cross(cx, radius, weighted)
        cx.issue('copy', fields['angular_momentum'], _reduce(cx, op('add', orbital, intrinsic)))
    with _scratch(cx):
        central = _reduce(cx, tensor)
        moment = {}
        for row in range(3):
            for col in range(row, 3):
                entry = cx.temp(*total.shape)
                with _scratch(cx):
                    weighted = op('mul', weights, radius.cols(col))
                    product = op('mul', radius.cols(row), weighted)
                    forward = _reduce(cx, product)
                    if row == col:
                        cx.issue('copy', entry, forward)
                    else:
                        reverse = _reduce(cx, op('mul', radius.cols(col), op('mul', weights, radius.cols(row))))
                        cx.issue('scale', entry, op('add', forward, reverse), .5)
                moment[row, col] = entry
        trace = op('add', op('add', moment[0, 0], moment[1, 1]), moment[2, 2])
        for (row, col), value in moment.items():
            parallel = op('sub', trace, value) if row == col else op('neg', value)
            entry = fields['inertia'].cols(3 * row + col)
            cx.issue('add', entry, central.cols(3 * row + col), parallel)
            if row != col:
                cx.issue('copy', fields['inertia'].cols(3 * col + row), entry)
    with _scratch(cx):
        _fit(cx)
    fit, mean = fields['angular_velocity'], fields['center_velocity']
    cx.issue('scale', fields['translational'], op('mul', total, emit_dot3(cx, mean, mean)), .5)
    cx.issue('scale', fields['rotational'], emit_dot3(cx, fit, fields['angular_momentum']), .5)
    rotation = _expand(cx, fit)
    residual = op('sub', relative, emit_cross(cx, rotation, radius))
    slip = op('sub', spin, rotation)
    for name, linear, angular, impulse in (('total', speed, spin, intrinsic),
                                           ('internal', residual, slip, emit_mat_vec(cx, tensor, slip))):
        body = op('add', op('mul', weights, emit_dot3(cx, linear, linear)), emit_dot3(cx, angular, impulse))
        cx.issue('scale', fields[name], _reduce(cx, body), .5)


def build(m=None, G=1, *, nbody=None, nset=None):
    if m is not None:
        nbody = m.nbody if nbody is None else nbody
        nset = m.nset if nset is None else nset
        return m.cache((__name__, G, nbody, nset), lambda: build(G=G, nbody=nbody, nset=nset))
    if any(type(size) is not int or size < 1 for size in (nbody, nset)):
        raise ValueError('expected positive static nbody and nset')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 3, 3, 1, 9, 1, 1), strict=True):
        cx.fields[name] = cx.temp(nbody * nset if name == 'membership' else nbody, width)
    for name, width in zip(BINDING.writes, _WIDTHS, strict=True):
        cx.fields[name] = cx.temp(nset, width)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple((cx.fields[name].slot, name == 'rank') for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xipos, velocity, omega, body_mass, body_inertia, membership, dynamic):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xipos, velocity, omega, body_mass, body_inertia, membership, dynamic)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index, integer in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.int32 if integer else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)])


def bind(xipos, velocity, omega, mass, inertia, membership, dynamic):
    """Package a standalone snapshot, keeping body and set fields distinct."""
    nenv, nset, nbody = membership.shape
    batch = (nenv, nbody)
    if any(field.dtype != np.float32 for field in (xipos, velocity, omega, mass, inertia)):
        raise TypeError('expected float32 inputs')
    if membership.dtype != np.bool_ or dynamic.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if any(field.shape != (*batch, 3) for field in (xipos, velocity, omega)) or inertia.shape != (*batch, 3, 3):
        raise ValueError('incompatible body states')
    if any(field.shape not in (batch, (nbody,)) for field in (mass, dynamic)):
        raise ValueError('incompatible body fields')
    if np.any(~np.isfinite(mass) | (mass < 0)):
        raise ValueError('expected finite nonnegative mass')
    fields = dict(xipos=xipos, velocity=velocity, omega=omega, body_mass=np.broadcast_to(mass, batch),
                  body_inertia=inertia, membership=membership, dynamic=np.broadcast_to(dynamic, batch))
    for name, width in zip(BINDING.writes, _WIDTHS, strict=True):
        tail = (3, 3) if width == 9 else ((3,) if width == 3 else ())
        fields[name] = np.empty((nenv, nset, *tail), np.int32 if name == 'rank' else np.float32)
    return _Data(nenv, np.float32, **fields)
