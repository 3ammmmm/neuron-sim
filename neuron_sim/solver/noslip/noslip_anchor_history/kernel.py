"""Persistent no-slip contacts on standalone batched SBUF tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('noslip_anchor_history',
                  ('key', 'valid', 'pos', 'frame', 'xipos', 'xmat', 'cvel', 'inv_mass', 'inv_inertia',
                   'normal_impulse', 'friction', 'tangent_impulse', 'timestep', 'old_key', 'old_valid', 'old_anchor'),
                  ('source', 'drift', 'target', 'impulse', 'cvel', 'history_key', 'history_valid', 'anchor'))


class AnchorHistory(NamedTuple):
    contact_id: np.ndarray
    body_id: np.ndarray
    valid: np.ndarray
    anchor: np.ndarray


class AnchorStep(NamedTuple):
    source: np.ndarray
    drift: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    cvel: np.ndarray
    history: AnchorHistory


def _row(tile, index):
    return tile.rows(index, 1)


def _resident(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_scratch(cx, resident):
    for slot in _resident(cx) - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _copy_if(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _zeros(cx, rows, width, dtype=nl.float32):
    result = cx.temp(rows, width, dtype)
    cx.issue('fill', result, result, 0)
    return result


def _match(cx, key, other, valid):
    diff = cx.binary('sub', key, other)
    error = cx.binary('abs', diff)
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, error)
    return cx.binary('mul', valid, cx.binary('le', total, 0.))


def _claim(cx, data):
    count = data.key.shape[0]
    owner = cx.binary('copy', data.valid)
    source = cx.binary('fill', owner, -1.)
    local = _zeros(cx, count, 6)
    zero = _zeros(cx, 1, 1)
    resident = _resident(cx)
    for slot in range(count):
        key = _row(data.key, slot)
        active = _row(owner, slot)
        for prior in range(slot):
            same = _match(cx, key, _row(data.key, prior), _row(data.valid, prior))
            cx.issue('copy_if', active, zero, same)
        for prior in reversed(range(data.old_key.shape[0])):
            same = _match(cx, key, _row(data.old_key, prior), _row(data.old_valid, prior))
            hit = cx.binary('mul', active, same)
            cx.issue('copy_if', _row(source, slot), cx.binary('fill', zero, float(prior)), hit)
            _copy_if(cx, _row(local, slot), _row(data.old_anchor, prior), hit)
        _release_scratch(cx, resident)
    cx.release(zero)
    return owner, source, local


def _gather(cx, field, masks):
    result = _zeros(cx, masks[0].shape[0], field.shape[1])
    for body, mask in enumerate(masks):
        values = _row(field, body)
        if result.shape[0] > 1:
            values = _conv.gather_static(cx, field, [body] * result.shape[0])
        _copy_if(cx, result, values, mask)
    return result


def _norm(cx, vector):
    square = cx.binary('mul', vector, vector)
    total = cx.binary('add', square.cols(0), square.cols(1))
    safe = cx.select(cx.binary('le', total, 0.), cx.binary('fill', total, 1.), total)
    inverse = emit_rsqrt(cx, safe, seed=lambda context, value: context.binary('rsqrt_exact', value), steps=0)
    return cx.binary('mul', total, inverse)


def _dot(cx, left, right):
    products = cx.binary('mul', left, right)
    result = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', result, products)
    return result


def _prepare(cx, data, owner, source, local):
    count = owner.shape[0]
    hit = cx.binary('ge', source, 0.)
    masks, centers, arms, rows, response = [], [], [], [], []
    tangent = _zeros(cx, count, 6)
    _copy_if(cx, tangent, data.frame.cols(3, 6), owner)
    point = _zeros(cx, count, 3)
    _copy_if(cx, point, data.pos, owner)
    for side in range(2):
        index = data.key.cols(4 + side)
        matches = []
        for body in range(data.cvel.shape[0]):
            diff = cx.binary('offset', index, -float(body))
            matches.append(cx.binary('le', cx.binary('abs', diff), 0.))
        masks.append(matches)
        center, rotation, mass, inertia = [_gather(cx, field, matches) for field in
                                          (data.xipos, data.xmat, data.inv_mass, data.inv_inertia)]
        centers.append(center)
        anchor = local.cols(3 * side, 3)
        arm = cx.binary('sub', point, center)
        fresh = _math.emit_mat_t_vec(cx, rotation, arm)
        _copy_if(cx, arm, _math.emit_mat_vec(cx, rotation, anchor), hit)
        _copy_if(cx, anchor, fresh, cx.binary('lt', source, 0.))
        arms.append(arm)
        for axis in range(2):
            linear = tangent.cols(3 * axis, 3)
            if not side:
                linear = cx.binary('neg', linear)
            angular = _math.emit_cross(cx, arm, linear)
            rows.append(_math._join(cx, angular, linear))
            response.append(_math._join(cx, _math.emit_mat_t_vec(cx, inertia, angular),
                                        _math._scale(cx, mass, linear)))
    gap = cx.binary('add', cx.binary('sub', centers[1], centers[0]), cx.binary('sub', arms[1], arms[0]))
    drift = _math._join(cx, *(cx.select(hit, _math.emit_dot3(cx, tangent.cols(axis * 3, 3), gap), 0.)
                              for axis in range(2)))
    rate = cx.binary('neg', emit_recip(cx, data.timestep))
    target = cx.binary('mul_rows', drift, _math._join(cx, rate, rate))

    def block(row, col):
        return cx.binary('add', _dot(cx, rows[row], response[col]), _dot(cx, rows[row + 2], response[col + 2]))

    first, cross, second = block(0, 0), block(0, 1), block(1, 1)
    det = cx.binary('sub', cx.binary('mul', first, second), cx.binary('mul', cross, cross))
    budget = cx.binary('mul', cx.select(owner, data.normal_impulse, 0.), cx.select(owner, data.friction, 0.))
    used = _zeros(cx, count, 2)
    _copy_if(cx, used, data.tangent_impulse, owner)
    radius = cx.binary('sub', budget, _norm(cx, used))
    live = owner
    for value in (first, det, radius):
        live = cx.binary('mul', live, cx.binary('greater', value, _zeros(cx, count, 1)))
    reciprocal = emit_recip_or(cx, det, live, 0., seed=lambda context, value: context.binary('recip_exact', value),
                               steps=0)
    inverse = [cx.binary('mul', entry, reciprocal) for entry in (second, cx.binary('neg', cross), first)]
    return masks, rows, response, drift, target, live, radius, inverse


def _sweep(cx, velocity, masks, rows, response, target, live, radius, inverse, impulse, keep):
    resident = _resident(cx)
    for slot in range(live.shape[0]):
        selectors = [[_row(mask, slot) for mask in side] for side in masks]
        speeds = [_gather(cx, velocity, side) for side in selectors]
        residual = []
        for axis in range(2):
            speed = cx.binary('add', *(_dot(cx, _row(rows[2 * side + axis], slot), speeds[side]) for side in range(2)))
            residual.append(cx.binary('sub', _row(target, slot).cols(axis), speed))
        active = _row(live, slot)
        current = _row(impulse, slot)
        trial = cx.temp(1, 2)
        for axis in range(2):
            change = cx.binary('add', *(cx.binary('mul', _row(inverse[axis + col], slot), residual[col])
                                        for col in range(2)))
            cx.issue('add', trial.cols(axis), current.cols(axis), change)
        limit = _row(radius, slot)
        length = _norm(cx, trial)
        cut = cx.binary('mul', active, cx.binary('greater', length, limit))
        cx.issue('copy', _row(keep, slot), active)
        cx.issue('copy_if', _row(keep, slot), _zeros(cx, 1, 1), cut)
        factor = cx.binary('mul', limit, emit_recip(cx, cx.select(cut, length, 1.)))
        scale = cx.select(active, cx.select(cut, factor, 1.), 0.)
        projected = _math._scale(cx, scale, trial)
        delta = cx.binary('sub', projected, current)
        cx.issue('copy', current, projected)
        for side, selected in enumerate(selectors):
            update = cx.binary('add', *(_math._scale(cx, delta.cols(axis), _row(response[2 * side + axis], slot))
                                         for axis in range(2)))
            result = cx.binary('add', speeds[side], update)
            cx.issue('copy_if', result, speeds[side], cx.binary('le', cx.binary('abs', update), 0.))
            for body, mask in enumerate(selected):
                _copy_if(cx, _row(velocity, body), result, cx.binary('mul', mask, active))
        _release_scratch(cx, resident)


def emit(cx, data, iterations):
    """Borrow input tiles, returning the eight resident outputs in binding order."""
    borrowed = _resident(cx)
    owner, source, local = _claim(cx, data)
    masks, rows, response, drift, target, live, radius, inverse = _prepare(cx, data, owner, source, local)
    velocity = cx.binary('copy', data.cvel)
    impulse = _zeros(cx, owner.shape[0], 2)
    keep = cx.binary('copy', live)
    for _ in range(iterations):
        _sweep(cx, velocity, masks, rows, response, target, live, radius, inverse, impulse, keep)
    key = _zeros(cx, owner.shape[0], 6, nl.int32)
    anchor = _zeros(cx, owner.shape[0], 6)
    _copy_if(cx, key, data.key, keep)
    _copy_if(cx, anchor, local, keep)
    indices = cx.temp(owner.shape[0], 1, nl.int32)
    retained = cx.temp(owner.shape[0], 1, nl.int32)
    cx.issue('copy', indices, source)
    cx.issue('copy', retained, keep)
    outputs = indices, drift, target, impulse, velocity, key, retained, anchor
    _release_scratch(cx, borrowed | {tile.slot for tile in outputs})
    return outputs


def build(m=None, G=1, *, nslot=1, nbody=2, nold=None, iterations=1):
    if nold is None:
        nold = nslot
    if min(nslot, nbody, nold) < 1 or iterations < 0:
        raise ValueError('expected positive tile dimensions and nonnegative iterations')
    if m is not None:
        return m.cache((__name__, G, nslot, nbody, nold, iterations),
                       lambda: build(G=G, nslot=nslot, nbody=nbody, nold=nold, iterations=iterations))
    cx = _conv.Context(G)
    sizes = [nslot] * 4 + [nbody] * 5 + [nslot] * 3 + [1] + [nold] * 3
    widths = (6, 1, 3, 9, 3, 9, 6, 1, 9, 1, 1, 2, 1, 6, 1, 6)
    integers = ('key', 'valid', 'old_key', 'old_valid')
    inputs = {name: cx.temp(size, width, nl.int32 if name in integers else nl.float32)
              for name, size, width in zip(BINDING.reads, sizes, widths, strict=True)}
    outputs = tuple(tile.slot for tile in emit(cx, SimpleNamespace(**inputs), iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(key, valid, pos, frame, xipos, xmat, cvel, inv_mass, inv_inertia, normal_impulse, friction,
               tangent_impulse, timestep, old_key, old_valid, old_anchor):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((key, valid, pos, frame, xipos, xmat, cvel, inv_mass, inv_inertia,
                                       normal_impulse, friction, tangent_impulse, timestep, old_key, old_valid,
                                       old_anchor)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    host_types = tuple(np.int32 if name in integers else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], host_types)


def _key(contact_id, body_id):
    words = np.ascontiguousarray(contact_id, np.int64).view(np.uint16).reshape(*contact_id.shape, 4)
    return np.concatenate((words, body_id), axis=-1, dtype=np.int32, casting='unsafe')


def noslip_anchor_history(contact_id, body_id, valid, pos, frame, xipos, xmat, cvel, inv_mass, inv_inertia,
                          normal_impulse, friction, tangent_impulse, timestep, iterations, history=None, *, G=1):
    """Pack integer keys losslessly and launch the fixed-sweep kernel once per physical batch."""
    duration = np.asarray(timestep, np.float32)
    if duration.ndim or not np.isfinite(duration) or duration <= 0 or iterations < 0:
        raise ValueError('expected finite positive timestep and nonnegative iterations')
    if cvel.dtype != np.float32:
        raise TypeError('kernel simulation requires float32')
    nenv, count = valid.shape
    if not count or not nenv:
        empty = AnchorHistory(contact_id.copy(), body_id.copy(), valid.copy(),
                              np.empty((*valid.shape, 2, 3), np.float32))
        return AnchorStep(np.empty(valid.shape, np.int64), tangent_impulse.copy(), tangent_impulse.copy(),
                          tangent_impulse.copy(), cvel.copy(), empty)
    if history is None or not history.valid.shape[1]:
        history = AnchorHistory(np.zeros((nenv, 1), np.int64), np.zeros((nenv, 1, 2), np.int32),
                                np.zeros((nenv, 1), bool), np.zeros((nenv, 1, 2, 3), np.float32))
    kernel = build(G=G, nslot=count, nbody=cvel.shape[1], nold=history.valid.shape[1], iterations=iterations)
    data = SimpleNamespace(nenv=nenv, key=_key(contact_id, body_id), valid=valid, pos=pos, frame=frame,
                           xipos=xipos, xmat=xmat, cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia,
                           normal_impulse=normal_impulse, friction=friction, tangent_impulse=tangent_impulse,
                           timestep=np.full((nenv, 1), duration, np.float32), old_valid=history.valid,
                           old_key=_key(history.contact_id, history.body_id), old_anchor=history.anchor)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    source, drift, target, impulse, velocity, key, keep, anchor = (
        np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True))
    ids = key[..., :4].astype(np.uint16).view(np.int64).reshape(valid.shape)
    cache = AnchorHistory(ids.astype(contact_id.dtype), key[..., 4:].astype(body_id.dtype),
                          keep[..., 0].astype(bool), anchor.reshape(nenv, count, 2, 3))
    return AnchorStep(source[..., 0].astype(np.int64), drift, target, impulse, velocity, cache)
