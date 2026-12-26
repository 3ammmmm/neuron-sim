"""Prescribed point motion and dynamic island wake in one resident program."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.sleep.island_sleep_update import kernel as island_sleep_update
from neuron_sim.primitives import prim_recip
from neuron_sim.solver.sleep.sleep_island_remap import kernel as remap
from neuron_sim.types import Binding, make_data_class

_STATE = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping')
_DIAGNOSTICS = ('displacement', 'relative_velocity', 'source', 'wake', 'first_awake')
_PARAMS = ('linear_threshold', 'angular_threshold', 'sleep_duration', 'dt')
BINDING = Binding('sleep_kinematic_wake',
                  (*_STATE, 'quiet_time', 'support_xpos', 'support_xquat', 'attachments', 'local_anchor',
                   'enabled', 'edges', 'valid', *_PARAMS), (*_DIAGNOSTICS, 'quiet_time', *_STATE, 'flags'))
_Data = make_data_class((*BINDING.reads, *_DIAGNOSTICS, 'flags'))


@dataclass(frozen=True)
class Spec:
    nbody: int
    nsupport: int
    nslot: int
    nedge: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class KinematicWake(NamedTuple):
    displacement: np.ndarray
    relative_velocity: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray
    quiet_time: np.ndarray
    state: tuple
    flags: np.ndarray


def bind(state, quiet_time, xpos, xquat, attachments, local_anchor, enabled, edges, valid,
         linear_threshold, angular_threshold, sleep_duration, dt):
    shape = state.sleeping.shape
    nenv, bodies = shape
    if not bodies or any(mask.dtype != np.bool_ or mask.ndim != 2 or len(mask) != nenv
                         for mask in (state.sleeping, enabled, valid)):
        raise ValueError('expected bodies and matching boolean masks')
    supports, slots, links = xpos.shape[1], enabled.shape[1], valid.shape[1]
    sizes = (*(shape + (width,) for width in (3, 4, 6, 6)), shape, (nenv, supports, 2, 3),
             (nenv, supports, 2, 4), (nenv, slots, 2, 3))
    for value, size in zip((*state[:4], quiet_time, xpos, xquat, local_anchor), sizes, strict=True):
        if value.shape != size or value.dtype != np.float32:
            raise ValueError('expected matching float32 poses, state, timers and anchors')
    for pairs, mask, limits in ((attachments, enabled, (supports, bodies)), (edges, valid, (bodies, bodies))):
        if pairs.dtype.kind not in 'iu' or pairs.shape != (*mask.shape, 2):
            raise ValueError('expected integer endpoint pairs')
        live = pairs[mask]
        if (live < 0).any() or (live >= limits).any():
            raise ValueError('enabled endpoint out of range')
    params = tuple(np.broadcast_to(np.asarray(value, np.float32), (nenv,))
                   for value in (linear_threshold, angular_threshold, sleep_duration, dt))
    if not np.isfinite(params[-1]).all() or (params[-1] <= 0).any():
        raise ValueError('expected positive finite dt')
    if not supports:
        xpos, xquat = (np.zeros((nenv, 1, 2, width), np.float32) for width in (3, 4))
    if not slots:
        attachments = np.zeros((nenv, 1, 2), np.int32)
        local_anchor = np.zeros((nenv, 1, 2, 3), np.float32)
        enabled = np.zeros((nenv, 1), bool)
    if not links:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    outputs = tuple(np.empty((*enabled.shape, 3), np.float32) for _ in range(2))
    return Spec(bodies, max(1, supports), max(1, slots), max(1, links)), _Data(
        nenv, np.float32, *state, quiet_time, xpos, xquat, attachments, local_anchor, enabled, edges, valid,
        *params, *outputs, np.empty_like(enabled), np.empty(shape, bool), np.empty(shape, bool),
        np.empty(nenv, np.int32))


def run(state, quiet_time, xpos, xquat, attachments, *args, **kwargs):
    model, data = bind(state, quiet_time, xpos, xquat, attachments, *args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    slots = attachments.shape[1]
    return KinematicWake(result.displacement[:, :slots], result.relative_velocity[:, :slots], result.source[:, :slots],
                         result.wake, result.first_awake, result.quiet_time,
                         type(state)(*(getattr(result, name) for name in _STATE)), result.flags)


def _constant(cx, rows, width, value=0., dtype=nl.float32):
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, value)
    return tile


def _masked(cx, values, mask):
    return remap._issue(cx, 'overwrite', _constant(cx, *values.shape), values, mask)


def _gather(cx, indices, count, fields):
    slots = indices.shape[0]
    ids = cx.temp(1, count)
    remap._issue(cx, 'indices', ids, ids)
    hits = remap._issue(cx, 'eq', cx.temp(slots, count), indices, ids)
    cx.release(ids)
    outputs = [_constant(cx, slots, tile.shape[1]) for tile in fields]
    for index in range(count):
        for dst, src in zip(outputs, fields, strict=True):
            remap._issue(cx, 'overwrite', dst, src.rows(index, 1), hits.cols(index))
    return hits, *outputs


def _above_limit(cx, relative, limit):
    """Keep the squared comparison in range near small and large thresholds."""
    tiny = cx.binary('lt', limit, 2.**-50)
    large = cx.binary('ge', limit, 2.**60)
    scale = _constant(cx, 1, 1, 1.)
    for mask, factor in ((tiny, 2.**80), (large, 2.**-80)):
        value = _constant(cx, 1, 1, factor)
        cx.issue('copy_if', scale, value, mask)
        cx.release(value)
        cx.release(mask)
    scaled = remap._issue(cx, 'product', cx.temp(*relative.shape), relative, scale)
    norm = _math.emit_dot3(cx, scaled, scaled)
    squared = cx.binary('mul', limit, scale)
    cx.issue('mul', squared, squared)
    moving = remap._issue(cx, 'gt', cx.temp(*norm.shape), norm, squared)
    negative = cx.binary('lt', limit, 0.)
    remap._issue(cx, 'maximum', moving, moving, negative)
    for tile in (scale, scaled, norm, squared, negative):
        cx.release(tile)
    return moving


def _points(cx, model, velocity):
    fields = cx.fields
    slots = model.nslot
    pairs = cx.binary('copy', fields['attachments'])
    enabled = fields['enabled']
    anchors = _masked(cx, fields['local_anchor'], enabled)
    support, position, quat = _gather(cx, pairs.cols(0), model.nsupport,
                                      (fields['support_xpos'], fields['support_xquat']))
    cx.release(support)
    previous, current = (_math.emit_rotate(cx, anchors.cols(0, 3), quat.cols(start, 4)) for start in (0, 4))
    cx.issue('sub', current, current, previous)
    translation = cx.binary('sub', position.cols(3, 3), position.cols(0, 3))
    cx.issue('add', translation, translation, current)
    delta = _masked(cx, translation, enabled)
    for tile in (position, quat, previous, current, translation):
        cx.release(tile)
    hits, orientation, twist = _gather(cx, pairs.cols(1), model.nbody, (fields['xquat'], velocity))
    offset = _math.emit_rotate(cx, anchors.cols(3, 3), orientation)
    spin = _math.emit_cross(cx, twist.cols(3, 3), offset)
    cx.issue('add', spin, twist.cols(0, 3), spin)
    inverse = prim_recip.emit_recip(cx, fields['dt'])
    chord = remap._issue(cx, 'product', cx.temp(slots, 3), delta, inverse)
    cx.issue('sub', spin, spin, chord)
    relative = _masked(cx, spin, enabled)
    for tile in (pairs, anchors, orientation, twist, offset, spin, inverse, chord):
        cx.release(tile)
    moving = _above_limit(cx, relative, fields['linear_threshold'])
    source = cx.temp(slots, 1, nl.int32)
    cx.issue('mul', moving, moving, enabled)
    cx.issue('copy', source, moving)
    remap._issue(cx, 'product', hits, hits, moving)
    matches = remap._issue(cx, 'transpose', cx.temp(model.nbody, slots), hits)
    direct = cx.temp(model.nbody, 1)
    cx.issue('sum_cols', direct, matches)
    cx.issue('ge', direct, direct, 1.)
    for tile in (hits, moving, matches):
        cx.release(tile)
    return delta, relative, source, direct


def _transpose(cx, tile, dtype=nl.float32):
    return remap._issue(cx, 'transpose', cx.temp(*tile.shape[::-1], dtype), tile)


def emit(cx, model):
    fields = cx.fields
    bodies = model.nbody
    asleep = fields['sleeping']
    active = cx.binary('lt', asleep, 1)
    velocity = _masked(cx, fields['qvel'], active)
    cx.release(active)
    delta, relative, source, direct = _points(cx, model, velocity)
    inputs = (_transpose(cx, fields['quiet_time']), _transpose(cx, asleep), cx.binary('copy', fields['edges']),
              cx.binary('copy', fields['valid']), _transpose(cx, direct))
    islands = remap.emit(cx, *inputs)
    labels = _transpose(cx, islands[1], nl.int32)
    wake = _transpose(cx, islands[-1], nl.int32)
    for tile in (*inputs, *islands, direct):
        cx.release(tile)
    dynamic = _constant(cx, bodies, 1, 1, nl.int32)
    initial_flags = _constant(cx, 1, 1, 0, nl.int32)
    cx.fields = dict(fields, body_island=labels, dynamic=dynamic, velocity=velocity.cols(0, 3),
                     omega=velocity.cols(3, 3), asleep=asleep, wake=wake, flags=initial_flags)
    start = len(cx.ops)
    timer, sleeping, flags = island_sleep_update.emit(cx, bodies, 0)
    stop = len(cx.ops)
    cx.fields = fields
    for tile in (labels, dynamic, initial_flags, velocity):
        cx.release(tile)
    first = cx.temp(bodies, 1, nl.int32)
    cx.issue('greater', first, asleep, sleeping)
    unchanged = remap._issue(cx, 'eq', cx.temp(bodies, 1), sleeping, asleep)
    qvel = _masked(cx, fields['qvel'], unchanged)
    continuing = cx.binary('lt', wake, 1)
    valid = cx.binary('lt', flags, 1)
    remap._issue(cx, 'product', continuing, continuing, valid)
    frozen = cx.binary('copy', asleep)
    remap._issue(cx, 'maximum', continuing, continuing, frozen)
    cx.issue('mul', continuing, continuing, unchanged)
    seed = _masked(cx, fields['qacc_warmstart'], continuing)
    for tile in (frozen, unchanged, continuing, valid):
        cx.release(tile)
    return (delta, relative, source, wake, first, timer, fields['xpos'], fields['xquat'], qvel, seed,
            sleeping, flags), start, stop


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    bodies, supports, slots, edges = model.nbody, model.nsupport, model.nslot, model.nedge
    sizes = (bodies,) * 6 + (supports, supports, slots, slots, slots, edges, 1) + (1,) * 4
    widths = (3, 4, 6, 6, 1, 1, 6, 8, 2, 6, 1, 2, edges, 1, 1, 1, 1)
    for name, rows, width in zip(BINDING.reads, sizes, widths, strict=True):
        integer = name in ('sleeping', 'attachments', 'enabled', 'edges', 'valid')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    outputs, start, stop = emit(cx, model)
    targets = tuple(tile.slot for tile in outputs)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    before, decision, after = tuple(cx.ops[:start]), tuple(cx.ops[start:stop]), tuple(cx.ops[stop:])
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, support_xpos, support_xquat,
               attachments, local_anchor, enabled, edges, valid, linear_threshold, angular_threshold,
               sleep_duration, dt):
        inputs = (xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, support_xpos, support_xquat,
                  attachments, local_anchor, enabled, edges, valid, linear_threshold, angular_threshold,
                  sleep_duration, dt)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=value)
        remap.execute_ops(tiles, before)
        island_sleep_update.execute_ops(tiles, decision)
        remap.execute_ops(tiles, after)
        result = []
        for index in targets:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[index])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
