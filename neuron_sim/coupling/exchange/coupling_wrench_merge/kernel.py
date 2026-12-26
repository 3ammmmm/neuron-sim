"""One device settlement of rigid-side samples about the current world COMs."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.cable.core.cable_remesh.kernel import _scratch
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.coupling.exchange.coupling_wrench_merge.static import BINDING, Merge, Source
from neuron_sim.types import make_data_class

_INPUTS = ('xipos', 'fixed', 'step_start', 'step_end', 'body_id', 'active', 'start', 'end',
           'point', 'reaction', 'moment', 'gate', 'no_response')
_Data = make_data_class(_INPUTS + BINDING.writes)


class _Probe(NamedTuple):
    source: Source
    gate: np.ndarray
    no_response: np.ndarray | None = None


def from_exchange(family, exchange, source_id, body_id, active, start, end, *, point=None):
    """Defer connectivity, reaction sign and projection settlement to emit."""
    args = family, source_id, body_id, active, start, end
    if family == 'sph':
        return Source(*args, exchange.boundary_pos, exchange.reaction)
    if family == 'mpm':
        return _Probe(Source(*args, exchange.point, exchange.reaction), exchange.enabled)
    if family in ('fem', 'cloth', 'cable'):
        anchor = exchange.target_position if family == 'cloth' else exchange.anchor_position
        gate = exchange.active if family == 'cable' else exchange.active_id
        return _Probe(Source(*args, anchor, exchange.point_force), gate)
    if family == 'pbd' and point is not None:
        return _Probe(Source(*args, point, exchange.delta_multiplier), exchange.active, exchange.no_response)
    raise ValueError('unknown family or missing pre-projection points')


def _mask3(cx, mask):
    return _math._join(cx, mask, mask, mask)


def _projection(cx, enabled, offset, count, rounds):
    op = cx.binary
    seen = op('fill', enabled, 0.)
    anchor, change, couple = (cx.temp(count, 3) for _ in range(3))
    for tile in (anchor, change, couple):
        cx.issue('fill', tile, tile, 0.)
    for sweep in range(rounds):
        with _scratch(cx):
            index = offset + sweep * count
            solved = op('mul', enabled, op('lt', cx.fields['no_response'].rows(index, count), 1))
            first = op('mul', solved, op('lt', seen, .5))
            point = cx.fields['point'].rows(index, count)
            cx.issue('copy_if', anchor, point, _mask3(cx, first))
            mask = _mask3(cx, solved)
            delta = cx.select(mask, op('neg', cx.fields['reaction'].rows(index, count)), 0.)
            arm = cx.select(mask, op('sub', point, anchor), 0.)
            cx.issue('add', change, change, delta)
            cx.issue('add', couple, couple, _math.emit_cross(cx, arm, delta))
            cx.issue('add', seen, seen, first)
    return seen, anchor, change, couple


def _block(cx, family, raw, count, rounds, slot, offset, points, impulses, moments, valid):
    fields, op = cx.fields, cx.binary
    enabled = op('ge', fields['active'].rows(slot, count), 1)
    if raw:
        threshold = 0 if family in ('cloth', 'fem') else 1
        enabled = op('mul', enabled, op('ge', fields['gate'].rows(slot, count), threshold))
    if raw and family == 'pbd':
        enabled, point, reaction, moment = _projection(cx, enabled, offset, count, rounds)
    else:
        point = fields['point'].rows(offset, count)
        reaction = fields['reaction'].rows(offset, count)
        moment = fields['moment'].rows(slot, count)
        if raw and family in ('fem', 'cloth', 'cable'):
            reaction = op('neg', reaction)
    cx.issue('copy', valid.rows(slot, count), enabled)
    mask = _mask3(cx, enabled)
    cx.issue('copy', points.rows(slot, count), cx.select(mask, point, 0.))
    reaction, moment = cx.select(mask, reaction, 0.), cx.select(mask, moment, 0.)
    if family != 'mpm':
        duration = op('sub', fields['end'].rows(slot, count), fields['start'].rows(slot, count))
        scale = cx.select(enabled, duration, 1.)
        if family == 'pbd':
            scale = emit_recip(cx, scale)
        reaction, moment = _math._scale(cx, scale, reaction), _math._scale(cx, scale, moment)
    cx.issue('copy', impulses.rows(slot, count), reaction)
    cx.issue('copy', moments.rows(slot, count), moment)


def emit(cx, model):
    bodies, blocks = model
    fields, op = cx.fields, cx.binary
    count = fields['active'].shape[0]
    points, impulses, moments = (cx.temp(count, 3) for _ in range(3))
    valid = cx.temp(count, 1)
    slot = offset = 0
    for family, raw, size, rounds in blocks:
        with _scratch(cx):
            _block(cx, family, raw, size, rounds, slot, offset, points, impulses, moments, valid)
        slot += size
        offset += size * rounds
    fields['source_valid'] = cx.temp(count, 1, nl.int32)
    cx.issue('copy', fields['source_valid'], valid)
    linear, angular = cx.temp(bodies, 3), cx.temp(bodies, 3)
    for total in (linear, angular):
        cx.issue('fill', total, total, 0.)
    ones = op('fill', points, 1.)
    for body in range(bodies):
        with _scratch(cx):
            target = fields['body_id']
            match = op('mul', op('ge', target, body), op('lt', target, body + 1))
            route = _mask3(cx, op('mul', valid, match))
            center = op('mul_rows', ones, fields['xipos'].rows(body, 1))
            arm = cx.select(route, op('sub', points, center), 0.)
            spin = op('add', _math.emit_cross(cx, arm, impulses), moments)
            for total, value in ((linear, impulses), (angular, spin)):
                routed = cx.select(route, value, 0.)
                dest = total.rows(body, 1)
                for index in range(count):
                    cx.issue('add', dest, dest, routed.rows(index, 1))
    inv_step = emit_recip(cx, op('sub', fields['step_end'], fields['step_start']))
    per_body = op('mul_rows', op('fill', fields['fixed'], 1.), inv_step)
    fixed = _mask3(cx, op('ge', fields['fixed'], 1))
    fields['body_impulse'], fields['angular_impulse'] = linear, angular
    for total, support, load in ((linear, 'support_impulse', 'body_force'),
                                 (angular, 'support_angular_impulse', 'body_torque')):
        fields[support] = cx.select(fixed, op('neg', total), 0.)
        fields[load] = _math._scale(cx, per_body, total)
    fields['xfrc_applied'] = _math._join(cx, fields['body_force'], fields['body_torque'])


def build(m, G=1):
    """Static model: body count and (family, raw exchange, slots, rounds) blocks."""
    bodies, blocks = m
    if not blocks:
        blocks = (('mpm', False, 1, 1),)
    count = sum(size for _, _, size, _ in blocks)
    samples = max(1, sum(size * rounds for _, _, size, rounds in blocks))
    cx = _conv.Context(G)
    sizes = ((bodies, 3), (bodies, 1), (1, 1), (1, 1), *((count, 1),) * 4,
             (samples, 3), (samples, 3), (count, 3), (count, 1), (samples, 1))
    for name, shape in zip(_INPUTS, sizes, strict=True):
        integer = name in ('fixed', 'body_id', 'active', 'gate', 'no_response')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, (bodies, blocks))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(xipos, fixed, step_start, step_end, body_id, active, start, end,
               point, reaction, moment, gate, no_response):
        inputs = (xipos, fixed, step_start, step_end, body_id, active, start, end,
                  point, reaction, moment, gate, no_response)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(_INPUTS)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(_INPUTS)], types, input_names=_INPUTS)


def _time(value, shape):
    array = np.asarray(value, np.float32)
    if array.ndim == 1 and len(shape) == 2:
        array = array[:, None]
    return np.broadcast_to(array, shape)


def bind(xipos, fixed, step_start, step_end, sources):
    """Validate the complete transaction before DMA; never upload host-filtered loads."""
    batch, bodies, width = xipos.shape
    if width != 3 or xipos.dtype != np.float32 or fixed.shape != (batch, bodies) or fixed.dtype != bool:
        raise ValueError('expected float32 COMs and boolean fixed mask')
    begin, finish = (_time(value, (batch,)) for value in (step_start, step_end))
    if not (finish > begin).all() or not np.isfinite(finish - begin).all():
        raise ValueError('invalid step interval')
    parts = {name: [] for name in _INPUTS[4:]}
    intervals, blocks = {}, []
    for entry in sources:
        raw = isinstance(entry, _Probe)
        source = entry.source if raw else entry
        family, ids, target, active, start, end, point, reaction, moment = source
        if family not in ('sph', 'mpm', 'fem', 'cloth', 'cable', 'pbd'):
            raise ValueError('unknown exchange family')
        if active.ndim != 2 or active.shape[0] != batch or active.dtype != bool:
            raise ValueError('invalid active mask')
        shape = active.shape
        if any(array.shape != shape or array.dtype.kind not in 'iu' for array in (ids, target)):
            raise ValueError('invalid source or target layout')
        gate = entry.gate if raw else np.zeros(shape, bool)
        if gate.shape != shape or gate.dtype.kind not in 'biu':
            raise ValueError('invalid connectivity')
        if (gate > 2147483647).any() or (gate < -2147483648).any():
            raise ValueError('expected int32-compatible connectivity')
        live = active
        if raw:
            live = active & (gate >= (0 if family in ('fem', 'cloth') else 1))
        projected = raw and family == 'pbd'
        rounds = reaction.shape[1] if projected else 1
        samples = (batch, rounds, shape[1]) if projected else shape
        blocked = entry.no_response if projected else np.zeros(shape, bool)
        if blocked.shape != samples or blocked.dtype != bool:
            raise ValueError('invalid projection mask')
        used = live[:, None] & ~blocked if projected else live
        if projected:
            live = used.any(axis=1)
        if moment is None:
            moment = np.zeros((*shape, 3), np.float32)
        for vector, mask in ((point, used), (reaction, used), (moment, live)):
            if vector.shape != (*mask.shape, 3) or vector.dtype != np.float32 or not np.isfinite(vector[mask]).all():
                raise ValueError('invalid source vector')
        start, end = _time(start, shape), _time(end, shape)
        rows, slots = np.nonzero(live)
        if ((ids[live] < 0).any() or (target[live] < 0).any() or (target[live] >= bodies).any()
                or not np.isfinite(xipos[rows, target[live]]).all()):
            raise ValueError('invalid active identity, target or COM')
        if not ((begin[rows] <= start[live]) & (start[live] < end[live]) & (end[live] <= finish[rows])).all():
            raise ValueError('invalid source interval')
        for row, slot in zip(rows, slots, strict=True):
            key = row, family, int(ids[row, slot])
            spans = intervals.setdefault(key, [])
            left, right = start[row, slot], end[row, slot]
            if any(left < high and low < right for low, high in spans):
                raise ValueError('overlapping contributions from one source')
            spans.append((left, right))
        if shape[1]:
            blocks.append((family, raw, shape[1], rounds))
            size = shape[1] * rounds
            arrays = (target, active, start, end, point.reshape(batch, size, 3), reaction.reshape(batch, size, 3),
                      moment, gate, blocked.reshape(batch, size))
            for values, array in zip(parts.values(), arrays, strict=True):
                values.append(array)
    count = sum(block[2] for block in blocks)
    packed = {}
    for name, arrays in parts.items():
        if arrays and any(array.shape[1] for array in arrays):
            packed[name] = np.concatenate(arrays, axis=1)
        else:
            tail = (3,) if name in ('point', 'reaction', 'moment') else ()
            packed[name] = np.zeros((batch, 1, *tail), np.float32)
    for name in BINDING.writes[:-1]:
        packed[name] = np.empty((batch, bodies, 6 if name == 'xfrc_applied' else 3), np.float32)
    packed['source_valid'] = np.empty((batch, max(1, count)), bool)
    return (bodies, tuple(blocks)), _Data(batch, np.float32, xipos, fixed, begin, finish, **packed)


def unpack(data, model):
    count = sum(block[2] for block in model[1])
    return Merge(*(getattr(data, name) for name in BINDING.writes[:-1]), data.source_valid[:, :count])


def run(xipos, fixed, step_start, step_end, sources):
    model, data = bind(xipos, fixed, step_start, step_end, sources)
    return unpack(build(model).simulate(data), model)
