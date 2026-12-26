"""Per-instance direct light selection on resident environment tiles."""

from dataclasses import dataclass, field
from math import isfinite, pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_sincos
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('instance_light_budget', (
    'world_aabb', 'instance_id', 'receive_mask', 'budget', 'light_id', 'light_type', 'light_xpos',
    'light_range', 'light_intensity', 'light_mask', 'light_active', 'light_xdir', 'outer_angle',
    'old_instance', 'old_light', 'retention', 'reset'),
    ('source', 'selected', 'strength', 'retained', 'count', 'overflow'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_FLOAT = {'world_aabb', 'light_xpos', 'light_range', 'light_intensity', 'light_xdir', 'outer_angle',
          'retention', 'strength'}


class LightHistory(NamedTuple):
    instance_id: np.ndarray
    light_id: np.ndarray


class InstanceLightBudget(NamedTuple):
    source: np.ndarray
    light_id: np.ndarray
    strength: np.ndarray
    retained: np.ndarray
    count: np.ndarray
    overflow: np.ndarray
    history: LightHistory


@dataclass(frozen=True)
class BudgetSpec:
    instances: int
    lights: int
    slots: int
    old_rows: int
    old_slots: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _ids(value, shape):
    ids = np.broadcast_to(np.asarray(value, np.int32), shape)
    if any(len(set(row)) != len(row) or any(key < 0 for key in row) for row in ids):
        raise ValueError('expected unique nonnegative IDs per environment')
    return ids


def _words(value, shape):
    mask = np.broadcast_to(np.asarray(value, np.uint64), shape)
    return np.stack((mask, mask >> 32), axis=-1).astype(np.int32)


def bind(world_aabb, instance_id, receive_mask, budget, *, light_id, light_type, light_xpos, light_range,
         light_intensity, light_mask, light_active=True, light_xdir=None, outer_angle=90, previous=None,
         retention=0., reset=False):
    bounds = np.asarray(world_aabb)
    if bounds.ndim != 3 or bounds.shape[-1] != 6 or bounds.dtype != np.float32:
        raise ValueError('expected float32 world_aabb (E,I,6)')
    shape = bounds.shape[:2]
    envs, rows = shape
    pos = np.asarray(light_xpos, np.float32)
    if pos.ndim != 3 or pos.shape[0] != envs or pos.shape[2] != 3:
        raise ValueError('expected light_xpos (E,L,3)')
    lamps = pos.shape[:2]
    limits = np.broadcast_to(budget, shape)
    if limits.dtype.kind not in 'iu' or any(limit < 0 for limit in limits.flat):
        raise ValueError('expected nonnegative integer budgets')
    if any(size < 0 for size in bounds[..., 3:].flat) or not isfinite(retention) or retention < 0:
        raise ValueError('expected nonnegative extents and retention')

    def attr(value, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), lamps)

    kind, active = attr(light_type, np.int32), attr(light_active, bool)
    radius, angle = attr(light_range), attr(outer_angle)
    direction = np.asarray(light_xdir, np.float32)
    for enabled, category, reach, degrees in zip(active.flat, kind.flat, radius.flat, angle.flat, strict=True):
        if enabled and category not in (0, 1, 2):
            raise ValueError('unknown light type')
        if enabled and category != 1 and not (reach >= 0 and isfinite(reach)):
            raise ValueError('expected finite nonnegative local ranges')
        if enabled and category == 0 and (direction.shape != pos.shape or not 0 <= degrees <= 90):
            raise ValueError('expected spot directions and half angles in [0,90]')
    if direction.shape != pos.shape:
        direction = np.zeros_like(pos)
    if previous is not None:
        old, chosen = previous.instance_id, previous.light_id
        if old.ndim != 2 or old.shape[0] != envs or chosen.ndim != 3 or chosen.shape[:2] != old.shape:
            raise ValueError('incompatible light history')
    if previous is None or not all(chosen.shape[1:]):
        old = np.full((envs, 1), -1, np.int32)
        chosen = old[..., None]
    width = int(limits.max(initial=0))
    spec = BudgetSpec(rows, lamps[1], width, *chosen.shape[1:])
    values = [_ids(light_id, lamps), kind, pos, radius, attr(light_intensity), _words(light_mask, lamps),
              active, direction, angle]
    if not lamps[1]:
        values = [np.zeros((envs, 1, *value.shape[2:]), value.dtype) for value in values]
    slots = (*shape, width)
    data = _Data(envs, np.float32, bounds, _ids(instance_id, shape), _words(receive_mask, shape), limits,
                 *values, old, chosen, np.full(envs, retention, np.float32),
                 np.broadcast_to(np.asarray(reset, bool), (envs,)),
                 np.empty(slots, np.int32), np.empty(slots, np.int32), np.empty(slots, np.float32),
                 np.empty(slots, bool), np.empty(shape, np.int32), np.empty(shape, np.int32))
    return spec, data


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op in ('expand', 'lamp'):
            if op == 'lamp':
                src = src.permute((0, 1, 3, 2))
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            if right:
                nisa.tensor_tensor(dst=dst, data1=src, data2=src, op=nl.bitwise_or, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif op in ('isub', 'and'):
            func = nl.subtract if op == 'isub' else nl.bitwise_and
            engine = nisa.engine.gpsimd if op == 'isub' else nisa.vector_engine
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func, engine=engine)
        elif op == 'imin':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.min, axis=(3,), engine=nisa.engine.gpsimd)
        elif op == 'equal':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.equal,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _custom(cx, op, dst, src, arg=None):
    cx.ops.append((op, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    cx.instructions['GpSimd' if op in ('isub', 'imin') else 'Vector'] += 1
    return dst


def _expand(cx, tile, shape, lamp=False, integer=False):
    dst = cx.temp(*shape, nl.int32 if integer else nl.float32)
    return _custom(cx, 'lamp' if lamp else 'expand', dst, tile, integer)


def _same(cx, left, right):
    diff = _custom(cx, 'isub', cx.temp(*left.shape, nl.int32), left, right)
    value = cx.binary('copy', diff)
    return _custom(cx, 'equal', cx.temp(*left.shape), value, cx.binary('fill', value, 0.))


def _scope(cx):
    live = set(range(len(cx.shapes))) - cx.free

    def finish(*keep):
        for index in set(range(len(cx.shapes))) - cx.free - live - {tile.slot for tile in keep}:
            cx.release(_conv.Tile(index, 0, cx.shapes[index][2], 0, cx.shapes[index][3]))

    return finish


def _cone(cx, delta, half, lamp):
    finish = _scope(cx)
    binary = cx.binary

    def dot(left, right):
        terms = [binary('mul', first, second) for first, second in zip(left, right, strict=True)]
        return binary('add', binary('add', terms[0], terms[1]), terms[2])

    def inverse(value):
        zero = binary('le', value, 0.)
        return emit_rsqrt(cx, cx.select(zero, binary('fill', value, 1.), value))

    def norm(vector):
        squared = dot(vector, vector)
        return binary('mul', squared, inverse(squared))

    direction = [lamp('light_xdir', col) for col in range(3)]
    length2 = dot(direction, direction)
    scale = inverse(length2)
    axis = [binary('mul', value, scale) for value in direction]
    axial = dot(delta, axis)
    cross = [binary('sub', binary('mul', delta[first], axis[second]), binary('mul', delta[second], axis[first]))
             for first, second in ((1, 2), (2, 0), (0, 1))]
    radial = norm(cross)
    angle = lamp('outer_angle')
    sine, cosine = emit_sincos(cx, binary('scale', angle, pi / 180))
    cx.issue('copy_if', cosine, binary('fill', angle, 0.), binary('ge', angle, 90.))
    along = binary('add', binary('mul', axial, cosine), binary('mul', radial, sine))
    side = binary('sub', binary('mul', radial, cosine), binary('mul', axial, sine))
    distance = cx.select(binary('ge', along, 0.), side, norm(delta))
    outside = binary('greater', distance, norm(half))
    result = binary('mul', binary('le', outside, 0.), binary('greater', length2, binary('fill', length2, 0.)))
    finish(result)
    return result


def _contribution(cx, shape):
    finish = _scope(cx)
    fields, binary = cx.fields, cx.binary

    def lamp(name, col=0):
        return _expand(cx, fields[name].cols(col), shape, lamp=True)

    box = fields['world_aabb']
    half = [_expand(cx, box.cols(col + 3), shape) for col in range(3)]
    delta = [binary('sub', _expand(cx, box.cols(col), shape), lamp('light_xpos', col)) for col in range(3)]
    squared = binary('fill', half[0], 0.)
    for offset, extent in zip(delta, half, strict=True):
        gap = binary('sub', binary('abs', offset), extent)
        near = cx.select(binary('ge', gap, 0.), gap, 0.)
        cx.issue('add', squared, squared, binary('mul', near, near))
    kind, radius = lamp('light_type'), lamp('light_range')
    point = binary('ge', kind, 2.)
    direct = binary('mul', binary('ge', kind, 1.), binary('lt', kind, 2.))
    local = binary('le', binary('greater', squared, binary('mul', radius, radius)), 0.)
    cone = _cone(cx, delta, half, lamp)
    cx.issue('copy_if', cone, point, point)
    valid = binary('mul', local, cone)
    cx.issue('copy_if', valid, direct, direct)
    linked = binary('fill', valid, 0.)
    for word in range(2):
        receive = _expand(cx, fields['receive_mask'].cols(word), shape, integer=True)
        mask = _expand(cx, fields['light_mask'].cols(word), shape, lamp=True, integer=True)
        common = _custom(cx, 'and', cx.temp(*shape, nl.int32), receive, mask)
        cx.issue('add', linked, linked, binary('abs', binary('copy', common)))
    intensity = lamp('light_intensity')
    local_raw = binary('mul', intensity, emit_recip(cx, binary('offset', squared, 1.)))
    raw = cx.select(direct, intensity, local_raw)
    eligible = binary('mul', valid, lamp('light_active'))
    for value in (linked, raw):
        cx.issue('mul', eligible, eligible, binary('greater', value, binary('fill', value, 0.)))
    strength = cx.select(eligible, raw, 0.)
    finish(strength, eligible)
    return strength, eligible


def _history(cx, spec, ids):
    fields, shape = cx.fields, ids.shape
    matched = cx.binary('fill', ids, 0.)
    for row in range(spec.old_rows):
        finish = _scope(cx)
        old = _expand(cx, fields['old_instance'].rows(row, 1), (spec.instances, 1), integer=True)
        same = _same(cx, fields['instance_id'], old)
        for slot in range(spec.old_slots):
            release = _scope(cx)
            key = fields['old_light'].rows(row, 1).cols(slot)
            hit = _same(cx, ids, _expand(cx, key, shape, integer=True))
            member = cx.binary('mul', hit, _expand(cx, same, shape))
            cx.issue('copy_if', matched, member, member)
            release()
        finish()
    reset = _expand(cx, fields['reset'], shape)
    cx.issue('mul', matched, matched, cx.binary('le', reset, 0.))
    return matched


def _choose(cx, slot, ids, score, raw, matched, ordinal, count):
    finish = _scope(cx)
    fields, shape = cx.fields, ids.shape
    best = cx.temp(*count.shape)
    cx.issue('min_cols', best, cx.binary('neg', score))
    cx.issue('neg', best, best)
    tied = _custom(cx, 'equal', cx.temp(*shape), score, _expand(cx, best, shape))
    candidates = cx.temp(*shape, nl.int32)
    cx.issue('fill', candidates, candidates, 2147483647)
    cx.issue('copy_if', candidates, ids, tied)
    key = _custom(cx, 'imin', cx.temp(*count.shape, nl.int32), candidates)
    valid = cx.binary('ge', count, float(slot + 1))
    selected = fields['selected'].cols(slot)
    cx.issue('fill', selected, selected, -1)
    cx.issue('copy_if', selected, key, valid)
    winner = _same(cx, ids, _expand(cx, selected, shape, integer=True))
    cx.issue('copy_if', score, cx.binary('fill', score, 0.), winner)
    for name, values in (('source', ordinal), ('strength', raw), ('retained', matched)):
        total = cx.temp(*count.shape)
        cx.issue('sum_cols', total, cx.binary('mul', winner, values))
        if name == 'source':
            cx.issue('offset', total, total, -1.)
        cx.issue('copy', fields[name].cols(slot), total)
    finish()


def emit(cx, spec, constants=None):
    finish = _scope(cx)
    fields = cx.fields
    shape = spec.instances, max(1, spec.lights)
    raw, eligible = _contribution(cx, shape)
    total = cx.temp(spec.instances, 1)
    cx.issue('sum_cols', total, eligible)
    budget = cx.binary('copy', fields['budget'])
    count = cx.select(cx.binary('greater', total, budget), budget, total)
    cx.issue('copy', fields['count'], count)
    cx.issue('sub', fields['overflow'], total, count)
    kept = min(spec.slots, spec.lights)
    if kept:
        ids = _expand(cx, fields['light_id'], shape, lamp=True, integer=True)
        matched = _history(cx, spec, ids)
        factor = cx.binary('mul', matched, _expand(cx, fields['retention'], shape))
        score = cx.binary('mul', raw, cx.binary('offset', factor, 1.))
        ordinal = cx.temp(*shape)
        for col in range(shape[1]):
            cx.issue('fill', ordinal.cols(col), ordinal.cols(col), float(col + 1))
        for slot in range(kept):
            _choose(cx, slot, ids, score, raw, matched, ordinal, count)
    if kept < spec.slots:
        for name in ('source', 'selected', 'strength', 'retained'):
            tail = fields[name].cols(kept, spec.slots - kept)
            cx.issue('fill', tail, tail, -1 if name in ('source', 'selected') else 0)
    finish()


def build(m: BudgetSpec, G=1):
    cx = _conv.Context(G)
    rows, lamps = m.instances, max(1, m.lights)
    if not rows:
        raise ValueError('physical tiles require instances')
    outputs = BINDING.writes if m.slots else ('count', 'overflow')
    names = BINDING.reads + outputs
    layout = [(rows, 6), (rows, 1), (rows, 2), (rows, 1), (lamps, 1), (lamps, 1), (lamps, 3),
              (lamps, 1), (lamps, 1), (lamps, 2), (lamps, 1), (lamps, 3), (lamps, 1),
              (m.old_rows, 1), (m.old_rows, m.old_slots), (1, 1), (1, 1)]
    if m.slots:
        layout.extend([(rows, m.slots)] * 4)
    layout.extend([(rows, 1)] * 2)
    for name, shape in zip(names, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.float32 if name in _FLOAT else nl.int32)
    emit(cx, m)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(names)
    inputs_count, ports = len(BINDING.reads), len(names)

    @nki.jit
    def kernel(world_aabb, instance_id, receive_mask, budget, light_id, light_type, light_xpos, light_range,
               light_intensity, light_mask, light_active, light_xdir, outer_angle, old_instance, old_light,
               retention, reset):
        inputs = (world_aabb, instance_id, receive_mask, budget, light_id, light_type, light_xpos, light_range,
                  light_intensity, light_mask, light_active, light_xdir, outer_angle, old_instance, old_light,
                  retention, reset)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs_count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        results = []
        for index in range(inputs_count, ports):
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.float32 if name in _FLOAT else np.int32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs_count], dtypes, output_names=outputs)


def result(data):
    history = LightHistory(data.instance_id.copy(), data.selected.copy())
    return InstanceLightBudget(data.source, data.selected, data.strength, data.retained, data.count,
                               data.overflow, history)


def instance_light_budget(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    if spec.instances:
        data, _ = _conv.run_segment(spec, data, BINDING.segment)
    return result(data)
