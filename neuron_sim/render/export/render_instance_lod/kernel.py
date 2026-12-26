"""External renderer LOD. Each launch processes one camera channel across environments."""

from itertools import product
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('render_instance_lod',
                  ('world_aabb', 'visible', 'instance_id', 'world_to_clip', 'camera_id', 'resolution',
                   'thresholds', 'hysteresis', 'previous_camera', 'previous_id', 'previous_level', 'reset'),
                  ('pixel_size', 'near_clipped', 'history_valid', 'level', 'source', 'instance_id', 'count',
                   'history_camera', 'history_id', 'history_level', 'invalid'))


class LodHistory(NamedTuple):
    camera_id: np.ndarray
    instance_id: np.ndarray
    level: np.ndarray


class RenderInstanceLod(NamedTuple):
    pixel_size: np.ndarray
    near_clipped: np.ndarray
    history_valid: np.ndarray
    level: np.ndarray
    source: np.ndarray
    instance_id: np.ndarray
    count: np.ndarray
    history: LodHistory


class Frame(NamedTuple):
    world_aabb: np.ndarray
    visible: np.ndarray
    instance_id: np.ndarray
    world_to_clip: np.ndarray
    camera_id: np.ndarray
    resolution: np.ndarray
    thresholds: np.ndarray
    hysteresis: float = 0.
    previous: LodHistory | None = None
    reset: bool | np.ndarray = False

    @property
    def dtype(self):
        return self.world_aabb.dtype


def _columns(cx, columns):
    result = cx.temp(columns[0].shape[0], len(columns))
    for index, column in enumerate(columns):
        cx.issue('copy', result.cols(index), column)
    return result


def _reduce(cx, op, tile):
    result = cx.temp(tile.shape[0], 1)
    cx.issue(op, result, tile)
    return result


def _equal(cx, left, right):
    diff = cx.binary('sub', left, right)
    cx.issue('abs', diff, diff)
    cx.issue('le', diff, diff, 0.)
    return diff


def _project(cx, bounds, matrix, pixels, visible):
    binary = cx.binary
    corners = []
    for axis in range(3):
        ends = [binary(op, bounds.cols(axis), bounds.cols(axis + 3)) for op in ('sub', 'add')]
        corners.append(_columns(cx, [ends[bits[axis]] for bits in product(range(2), repeat=3)]))
    coords = []
    for row in range(4):
        terms = []
        for axis, data in enumerate(corners):
            coefficient = _columns(cx, [matrix.cols(4 * row + axis)] * 8)
            terms.append(binary('mul_rows', data, coefficient))
            cx.release(coefficient)
        total = binary('add', terms[0], terms[1])
        cx.issue('add', total, total, terms[2])
        shift = binary('mul_rows', binary('fill', visible, 1.), matrix.cols(4 * row + 3))
        cx.issue('add', total, total, _columns(cx, [shift] * 8))
        coords.append(total)
        for term in terms:
            cx.release(term)
    distance = binary('add', coords[2], coords[3])
    inside = binary('ge', distance, 0.)
    clipped = binary('lt', _reduce(cx, 'min_cols', inside), 1.)
    edges = [(start, start ^ bit) for bit in (1, 2, 4) for start in range(8) if not start & bit]

    def endpoints(tile):
        return tuple(_columns(cx, [tile.cols(edge[side]) for edge in edges]) for side in range(2))

    first, last = endpoints(distance)
    forward = binary('ge', first, 0.)
    crossing = binary('abs', binary('sub', forward, binary('ge', last, 0.)))
    depth = cx.select(forward, first, last)
    denom = binary('abs', binary('sub', first, last))
    safe = cx.select(crossing, denom, 1.)
    fraction = binary('mul', depth, emit_recip(cx, safe))

    def vertices(tile):
        left, right = endpoints(tile)
        front = cx.select(forward, left, right)
        back = cx.select(forward, right, left)
        cx.issue('sub', back, back, front)
        cx.issue('mul', back, back, fraction)
        cx.issue('add', back, back, front)
        result = join(tile, back)
        for temp in (left, right, front, back):
            cx.release(temp)
        return result

    def join(original, extra):
        result = cx.temp(bounds.shape[0], 20)
        cx.issue('copy', result.cols(0, 8), original)
        cx.issue('copy', result.cols(8, 12), extra)
        return result

    mask = join(inside, crossing)
    weight = cx.select(mask, vertices(coords[3]), 1.)
    bad = binary('le', _reduce(cx, 'min_cols', weight), 0.)
    empty = binary('le', _reduce(cx, 'sum_cols', inside), 0.)
    invalid = binary('mul', visible, binary('add', bad, empty))
    cx.issue('copy_if', mask.cols(0), binary('fill', empty, 1.), empty)
    safe = cx.select(binary('le', weight, 0.), binary('fill', weight, 1.), weight)
    inverse = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    lengths = []
    for axis in range(2):
        projected = binary('mul', vertices(coords[axis]), inverse)
        cx.issue('copy_if', projected.cols(0), binary('fill', empty, 0.), empty)
        low = _reduce(cx, 'min_cols', cx.select(mask, projected, 3.4028234663852886e38))
        high_neg = _reduce(cx, 'min_cols', cx.select(mask, binary('neg', projected), 3.4028234663852886e38))
        width = binary('scale', binary('add', low, high_neg), -.5)
        lengths.append(binary('mul_rows', width, pixels.cols(axis)))
    size = cx.select(binary('greater', *lengths), *lengths)
    return cx.select(visible, size, 0.), binary('mul', clipped, visible), invalid


def emit(cx, boundaries):
    """Emit one view, with split ID words and previous slots independent of current capacity."""
    fields = cx.fields
    binary = cx.binary
    visible, ids = fields['visible'], fields['instance_id']
    camera = fields['camera_id']
    count = visible.shape[0]
    size, clipped, invalid = _project(cx, fields['world_aabb'], fields['world_to_clip'], fields['resolution'], visible)
    ones = binary('fill', visible, 1.)

    def expand(value):
        return binary('mul_rows', ones, value)

    def matches(identity):
        words = []
        for word in range(2):
            value = expand(identity.cols(word))
            words.append(_equal(cx, ids.cols(word), value))
            cx.release(value)
        cx.issue('mul', words[0], *words)
        cx.release(words[1])
        return words[0]

    same = _reduce(cx, 'min_cols', _equal(cx, camera, fields['previous_camera']))
    keep = binary('mul', same, binary('le', fields['reset'], 0.))
    active = binary('mul_rows', visible, keep)
    old = binary('fill', visible, -1.)
    for index in range(fields['previous_id'].shape[0]):
        match = matches(fields['previous_id'].rows(index, 1))
        level = expand(fields['previous_level'].rows(index, 1))
        cx.issue('mul', match, active, match)
        cx.issue('copy_if', old, level, match)
        cx.release(match)
        cx.release(level)
    valid = binary('ge', old, 0.)
    margin = fields['hysteresis']
    unit = binary('fill', margin, 1.)
    up, down = (binary(op, unit, margin) for op in ('add', 'sub'))
    level = binary('fill', visible, 0.)
    for index in range(boundaries):
        limit = fields['thresholds'].cols(index)
        coarse = binary('ge', old, index + 1)
        adjusted = cx.select(coarse, expand(binary('mul', limit, up)), expand(binary('mul', limit, down)))
        threshold = cx.select(valid, adjusted, expand(limit))
        cx.issue('add', level, level, binary('greater', threshold, size))
    level = cx.select(visible, level, -1.)
    counts = cx.temp(boundaries + 1, 1)
    for index in range(boundaries + 1):
        members = _equal(cx, level, binary('fill', level, index))
        total = members.rows(0, 1)
        for slot in range(1, count):
            cx.issue('add', total, total, members.rows(slot, 1))
        cx.issue('copy', counts.rows(index, 1), total)
        cx.release(members)

    positions = cx.temp(count, 1)
    for slot in range(count):
        row = positions.rows(slot, 1)
        cx.issue('fill', row, row, slot)
    key = binary('add', binary('scale', level, count), positions)
    key = cx.select(visible, key, (boundaries + 1) * count)
    rank = binary('fill', visible, 0.)
    claims = binary('fill', visible, 0.)
    for slot in range(count):
        earlier = expand(key.rows(slot, 1))
        cx.issue('greater', earlier, key, earlier)
        cx.issue('add', rank, rank, earlier)
        cx.release(earlier)
        same_id = matches(ids.rows(slot, 1))
        cx.issue('mul_rows', same_id, same_id, visible.rows(slot, 1))
        cx.issue('add', claims, claims, same_id)
        cx.release(same_id)
    duplicate = binary('mul', visible, binary('ge', claims, 2.))
    cx.issue('add', invalid, invalid, binary('scale', duplicate, 4.))
    source = binary('fill', visible, -1.)
    grouped = binary('fill', ids, 65535.)
    history = cx.temp(count, 2)
    for word in range(2):
        cx.issue('copy', history.cols(word), cx.select(visible, ids.cols(word), 65535.))
    for slot in range(count):
        destination = expand(rank.rows(slot, 1))
        target = _equal(cx, positions, destination)
        cx.release(destination)
        cx.issue('mul_rows', target, target, visible.rows(slot, 1))
        for dst, src in ((source, positions), (grouped.cols(0), ids.cols(0)), (grouped.cols(1), ids.cols(1))):
            data = expand(src.rows(slot, 1))
            cx.issue('copy_if', dst, data, target)
            cx.release(data)
        cx.release(target)
    return (size, clipped, valid, level, source, grouped, counts,
            binary('copy', camera), history, binary('copy', level), invalid)


def _leaf(group, count, prior, boundaries):
    cx = _conv.Context(group)
    layout = ((count, 6), (count, 1), (count, 2), (1, 16), (1, 4), (1, 2), (1, max(1, boundaries)), (1, 1),
              (1, 4), (prior, 2), (prior, 1), (1, 1))
    for name, shape in zip(BINDING.reads, layout, strict=True):
        cx.fields[name] = cx.temp(*shape)
    targets = tuple(tile.slot for tile in emit(cx, boundaries))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout) + len(targets)

    @nki.jit
    def kernel(bounds, visible, ids, matrix, camera, pixels, limits, margin, old_cam, old_ids, old_level, reset):
        inputs = (bounds, visible, ids, matrix, camera, pixels, limits, margin, old_cam, old_ids, old_level, reset)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, data in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=data)
        _conv.execute_ops(slots, ops)
        outputs = tuple(nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(layout)])


def build(m=None, G=1, *, instances=None, previous_slots=None, boundaries=1):
    if instances is None:
        return _conv.LocalPlan(lambda frame, launch: run(frame, launch, m, G))
    prior = instances if previous_slots is None else previous_slots
    key = (__name__, G, instances, prior, boundaries)

    def factory():
        return _leaf(G, max(1, instances), max(1, prior), boundaries)

    return factory() if m is None else m.cache(key, factory)


def _words(values, dtype):
    return np.ascontiguousarray(values[..., None], dtype=dtype).view(np.uint16)


def _decode(words, dtype):
    return words.astype(np.uint16).view(dtype)[..., 0]


def run(frame, launch, model=None, G=1):
    """Marshal external frame ports only; all decisions and history writes are device outputs."""
    bounds, mask, ids, matrix, cameras, pixels, limits, margin, previous, reset = frame
    if frame.dtype != np.float32:
        raise TypeError('kernel requires float32 bounds')
    mask = np.asarray(mask, bool)
    envs, channels, count = mask.shape
    views = (envs, channels)
    if bounds.shape != (envs, count, 6) or np.shape(matrix) != (*views, 4, 4):
        raise ValueError('incompatible visibility or camera shapes')
    ids = np.broadcast_to(ids, (envs, count))
    cameras = np.broadcast_to(cameras, views)
    pixels = np.broadcast_to(np.asarray(pixels, np.float32), (*views, 2))
    limits = np.asarray(limits, np.float32)
    margin = np.asarray(margin, np.float32)
    if (limits.ndim != 1 or not np.isfinite(limits).all() or (limits <= 0).any() or (limits[1:] >= limits[:-1]).any()
            or margin.ndim or not 0 <= margin < 1 or not np.isfinite(pixels).all() or (pixels <= 0).any()):
        raise ValueError('invalid thresholds, hysteresis or resolution')
    if (any(field.dtype.kind not in 'iu' or (field < 0).any() for field in (ids, cameras))
            or (ids > np.iinfo(np.int32).max).any()):
        raise ValueError('invalid IDs')
    if previous is not None and (previous.camera_id.shape != views or previous.instance_id.ndim != 3
                                 or previous.instance_id.shape[:2] != views
                                 or previous.level.shape != previous.instance_id.shape):
        raise ValueError('incompatible history shapes')
    prior = previous.level.shape[2] if previous is not None else count
    if not channels or not envs:
        slots = np.empty(mask.shape, np.int32)
        state = LodHistory(cameras.copy(), slots.copy(), slots.copy())
        return RenderInstanceLod(np.empty(mask.shape, np.float32), mask.copy(), mask.copy(), slots, slots.copy(),
                                 slots.copy(), np.empty((*views, len(limits) + 1), np.int32), state)
    leaf = build(model, G, instances=count, previous_slots=prior, boundaries=len(limits))
    if not prior or previous is None:
        empty = np.full((*views, max(1, prior)), -1, np.int32)
        previous = LodHistory(np.zeros(views, np.uint64), empty, empty)
    if not count:
        bounds = np.zeros((envs, 1, 6), np.float32)
        mask = np.zeros((*views, 1), bool)
        ids = np.zeros((envs, 1), np.int32)
    width = 128 * G
    results = [[] for name in BINDING.writes]
    for channel in range(channels):
        inputs = (bounds, mask[:, channel], _words(ids, np.int32), np.asarray(matrix)[:, channel],
                  _words(cameras[:, channel], np.uint64), pixels[:, channel],
                  np.broadcast_to(limits if len(limits) else 0., (envs, max(1, len(limits)))),
                  np.broadcast_to(margin, (envs,)), _words(previous.camera_id[:, channel], np.uint64),
                  _words(previous.instance_id[:, channel], np.int32), previous.level[:, channel],
                  np.broadcast_to(reset, (envs,)))
        pieces = [[] for name in results]
        for start in range(0, envs, width):
            index = np.arange(start, start + width)
            index[index >= envs] = 0
            args = tuple(np.ascontiguousarray(data[index], np.float32).reshape(shape)
                         for data, shape in zip(inputs, leaf.shapes, strict=True))
            for parts, output in zip(pieces, launch(leaf, *args), strict=True):
                parts.append(output.reshape(width, *output.shape[2:]))
        for result, parts in zip(results, pieces, strict=True):
            result.append(np.concatenate(parts)[:envs])
    size, clipped, valid, level, source, grouped, counts, camera, history, saved, bad = (
        np.stack(parts, axis=1) for parts in results)
    if (bad >= 4).any():
        raise ValueError('duplicate visible instance ID')
    if bad.any():
        raise ValueError('visible box has no valid near-clipped projection')
    state = LodHistory(_decode(camera[:, :, 0], np.uint64).astype(cameras.dtype),
                       _decode(history[:, :, :count], np.int32), saved[:, :, :count, 0].astype(np.int32))
    return RenderInstanceLod(size[:, :, :count, 0], clipped[:, :, :count, 0].astype(bool),
                             valid[:, :, :count, 0].astype(bool), level[:, :, :count, 0].astype(np.int32),
                             source[:, :, :count, 0].astype(np.int32), _decode(grouped[:, :, :count], np.int32),
                             counts[..., 0].astype(np.int32), state)


def render_instance_lod(world_aabb, visible, instance_id, world_to_clip, camera_id, resolution,
                        thresholds, hysteresis=0., previous=None, reset=False):
    frame = Frame(world_aabb, visible, instance_id, world_to_clip, camera_id, resolution,
                  thresholds, hysteresis, previous, reset)
    return run(frame, lambda leaf, *args: leaf.simulate_batch(*args))
