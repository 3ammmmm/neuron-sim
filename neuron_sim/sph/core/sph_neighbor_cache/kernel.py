"""Buffered SPH pairs and Poly6 density, with HBM state passed between launches."""

from itertools import combinations
from math import pi
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.types import Binding

_STATE = ('ref_pos', 'ref_id', 'ref_valid', 'ref_h', 'ref_skin', 'pair')
BINDING = Binding('sph_neighbor_cache', ('pos', 'mass', 'valid', 'particle_id', 'smoothing_length', 'skin', *_STATE),
                  (*_STATE, 'rebuild', 'candidate_valid', 'pair_valid', 'density'))


class NeighborCache(NamedTuple):
    pos: np.ndarray
    particle_id: np.ndarray
    valid: np.ndarray
    smoothing_length: np.ndarray
    skin: np.ndarray
    pair: np.ndarray


def _different(cx, left, right):
    result = cx.binary('greater', left, right)
    smaller = cx.binary('greater', right, left)
    cx.issue('add', result, result, smaller)
    cx.release(smaller)
    return result


def _update(cx, pos, active, ids, radius, skin, ref_pos, ref_id, ref_valid, ref_h, ref_skin):
    count = active.shape[0]
    changes = _different(cx, radius, ref_h)
    resized = _different(cx, skin, ref_skin)
    cx.issue('add', changes, changes, resized)
    cx.release(resized)
    changed = _different(cx, active, ref_valid)
    for col in range(ids.shape[1]):
        mismatch = _different(cx, ids.cols(col), ref_id.cols(col))
        cx.issue('mul', mismatch, mismatch, active)
        cx.issue('add', changed, changed, mismatch)
        cx.release(mismatch)
    delta = cx.binary('sub', pos, ref_pos)
    squared = emit_dot3(cx, delta, delta)
    cx.release(delta)
    limit = cx.binary('mul', skin)
    cx.issue('scale', limit, limit, .25)
    ones = cx.binary('fill', active, 1.)
    limits = cx.binary('mul_rows', ones, limit)
    moved = cx.binary('greater', squared, limits)
    cx.issue('mul', moved, moved, active)
    cx.issue('add', changed, changed, moved)
    _release(cx, squared, limit, limits, moved)
    for index in range(count):
        cx.issue('add', changes, changes, changed.rows(index, 1))
    rebuild = cx.binary('ge', changes, 1.)
    mask = cx.binary('mul_rows', ones, rebuild)
    for current, old in ((pos, ref_pos), (ids, ref_id)):
        for col in range(current.shape[1]):
            cx.issue('copy_if', old.cols(col), current.cols(col), mask)
    _release(cx, changes, changed, mask, ones)
    return rebuild


def _old_keys(cx, pair, count):
    keys = cx.binary('scale', pair.cols(0), count)
    cx.issue('add', keys, keys, pair.cols(1))
    packed = cx.temp(1, pair.shape[0])
    for index in range(pair.shape[0]):
        cx.issue('copy', packed.cols(index), keys.rows(index, 1))
    cx.release(keys)
    return packed


def _contains(cx, keys, key):
    diff = cx.binary('offset', keys, -key)
    cx.issue('mul', diff, diff, diff)
    minimum = cx.temp(1, 1)
    cx.issue('min_cols', minimum, diff)
    found = cx.binary('le', minimum, 0.)
    _release(cx, diff, minimum)
    return found


def emit(cx, pos, mass, valid, ids, radius, skin, ref_pos, ref_id, ref_valid, ref_h, ref_skin, pair):
    """Update reference tiles in place; compact i<j edges in stable slot order."""
    count, capacity = mass.shape[0], pair.shape[0]
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    finite = cx.binary('le', mass, float(np.finfo(np.float32).max))
    cx.issue('mul', active, active, finite)
    cx.issue('mul', active, active, valid)
    _release(cx, finite, zero)
    rebuild = _update(cx, pos, active, ids, radius, skin, ref_pos, ref_id, ref_valid, ref_h, ref_skin)
    clean = cx.select(active, mass, 0.)
    radius2 = cx.binary('mul', radius)
    radius3 = cx.binary('mul', radius2, radius)
    coeff = cx.binary('fill', radius, 315 / (64 * pi))
    peak = emit_div(cx, coeff, radius3, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    cutoff = cx.binary('add', radius, skin)
    cx.issue('mul', cutoff, cutoff, cutoff)
    _release(cx, radius3, coeff)
    terms = [cx.binary('mul_rows', clean, peak)]
    terms.extend(cx.binary('fill', mass, 0.) for _ in range(count - 1))

    keys = _old_keys(cx, pair, count)
    ones = cx.binary('fill', pair.cols(0), 1.)
    replace = cx.binary('mul_rows', ones, rebuild)
    blank = cx.binary('fill', ones, -1.)
    for col in range(2):
        cx.issue('copy_if', pair.cols(col), blank, replace)
    cx.release(blank)
    remaining = cx.temp(capacity, 1)
    for index in range(capacity):
        cx.issue('fill', remaining.rows(index, 1), remaining.rows(index, 1), index)
    flags = cx.binary('fill', ones, 0.)
    for left, right in combinations(range(count), 2):
        delta = cx.binary('sub', pos.rows(left, 1), pos.rows(right, 1))
        dist = emit_dot3(cx, delta, delta)
        enabled = cx.binary('mul', active.rows(left, 1), active.rows(right, 1))
        fresh = cx.binary('greater', cutoff, dist)
        cx.issue('mul', fresh, fresh, enabled)
        candidate = _contains(cx, keys, left * count + right)
        cx.issue('copy_if', candidate, fresh, rebuild)
        inside = cx.binary('greater', radius2, dist)
        cx.issue('mul', inside, inside, candidate)
        _release(cx, delta, enabled, fresh)

        advance = cx.binary('mul_rows', ones, candidate)
        slot = cx.binary('mul', remaining)
        cx.issue('le', slot, slot, 0.)
        cx.issue('sub', remaining, remaining, advance)
        write = cx.binary('mul', slot, advance)
        cx.issue('mul', write, write, replace)
        for col, endpoint in enumerate((left, right)):
            value = cx.binary('fill', ones, endpoint)
            cx.issue('copy_if', pair.cols(col), value, write)
            cx.release(value)
        live = cx.binary('mul_rows', slot, inside)
        cx.issue('add', flags, flags, live)
        _release(cx, advance, slot, write, live, candidate)

        cx.issue('mul', dist, dist, inverse)
        cx.issue('scale', dist, dist, -1.)
        cx.issue('offset', dist, dist, 1.)
        base = cx.select(inside, dist, 0.)
        weight = cx.binary('mul', base)
        cx.issue('mul', weight, weight, base)
        cx.issue('mul', weight, weight, peak)
        for target, source in ((left, right), (right, left)):
            cx.issue('mul', terms[(source - target) % count].rows(target, 1), weight, clean.rows(source, 1))
        _release(cx, inside, dist, base, weight)
    candidates = cx.binary('ge', pair.cols(0), 0.)
    _release(cx, clean, radius2, peak, inverse, cutoff, keys, ones, replace, remaining)
    return ref_pos, ref_id, active, radius, skin, pair, rebuild, candidates, flags, _accumulate(cx, terms)


def build(m=None, G=1, *, count=1):
    if type(count) is not int or count < 1:
        raise ValueError('expected positive particle count')
    if m is not None:
        return m.cache((__name__, G, count), lambda: build(G=G, count=count))
    cx = Context(G)
    capacity = max(1, count * (count - 1) // 2)
    frame = ((count, 3), (count, 1), (count, 1), (count, 4), (1, 1), (1, 1))
    inputs = [cx.temp(*shape) for shape in (*frame, frame[0], frame[3], frame[2], frame[4], frame[5], (capacity, 2))]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(pos, mass, valid, particle_id, smoothing_length, skin,
               ref_pos, ref_id, ref_valid, ref_h, ref_skin, pair):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (pos, mass, valid, particle_id, smoothing_length, skin,
                ref_pos, ref_id, ref_valid, ref_h, ref_skin, pair)
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)])


def _words(ids):
    return np.ascontiguousarray(ids, np.uint64).view(np.uint16).reshape(*ids.shape, 4)


def run(pos, mass, valid, particle_id, smoothing_length, skin, cache=None, *, G=1, launch=None):
    """Simulate one float32 frame; pass the returned cache unchanged to the next frame."""
    pos, mass = np.asarray(pos), np.asarray(mass, np.float32)
    valid, ids = np.asarray(valid, bool), np.asarray(particle_id)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if any(field.shape != pos.shape[:2] for field in (mass, valid, ids)) or ids.dtype.kind not in 'iu':
        raise ValueError('expected mass, valid and integer particle_id (env, particle)')
    nenv, count = mass.shape
    radius, skin = (np.broadcast_to(np.asarray(value, np.float32), (nenv,)) for value in (smoothing_length, skin))
    if (not np.isfinite(radius + skin).all() or (radius <= 0).any() or (skin < 0).any()
            or not np.isfinite(pos[valid & np.isfinite(mass) & (mass > 0)]).all()):
        raise ValueError('expected finite active positions, positive support and nonnegative skin')
    capacity = count * (count - 1) // 2
    if (cache is None or cache.pos.shape != pos.shape or cache.pos.dtype != pos.dtype
            or cache.particle_id.dtype != ids.dtype):
        cache = NeighborCache(np.zeros_like(pos), np.zeros_like(ids), np.zeros_like(valid), np.zeros_like(radius),
                              np.zeros_like(skin), np.full((nenv, capacity, 2), -1, np.int32))
    old_pair = cache.pair if capacity else np.full((nenv, 1, 2), -1, np.int32)
    data = SimpleNamespace(nenv=nenv, pos=pos, mass=mass, valid=valid, particle_id=_words(ids),
                           smoothing_length=radius, skin=skin, ref_pos=cache.pos, ref_id=_words(cache.particle_id),
                           ref_valid=cache.valid, ref_h=cache.smoothing_length, ref_skin=cache.skin, pair=old_pair)
    ref_pos, ref_id = np.empty_like(pos), np.empty((*mass.shape, 4), np.uint16)
    active, ref_h, ref_skin = np.empty_like(valid), np.empty_like(radius), np.empty_like(skin)
    pair, rebuild = np.empty_like(old_pair), np.empty(nenv, bool)
    candidates, flags = (np.empty(old_pair.shape[:2], bool) for _ in range(2))
    density = np.empty_like(mass)
    targets = ref_pos, ref_id, active, ref_h, ref_skin, pair, rebuild, candidates, flags, density
    if nenv:
        kernel = build(G=G, count=max(count, 1))
        if not count:
            for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
                if not getattr(data, name).size:
                    setattr(data, name, np.zeros((nenv, *shape[2:]), np.float32))
        width = 128 * G
        for batch, args in enumerate(kernel.batches(data)):
            outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
            for target, output in zip(targets, outputs, strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                if chunk.size:
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    pair = pair[:, :capacity]
    state = NeighborCache(ref_pos, ref_id.view(np.uint64).reshape(mass.shape).astype(ids.dtype), active,
                          ref_h, ref_skin, pair)
    return dict(cache=state, rebuild=rebuild, pair=pair, candidate_valid=candidates[:, :capacity],
                pair_valid=flags[:, :capacity], density=density)
