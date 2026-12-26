"""All-pairs Poly6 SPH, vectorized over independent targets and environments."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_density', ('pos', 'mass', 'valid', 'smoothing_length'),
                  ('neighbor_id', 'neighbor_valid', 'density'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _accumulate(cx, terms):
    """Extract one minimum at a time, retaining repeated equal contributions."""
    density = cx.binary('fill', terms[0], 0.)
    while terms:
        least = terms.pop()
        for other in terms:
            swap = cx.binary('greater', least, other)
            smaller = cx.select(swap, other, least)
            cx.issue('copy_if', other, least, swap)
            _release(cx, least, swap)
            least = smaller
        cx.issue('add', density, density, least)
        cx.release(least)
    return density


def emit(cx, pos, mass, valid, smoothing_length):
    """Borrow raw particle tiles and a single h per environment; return three resident fields."""
    count = mass.shape[0]
    ids = cx.temp(count, count, nl.int32)
    flags = cx.temp(count, count, nl.int32)
    mask = cx.binary('copy', valid)
    clean_mass = cx.select(mask, mass, 0.)
    clean_pos = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean_pos.cols(axis), pos.cols(axis), mask)

    radius2 = cx.binary('mul', smoothing_length)
    radius3 = cx.binary('mul', radius2, smoothing_length)
    coefficient = cx.binary('fill', radius3, 315 / (64 * pi))
    peak = emit_div(cx, coefficient, radius3, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    _release(cx, radius3, coefficient)
    ones = cx.binary('fill', mass, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    cx.release(radius2)
    xyz_ones = cx.binary('fill', pos, 1.)
    terms = []
    for source in range(count):
        delta = cx.binary('mul_rows', xyz_ones, clean_pos.rows(source, 1))
        cx.issue('sub', delta, clean_pos, delta)
        squared = emit_dot3(cx, delta, delta)
        cx.release(delta)
        active = cx.binary('greater', limit, squared)
        cx.issue('mul', active, active, mask)
        cx.issue('mul_rows', active, active, mask.rows(source, 1))
        cx.issue('copy', flags.cols(source), active)
        index = cx.temp(count, 1, nl.int32)
        cx.issue('fill', index, index, source)
        cx.issue('fill', ids.cols(source), ids.cols(source), -1)
        cx.issue('copy_if', ids.cols(source), index, active)
        cx.release(index)

        cx.issue('mul_rows', squared, squared, inverse)
        cx.issue('sub', squared, ones, squared)
        factor = cx.select(active, squared, 0.)
        _release(cx, squared, active)
        term = cx.binary('mul', factor)
        cx.issue('mul', term, term, factor)
        cx.issue('mul_rows', term, term, peak)
        cx.issue('mul_rows', term, term, clean_mass.rows(source, 1))
        cx.release(factor)
        terms.append(term)
    _release(cx, mask, clean_mass, clean_pos, peak, inverse, ones, limit, xyz_ones)
    return ids, flags, _accumulate(cx, terms)


def build(m=None, G=1, *, count=1):
    if type(count) is not int or count < 1:
        raise ValueError('expected a positive particle count')
    if m is not None:
        return m.cache((__name__, G, count), lambda: build(G=G, count=count))
    cx = Context(G)
    inputs = cx.temp(count, 3), cx.temp(count, 1), cx.temp(count, 1, nl.int32), cx.temp(1, 1)
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, mass, valid, smoothing_length):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=pos)
        nisa.dma_copy(dst=slots[1], src=mass)
        nisa.dma_copy(dst=slots[2], src=valid)
        nisa.dma_copy(dst=slots[3], src=smoothing_length)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:4], (np.float32, np.float32, np.int32, np.float32))


def run(pos, mass, valid, smoothing_length, *, G=1):
    """Simulate the reference array interface at float32 precision."""
    pos = np.asarray(pos)
    mass = np.asarray(mass, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    radius = np.asarray(smoothing_length, dtype=np.float32)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nparticle, 3)')
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('mass and valid must match the environment and particle axes')
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('h must be a positive finite scalar')
    nenv, count = mass.shape
    pairs = (nenv, count, count)
    outputs = np.empty(pairs, np.int32), np.empty(pairs, bool), np.empty(mass.shape, np.float32)
    if count and nenv:
        kernel = build(G=G, count=count)
        data = SimpleNamespace(nenv=nenv, pos=pos, mass=mass, valid=valid,
                               smoothing_length=np.broadcast_to(radius, (nenv,)))
        width = 128 * G
        for batch, args in enumerate(kernel.batches(data)):
            for target, result in zip(outputs, kernel.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
