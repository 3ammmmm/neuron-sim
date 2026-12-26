"""Snapshot SPH density normalization with directed, device-filtered support."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sph_density_reinit',
                  ('mass', 'density', 'kernel_weight', 'valid', 'boundary', 'update_mask',
                   'reference_density', 'pressure_coefficient'),
                  ('numerator', 'denominator', 'neighbor_count', 'updated', 'density', 'pressure'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _positive(cx, value, zero):
    positive = cx.binary('greater', value, zero)
    finite = cx.binary('le', value, float(np.finfo(np.float32).max))
    cx.issue('mul', positive, positive, finite)
    cx.release(finite)
    return positive


def emit(cx, mass, density, kernel_weight, valid, boundary, update_mask,
         reference_density, pressure_coefficient, *, min_neighbors=1):
    zero = cx.binary('fill', mass, 0.)
    active = _positive(cx, mass, zero)
    good_density = _positive(cx, density, zero)
    cx.issue('mul', active, active, good_density)
    cx.issue('mul', active, active, valid)
    cx.release(good_density)
    fluid = cx.select(boundary, zero, active)
    clean_mass = cx.select(active, mass, 0.)
    safe_density = cx.select(active, density, 1.)
    volume = emit_div(cx, clean_mass, safe_density, seed=_exact, steps=0)
    cx.release(safe_density)

    numerator, denominator, count = (cx.binary('copy', zero) for _ in range(3))
    for source in range(mass.shape[0]):
        column = kernel_weight.cols(source)
        sample = _positive(cx, column, zero)
        cx.issue('mul', sample, sample, fluid)
        cx.issue('mul_rows', sample, sample, active.rows(source, 1))
        weight = cx.select(sample, column, 0.)
        diagonal = sample.rows(source, 1)
        cx.issue('fill', diagonal, diagonal, 0.)
        cx.issue('add', count, count, sample)
        for total, field in ((numerator, clean_mass), (denominator, volume)):
            cx.issue('mul_rows', sample, weight, field.rows(source, 1))
            cx.issue('add', total, total, sample)
        _release(cx, sample, weight)
    _release(cx, active, clean_mass, volume)

    updated = cx.binary('ge', count, min_neighbors)
    positive = cx.binary('greater', denominator, zero)
    cx.issue('mul', updated, updated, positive)
    cx.issue('mul', updated, updated, update_mask)
    cx.release(positive)
    safe = cx.select(updated, denominator, 1.)
    candidate = emit_div(cx, numerator, safe, seed=_exact, steps=0)
    result = cx.select(updated, candidate, density)
    _release(cx, safe, candidate)
    pressure = cx.select(fluid, result, 0.)
    for op, material in (('sub', reference_density), ('mul', pressure_coefficient)):
        clean = cx.select(fluid, material, 0.)
        cx.issue(op, pressure, pressure, clean)
        cx.release(clean)
    _release(cx, fluid, zero)
    neighbors, flags = (cx.temp(*mass.shape, nl.int32) for _ in range(2))
    cx.issue('copy', neighbors, count)
    cx.issue('copy', flags, updated)
    _release(cx, count, updated)
    return numerator, denominator, neighbors, flags, result, pressure


def build(m=None, G=1, *, count=1, min_neighbors=1):
    if type(count) is not int or count < 1:
        raise ValueError('expected a positive particle count')
    if not isinstance(min_neighbors, (int, np.integer)) or min_neighbors < 1:
        raise ValueError('min_neighbors must be a positive integer')
    if m is not None:
        return m.cache((__name__, G, count, min_neighbors),
                       lambda: build(G=G, count=count, min_neighbors=min_neighbors))
    cx = Context(G)
    masks = ('valid', 'boundary', 'update_mask')
    inputs = tuple(cx.temp(count, count if name == 'kernel_weight' else 1,
                           nl.int32 if name in masks else nl.float32) for name in BINDING.reads)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, min_neighbors=int(min_neighbors)))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(mass, density, kernel_weight, valid, boundary, update_mask, reference_density, pressure_coefficient):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, field in enumerate((mass, density, kernel_weight, valid, boundary, update_mask,
                                     reference_density, pressure_coefficient)):
            nisa.dma_copy(dst=slots[idx], src=field)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name in masks else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def run(mass, density, kernel_weight, valid, boundary, update_mask, reference_density,
        pressure_coefficient, *, min_neighbors=1, eos='linear', G=1):
    """Pack the density-reinit arrays, simulate physical batches and restore logical dtypes."""
    density = np.asarray(density)
    if density.ndim != 2 or density.dtype != np.float32:
        raise ValueError('expected float32 density (env, particle)')
    if eos != 'linear':
        raise ValueError(f'Unsupported SPH equation of state: {eos!r}')
    nenv, count = density.shape
    data = SimpleNamespace(nenv=nenv, density=density, mass=np.asarray(mass), valid=np.asarray(valid, bool),
                           boundary=np.asarray(boundary, bool), kernel_weight=np.asarray(kernel_weight),
                           update_mask=np.broadcast_to(np.asarray(update_mask, bool), density.shape),
                           reference_density=np.broadcast_to(reference_density, density.shape),
                           pressure_coefficient=np.broadcast_to(pressure_coefficient, density.shape))
    if not data.mass.shape == data.valid.shape == data.boundary.shape == density.shape:
        raise ValueError('particle fields must match density')
    if data.kernel_weight.shape != (nenv, count, count):
        raise ValueError('expected kernel_weight (env, particle, particle)')
    types = {'updated': bool, 'neighbor_count': np.int32}
    result = {name: np.empty(density.shape, types.get(name, np.float32)) for name in BINDING.writes}
    if not density.size:
        return result
    kernel = build(G=G, count=count, min_neighbors=min_neighbors)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, tile in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, count)[:len(chunk)]
    return result


sph_density_reinit = run
