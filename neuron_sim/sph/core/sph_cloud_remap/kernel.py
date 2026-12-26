"""Conservative, runtime-addressed transfer between two SPH clouds."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core.sph_thermal_resample.kernel import _execute, _Tiles
from neuron_sim.types import Binding

_AMOUNTS = ('mass', 'momentum', 'heat_capacity', 'heat', 'species_mass')
BINDING = Binding('sph_cloud_remap', ('pos', 'vel', 'mass', 'temperature', 'heat_capacity', 'concentration',
                  'valid', 'target_pos', 'target_valid', 'smoothing_length'),
                  ('source_weight', 'target_weight', 'source_covered', 'target_covered', 'unallocated',
                   *_AMOUNTS, *('unallocated_' + name for name in _AMOUNTS), 'vel', 'temperature', 'concentration'))


def _sum_sources(cx, values, dst=None):
    if dst is None:
        dst = cx.temp(1, values.shape[1])
    return cx.op('sum_sources', values, dst=dst)


def _inverse(cx, values, covered):
    return cx.inv(cx.select(covered, values, 1.))


def emit(cx, source, target, radius):
    """Source rows, target columns; reduce one transported component at a time."""
    valid = source.cols(0)
    enabled = target.rows(0, 1)
    state = cx.choose(valid, source, 0.)
    points = cx.choose(enabled, target, 0.)
    radius2 = cx.mul(radius, radius)
    distance = cx.const(0, source.shape[0], target.shape[1])
    for axis in range(3):
        delta = cx.sub(state.cols(1 + axis), points.rows(1 + axis, 1))
        cx.issue('mul', delta, delta, delta)
        cx.issue('add', distance, distance, delta)
        cx.release(delta)
    base = cx.sub(radius2, distance)
    cx.release(distance)
    zero = cx.const(0)
    cx.op('max', base, zero, dst=base)
    cx.op('times', base, cx.inv(radius2), dst=base)
    kernel = cx.mul(base, base)
    for factor in (base, valid, enabled):
        cx.op('times', kernel, factor, dst=kernel)
    cx.release(base)
    outgoing = cx.total(kernel)
    incoming = _sum_sources(cx, kernel)
    covered = cx.op('gt', outgoing, zero)
    received = cx.op('gt', incoming, zero)
    missing = cx.sub(valid, covered)
    forward = cx.mul(kernel, _inverse(cx, outgoing, covered))
    reverse = cx.mul(kernel, _inverse(cx, incoming, received))
    cx.release(kernel)

    mass, capacity = state.cols(4), state.cols(5)
    channels = state.shape[1] - 10
    amounts = cx.temp(source.shape[0], 6 + channels)
    cx.issue('copy', amounts.cols(0), mass)
    cx.op('times', state.cols(7, 3), mass, dst=amounts.cols(1, 3))
    cx.issue('copy', amounts.cols(4), capacity)
    cx.issue('mul', amounts.cols(5), capacity, state.cols(6))
    cx.op('times', state.cols(10, channels), mass, dst=amounts.cols(6, channels))
    remainder = _sum_sources(cx, cx.mul(amounts, missing))
    totals = cx.temp(6 + channels, target.shape[1])
    for component in range(6 + channels):
        weighted = cx.mul(forward, amounts.cols(component))
        _sum_sources(cx, weighted, totals.rows(component, 1))
        cx.release(weighted)
    total_mass, total_capacity = totals.rows(0, 1), totals.rows(4, 1)
    inv_mass = _inverse(cx, total_mass, cx.op('gt', total_mass, zero))
    inv_capacity = _inverse(cx, total_capacity, cx.op('gt', total_capacity, zero))
    recovered = cx.stack(cx.mul(totals.rows(1, 3), inv_mass), cx.mul(totals.rows(5, 1), inv_capacity),
                         cx.mul(totals.rows(6, channels), inv_mass))
    return forward, reverse, covered, received, missing, totals, remainder, recovered


def build(m=None, G=1, *, sources=1, targets=1, channels=1):
    if m is not None:
        return m.cache((__name__, G, sources, targets, channels),
                       lambda: build(G=G, sources=sources, targets=targets, channels=channels))
    if min(sources, targets) < 0 or channels < 1:
        raise ValueError('invalid cloud dimensions')
    cx = _Tiles(G)
    inputs = cx.temp(max(1, sources), 10 + channels), cx.temp(4, max(1, targets)), cx.temp(1, 1)
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    ops, shapes = tuple(cx.ops), tuple(cx.shapes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(source, target, radius):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=source)
        nisa.dma_copy(dst=slots[1], src=target)
        nisa.dma_copy(dst=slots[2], src=radius)
        for instruction in ops:
            if instruction[0] == 'sum_sources':
                dst = _conv._view(slots, instruction[1]).permute((0, 1, 3, 2))
                src = _conv._view(slots, instruction[2]).permute((0, 1, 3, 2))
                nisa.tensor_reduce(dst=dst, data=src, axis=(3,), op=nl.add, engine=nisa.vector_engine)
            else:
                _execute(slots, (instruction,))
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], input_names=('source', 'target', 'radius'),
                        output_names=(*BINDING.writes[:5], 'totals', 'remainder', 'recovered'))


def _run(data, G, launch):
    valid = np.asarray(data['valid'], bool)
    enabled = np.asarray(data['target_valid'], bool)
    if valid.ndim != 2 or enabled.ndim != 2 or len(valid) != len(enabled):
        raise ValueError('expected valid (E,S) and target_valid (E,T)')
    nenv, sources = valid.shape
    targets = enabled.shape[1]
    concentration = np.asarray(data['concentration'])
    if concentration.ndim != 3 or not concentration.shape[2]:
        raise ValueError('expected concentration (E,S,C), C > 0')
    channels = concentration.shape[2]
    radius = np.asarray(data['smoothing_length'], np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected finite positive scalar smoothing_length')

    def field(name, width=None, mask=valid):
        values = np.asarray(data[name], np.float32)
        shape = mask.shape if width is None else (*mask.shape, width)
        if values.shape != shape or not np.isfinite(values[mask]).all():
            raise ValueError(name)
        if name in ('mass', 'heat_capacity') and (values[mask] <= 0).any():
            raise ValueError(name)
        if name == 'concentration' and ((values[mask] < 0) | (values[mask] > 1)).any():
            raise ValueError(name)
        return values[..., None] if width is None else values

    source = np.concatenate((valid[..., None], field('pos', 3), field('mass'), field('heat_capacity'),
                             field('temperature'), field('vel', 3), field('concentration', channels)), axis=2)
    target = np.concatenate((enabled[..., None], field('target_pos', 3, enabled)), axis=2)
    if not sources:
        source = np.zeros((nenv, 1, 10 + channels), np.float32)
    if not targets:
        target = np.zeros((nenv, 1, 4), np.float32)
    packed = SimpleNamespace(nenv=nenv, source=source, target=target.swapaxes(1, 2),
                             radius=np.broadcast_to(radius, (nenv, 1, 1)))
    kernel = build(G=G, sources=sources, targets=targets, channels=channels)
    rows, cols = max(1, sources), max(1, targets)
    shapes = ((rows, cols), (rows, cols), (rows, 1), (1, cols), (rows, 1), (6 + channels, cols),
              (1, 6 + channels), (4 + channels, cols))
    outputs = [np.empty((nenv, *shape), np.float32) for shape in shapes]
    for batch, args in enumerate(kernel.batches(packed)):
        start = batch * 128 * G
        for dest, tile in zip(outputs, launch(kernel, args), strict=True):
            part = dest[start:start + 128 * G]
            part[:] = tile.reshape(128 * G, *dest.shape[1:])[:len(part)]
    forward, reverse, covered, received, missing, totals, remainder, recovered = outputs
    result = dict(source_weight=forward[:, :sources, :targets], target_weight=reverse[:, :sources, :targets],
                  source_covered=covered[:, :sources, 0].astype(bool),
                  target_covered=received[:, 0, :targets].astype(bool),
                  unallocated=missing[:, :sources, 0].astype(bool))
    for prefix, values in (('', totals[:, :, :targets].swapaxes(1, 2)), ('unallocated_', remainder[:, 0])):
        parts = values[..., 0], values[..., 1:4], values[..., 4], values[..., 5], values[..., 6:]
        result.update((prefix + name, part) for name, part in zip(_AMOUNTS, parts, strict=True))
    fields = recovered[:, :, :targets].swapaxes(1, 2)
    result.update(vel=fields[..., :3], temperature=fields[..., 3], concentration=fields[..., 4:])
    return result


def run(pos, vel, mass, temperature, heat_capacity, concentration, valid, target_pos, target_valid,
        smoothing_length, *, G=1):
    """Run the cloud-remap array interface in the NKI simulator at float32 precision."""
    return _run(locals(), G, lambda kernel, args: kernel.simulate_batch(*args))


sph_cloud_remap = run
