"""One resident SPH step over a freshly compacted device pair list."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core.sph_cell_neighbors import kernel as sph_cell_neighbors
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.sph.core.sph_viscosity import kernel as sph_viscosity
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.sph.core.sph_pressure_step.kernel import _masked_xyz, _positive
from neuron_sim.types import Binding

BINDING = Binding('sph_fluid_step',
                  ('pos', 'vel', 'mass', 'valid', 'reference_density', 'pressure_coefficient',
                   'viscosity', 'external_force', 'dt'),
                  ('cell', 'particle_id', 'pair', 'pair_valid', 'count', 'overflow', 'density', 'pressure',
                   'degree', 'pressure_pair', 'pressure_force', 'viscosity_weight', 'viscous_pair',
                   'viscous_force', 'force', 'total_force', 'pos', 'vel', 'bad_mass', 'bad_env'))


def _ends(cx, packed, pair):
    return tuple(sph_viscosity._gather(cx, packed, pair.cols(side)) for side in range(2))


def _poly6(cx, pos, mass, radius, grid):
    squared = cx.binary('mul', radius)
    cube = cx.binary('mul', squared, radius)
    coefficient = cx.binary('fill', radius, 315 / (64 * pi))
    peak = emit_div(cx, coefficient, cube, seed=_exact, steps=0)
    _release(cx, coefficient, cube)
    terms = [cx.binary('mul_rows', mass, peak)]
    gradient = None
    if 'pair' in grid:
        pair = grid['pair']
        packed = cx.temp(mass.shape[0], 4)
        cx.issue('copy', packed.cols(0, 3), pos)
        cx.issue('copy', packed.cols(3), mass)
        left, right = _ends(cx, packed, pair)
        cx.release(packed)
        delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
        distance2 = emit_dot3(cx, delta, delta)
        inverse = emit_recip(cx, squared, seed=_exact, steps=0)
        cx.issue('mul_rows', distance2, distance2, inverse)
        base = cx.binary('fill', distance2, 1.)
        cx.issue('sub', base, base, distance2)
        cx.release(distance2)
        square = cx.binary('mul', base)
        weight = cx.binary('mul', square, base)
        cx.issue('mul_rows', weight, weight, peak)
        cx.issue('scale', peak, peak, -6.)
        cx.issue('mul', peak, peak, inverse)
        cx.issue('mul_rows', square, square, peak)
        gradient = _scale(cx, square, delta)
        _release(cx, base, inverse, square, delta)
        ids = cx.temp(mass.shape[0], 1, nl.int32)
        for index in range(mass.shape[0]):
            row = ids.rows(index, 1)
            cx.issue('fill', row, row, index)
        match = cx.temp(*ids.shape, nl.int32)
        for endpoint in (left, right):
            cx.issue('mul', endpoint.cols(3), endpoint.cols(3), weight)
        for slot in range(pair.shape[0]):
            term = cx.binary('fill', mass, 0.)
            for side, source in enumerate((right, left)):
                target = pair.rows(slot, 1).cols(side)
                value = source.rows(slot, 1).cols(3)
                cx.ops.append(('sph_match', match.ref(), ids.ref(), target.ref()))
                cx.ops.append(('sph_select', term.ref(), value.ref(), match.ref()))
                cx.instructions['Vector'] += 2
            terms.append(term)
        _release(cx, match, ids, weight, left, right)
    _release(cx, peak, squared)
    grid['density'] = _accumulate(cx, terms)
    return gradient


def _pressure_force(cx, mass, gradient, out):
    squared = cx.binary('mul', out['density'])
    usable = _positive(cx, squared)
    safe = cx.select(usable, squared, 1.)
    ratio = emit_div(cx, out['pressure'], safe, seed=_exact, steps=0)
    packed = cx.temp(mass.shape[0], 3)
    for axis, value in enumerate((mass, ratio, usable)):
        cx.issue('copy', packed.cols(axis), value)
    left, right = _ends(cx, packed, out['pair'])
    _release(cx, squared, usable, safe, ratio, packed)
    scale = cx.binary('mul', left.cols(0), right.cols(0))
    cx.issue('neg', scale, scale)
    total = cx.binary('add', left.cols(1), right.cols(1))
    cx.issue('mul', scale, scale, total)
    enabled = cx.binary('mul', left.cols(2), right.cols(2))
    _release(cx, left, right, total)
    magnitude = cx.binary('abs', gradient)
    moving = cx.binary('add', magnitude.cols(0), magnitude.cols(1))
    cx.issue('add', moving, moving, magnitude.cols(2))
    cx.issue('ge', moving, moving, 2.**-149)
    cx.issue('mul', enabled, enabled, moving)
    raw = _scale(cx, scale, gradient)
    first = _masked_xyz(cx, enabled, raw)
    _release(cx, scale, magnitude, moving, enabled, raw, gradient)
    force = out['pressure_pair'] = cx.temp(first.shape[0], 6)
    cx.issue('copy', force.cols(0, 3), first)
    cx.issue('neg', force.cols(3, 3), first)
    previous = cx.fields
    cx.fields = dict(pair=out['pair'], pair_valid=out['pair_valid'], force_i=first,
                     force=out['pressure_force'], count=out['degree'])
    sph_force_accumulate.emit(cx, None, ())
    cx.fields = previous
    cx.release(first)


def _advance(cx, fields, active, mass, out):
    out['force'] = cx.binary('add', out['pressure_force'], out['viscous_force'])
    applied = _masked_xyz(cx, active, fields['external_force'])
    total = out['total_force'] = cx.binary('add', out['force'], applied)
    cx.release(applied)
    step = fields['dt']
    magnitude = cx.binary('abs', step)
    moving = cx.binary('ge', magnitude, 2.**-149)
    enabled = cx.binary('mul_rows', active, moving)
    safe = cx.select(enabled, mass, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    acceleration = _scale(cx, inverse, total)
    _release(cx, safe, inverse, magnitude, moving)
    for name in ('vel', 'pos'):
        derivative = acceleration if name == 'vel' else out['vel']
        update = cx.temp(*derivative.shape)
        for axis in range(3):
            cx.issue('mul_rows', update.cols(axis), derivative.cols(axis), step)
        cx.issue('add', update, fields[name], update)
        out[name] = _masked_xyz(cx, enabled, update, fields[name])
        cx.release(update)
    _release(cx, enabled, acceleration)


def emit(cx, fields, origin, width, radius, capacity):
    size = fields['mass'].shape[0]
    positive = _positive(cx, fields['mass'])
    active = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    valid = cx.temp(size, 1, nl.int32)
    cx.issue('copy', valid, active)
    out = sph_cell_neighbors.emit(cx, fields['pos'], valid, origin, width, radius, capacity)
    if capacity:
        cx.release(out.pop('distance'))
    bad = out['bad_mass'] = cx.temp(size, 1, nl.int32)
    cx.issue('sub', bad, fields['valid'], valid)
    mass = cx.select(active, fields['mass'], 0.)
    length = cx.temp(1, 1)
    cx.issue('fill', length, length, radius)
    gradient = _poly6(cx, fields['pos'], mass, length, out)
    pressure = cx.binary('sub', out['density'], fields['reference_density'])
    cx.issue('mul', pressure, pressure, fields['pressure_coefficient'])
    out['pressure'] = cx.select(active, pressure, 0.)
    cx.release(pressure)
    out.update(degree=cx.temp(size, 1, nl.int32), pressure_force=cx.temp(size, 3), viscous_force=cx.temp(size, 3))
    if capacity:
        _pressure_force(cx, mass, gradient, out)
        out.update(viscosity_weight=cx.temp(capacity, 1), viscous_pair=cx.temp(capacity, 6))
        mask = cx.temp(capacity, 1, nl.int32)
        previous = cx.fields
        cx.fields = dict(fields, valid=valid, density=out['density'], smoothing_length=length,
                         pair=out['pair'], pair_valid=out['pair_valid'], weight=out['viscosity_weight'],
                         forces=out['viscous_pair'], active=mask, net=out['viscous_force'])
        sph_viscosity.emit(cx, None, ())
        cx.fields = previous
        cx.release(mask)
    else:
        for name in ('degree', 'pressure_force', 'viscous_force'):
            cx.issue('fill', out[name], out[name], 0)
    _release(cx, length, valid)
    _advance(cx, fields, active, mass, out)
    _release(cx, active, mass)
    return out


def build(m=None, G=1, *, count=1, capacity=1, origin=(0., 0., 0.), cell_size=1., smoothing_length=1.):
    if type(count) is not int or count < 1 or type(capacity) is not int or capacity < 0:
        raise ValueError('expected positive count and nonnegative capacity')
    grid = np.asarray(origin, np.float32)
    width, radius = (float(np.float32(value)) for value in (cell_size, smoothing_length))
    if grid.shape != (3,) or not np.isfinite((*grid, width, radius)).all() or min(width, radius) <= 0:
        raise ValueError('expected finite xyz origin and positive finite grid sizes')
    offsets = tuple(map(float, grid))
    if m is not None:
        key = (__name__, G, count, capacity, offsets, width, radius)
        return m.cache(key, lambda: build(G=G, count=count, capacity=capacity, origin=offsets,
                                          cell_size=width, smoothing_length=radius))
    cx = _conv.Context(G)
    fields = {name: cx.temp(1 if name in ('viscosity', 'dt') else count,
                            3 if name in ('pos', 'vel', 'external_force') else 1,
                            nl.int32 if name == 'valid' else nl.float32) for name in BINDING.reads}
    out = emit(cx, fields, offsets, width, radius, capacity)
    names = tuple(name for name in BINDING.writes if name in out)
    indices = tuple(out[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(fields) + len(names)

    @nki.jit
    def kernel(pos, vel, mass, valid, reference_density, pressure_coefficient, viscosity, external_force, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, valid, reference_density, pressure_coefficient,
                                      viscosity, external_force, dt)):
            nisa.dma_copy(dst=slots[idx], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in fields)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(fields)], types, output_names=names)


def bind(pos, vel, mass, valid, origin, cell_size, smoothing_length, capacity, reference_density,
         pressure_coefficient, viscosity, external_force, dt, *, eos, G=1):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, size = shape = pos.shape[:2]
    if np.shape(vel) != pos.shape or np.shape(mass) != shape or np.shape(valid) != shape:
        raise ValueError('inconsistent particle shapes')
    mu = np.asarray(viscosity, np.float32)
    if eos != 'linear' or mu.ndim or not np.isfinite(mu) or mu < 0:
        raise ValueError('expected linear EOS and nonnegative finite scalar viscosity')
    if isinstance(capacity, np.integer):
        capacity = int(capacity)
    leaf = build(G=G, count=size, capacity=capacity, origin=origin, cell_size=cell_size,
                 smoothing_length=smoothing_length)
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), mass=np.asarray(mass),
                           valid=np.asarray(valid, bool),
                           reference_density=np.broadcast_to(reference_density, shape),
                           pressure_coefficient=np.broadcast_to(pressure_coefficient, shape),
                           viscosity=np.broadcast_to(mu, (nenv,)),
                           external_force=np.broadcast_to(external_force, pos.shape),
                           dt=np.broadcast_to(dt, (nenv,)))
    return leaf, data


def run(pos, vel, mass, valid, origin, cell_size, smoothing_length, capacity, reference_density,
        pressure_coefficient, viscosity, external_force, dt, *, eos, G=1):
    """Simulate one fused kernel per batch and restore the array interface."""
    leaf, data = bind(pos, vel, mass, valid, origin, cell_size, smoothing_length, capacity, reference_density,
                      pressure_coefficient, viscosity, external_force, dt, eos=eos, G=G)
    particles, xyz = data.mass.shape, data.pos.shape
    pairs = data.nenv, capacity
    shapes = dict(cell=xyz, particle_id=particles, pair=(*pairs, 2), pair_valid=pairs, count=(data.nenv,),
                  overflow=(data.nenv,), density=particles, pressure=particles, degree=particles,
                  pressure_pair=(*pairs, 2, 3), pressure_force=xyz, viscosity_weight=pairs,
                  viscous_pair=(*pairs, 2, 3), viscous_force=xyz, force=xyz, total_force=xyz, pos=xyz, vel=xyz,
                  bad_mass=particles, bad_env=(data.nenv,))
    types = dict(cell=np.int64, particle_id=np.int32, pair=np.int32, pair_valid=bool, count=np.int64,
                 overflow=bool, degree=np.int32, bad_mass=bool, bad_env=bool)
    out = {name: np.empty(shape, types.get(name, np.float32)) for name, shape in shapes.items()}
    width = 128 * G
    for batch, args in enumerate(leaf.batches(data)):
        for name, tile in zip(leaf.output_names, leaf.simulate_batch(*args), strict=True):
            chunk = out[name][batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, *chunk.shape[1:])[:len(chunk)]
    if out.pop('bad_env').any():
        raise ValueError('expected finite active positions')
    return out
