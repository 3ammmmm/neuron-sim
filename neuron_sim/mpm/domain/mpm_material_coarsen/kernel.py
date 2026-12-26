"""Transactional MPM coarsening with device-resident request and source masks."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.domain.mpm_affine_resample import kernel as mpm_affine_resample
from neuron_sim.mpm.domain.mpm_cell_resample import kernel as mpm_cell_resample
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

PARTICLE = mpm_cell_resample.PARTICLE
RECORD = PARTICLE + ('particle_id', 'particle_fraction')
EXTRA = ('target_slot', 'retired', 'reason')
BINDING = Binding('mpm_material_coarsen', RECORD + ('cell', 'request_material', 'count'), RECORD + EXTRA)
Data = make_data_class(BINDING.reads + EXTRA)
Result = namedtuple('Result', ('particles', 'particle_id', 'particle_fraction', *EXTRA))


@dataclass(frozen=True)
class Spec:
    nparticle: int
    nrequest: int
    nhistory: int
    nfraction: int
    origin: tuple = (0., 0., 0.)
    spacing: tuple = (1., 1., 1.)


def _execute(slots, ops):
    for instruction in ops:
        if instruction[0] in ('expand', 'reduce', 'columns', 'eq', 'xor', 'zero'):
            mpm_cell_resample._execute(slots, (instruction,))
        else:
            mpm_affine_resample._execute(slots, (instruction,))


class _Graph(mpm_affine_resample._Graph):
    def __init__(self, cx):
        super().__init__(cx)
        self.rows = mpm_cell_resample._Rows(cx)

    def all_cols(self, tile):
        result = self.cx.temp(tile.shape[0], 1)
        self.cx.issue('min_cols', result, tile)
        return result

    def pair(self, tile):
        size = tile.shape[0]
        return self.rows.expand(tile, size), self.rows.expand(tile, size, size)

    def same(self, tile):
        return self.all_cols(self.rows.equal(*self.pair(tile)))

    def release_except(self, start, keep):
        cx = self.cx
        retained = {tile.slot for tile in keep}
        for slot in range(start, len(cx.shapes)):
            if slot not in retained and slot not in cx.free:
                rows, width = cx.shapes[slot][2:]
                cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _routes(graph, spec):
    cx, rows = graph.cx, graph.rows
    fields, binary = cx.fields, cx.binary
    position, velocity, mass, volume, phase, valid, gradient, affine, history = (fields[name] for name in PARTICLE)
    identity, fraction, cells, material, count = (fields[name] for name in BINDING.reads[9:])
    size, requests = spec.nparticle, spec.nrequest
    expand, total = rows.expand, rows.total
    live = binary('copy', valid)
    points = graph.choose(live, position)
    coord = graph.join([binary('scale', binary('offset', points.cols(axis), -spec.origin[axis]),
                               1. / spec.spacing[axis]) for axis in range(3)])
    point = expand(coord, requests, size)
    lower = expand(binary('copy', cells), size)
    local = graph.sub(point, lower)
    inside = graph.all_cols(graph.mul(graph.not_(binary('greater', lower, point)),
                                      binary('greater', binary('offset', lower, 1.), point)))
    owned = graph.every([inside, expand(live, requests, size),
                         rows.equal(expand(phase, requests, size), expand(material, size))])
    occupancy = total(owned, size)
    duplicate = binary('ge', total(graph.mul(graph.same(cells), graph.same(material)), requests), 2.)
    wanted = binary('copy', count)
    legal = graph.every([binary('ge', material, 0), graph.positive(wanted), graph.not_(duplicate)])
    reducing = graph.mul(legal, binary('greater', occupancy, wanted))
    active = graph.mul(owned, expand(reducing, size))

    def per_slot(values):
        return total(graph.mul(active, expand(values, size)), requests, size)

    bucket = per_slot(binary('offset', rows.ordinal(requests), 1.))
    limit = per_slot(wanted)
    same = graph.mul(graph.same(bucket), expand(graph.positive(bucket), size))
    scratch = len(cx.shapes)
    left, right = graph.pair(binary('copy', identity))
    greater = binary('greater', left, right)
    equal = rows.equal(left, right)
    earlier = greater.cols(0)
    for digit in range(1, 4):
        earlier = graph.add(greater.cols(digit), graph.mul(equal.cols(digit), earlier))
    rank = total(graph.mul(same, earlier), size)
    graph.release_except(scratch, (rank,))
    survivor = binary('greater', limit, rank)
    residue = rank
    for shift in reversed(range((size - 1).bit_length())):
        step = binary('scale', limit, float(1 << shift))
        residue = cx.select(binary('greater', step, residue), residue, graph.sub(residue, step))
    routes = graph.every([same, expand(survivor, size), rows.equal(expand(rank, size), expand(residue, size, size))])
    compatible = graph.same(graph.join([gradient, history]))
    conflict = graph.positive(total(graph.mul(routes, graph.not_(compatible)), size))
    finite = graph.all_cols(graph.finite(graph.join([mass, volume, velocity, affine, gradient, history, fraction])))
    usable = graph.every([finite, graph.positive(mass), graph.positive(volume),
                          graph.all_cols(graph.mul(binary('ge', fraction, 0.), binary('le', fraction, 1.)))])

    def any_member(mask):
        return graph.positive(total(graph.mul(active, expand(mask, requests, size)), size))

    reason = graph.constant(occupancy.shape, 0.)
    for mask, code in ((any_member(conflict), 5), (any_member(graph.not_(usable)), 4),
                       (binary('greater', wanted, occupancy), 2), (graph.not_(graph.positive(occupancy)), 1),
                       (graph.not_(legal), 2), (duplicate, 3)):
        reason = cx.select(mask, graph.constant(mask.shape, float(code)), reason)
    cx.issue('copy', fields['reason'], reason)
    accepted = per_slot(graph.not_(reason))
    routes = graph.mul(routes, expand(accepted, size))
    index = rows.ordinal(size)
    target = total(graph.mul(routes, expand(index, size)), size, size)
    mapping = cx.select(accepted, target, cx.select(live, index, -1.))
    retired = graph.mul(accepted, graph.not_(survivor))
    cx.issue('copy', fields['target_slot'], mapping)
    cx.issue('copy', fields['retired'], retired)
    merged = binary('ge', total(routes, size), 2.)
    frac = total(graph.choose(active, local), requests, size)
    variance = graph.mul(frac, graph.sub(graph.constant(frac.shape, 1.), frac))
    variance = graph.join([binary('scale', variance.cols(axis), spec.spacing[axis] ** 2) for axis in range(3)])
    return routes, merged, retired, variance


def _moments(graph, spec, routes, variance, start, keep):
    cx, rows, size = graph.cx, graph.rows, spec.nparticle
    position, velocity, mass, volume = (cx.fields[key] for key in PARTICLE[:4])
    affine, fraction = cx.fields['affine'], cx.fields['particle_fraction']

    def source(tile):
        return graph.choose(routes, rows.expand(tile, size, size))

    weight = source(mass)
    amount = rows.total(weight, size)
    inverse = emit_recip_or(cx, amount, graph.positive(amount), 0.)

    def mean(tile):
        return graph.mul(rows.total(graph.mul(weight, tile), size), inverse)

    def centered(field):
        values = source(field)
        anchor = graph.choose(routes, rows.expand(field, size))
        center = graph.add(field, mean(graph.sub(values, anchor)))
        return center, graph.sub(values, graph.choose(routes, rows.expand(center, size)))

    center, offset = centered(position)
    speed, delta = centered(velocity)
    support = source(variance)
    moment = mean(graph.add(support, graph.mul(offset, offset)))
    observed = graph.positive(moment)
    reciprocal = emit_recip_or(cx, moment, observed, 0.)
    slopes = []
    for axis in range(3):
        old = source(affine.cols(3 * axis, 3))
        cross = mean(graph.add(graph.mul(old, support), graph.mul(delta.cols(axis), offset)))
        slopes.append(cx.select(observed, graph.mul(cross, reciprocal), mean(old)))
        graph.release_except(start, (*keep, routes, weight, amount, inverse, center, speed, delta, offset,
                                     support, observed, reciprocal, *slopes))
    species = mean(source(fraction))
    species = cx.select(cx.binary('le', species, 1.), species, 1.)
    return dict(particle_mass=amount, volume=rows.total(source(volume), size), particle_position=center,
                particle_velocity=speed, affine=graph.join(slopes), particle_fraction=species)


def emit(cx, spec):
    graph = _Graph(cx)
    start = len(cx.shapes)
    routes, merged, retired, variance = _routes(graph, spec)
    graph.release_except(start, (routes, merged, retired, variance))
    updates = _moments(graph, spec, routes, variance, start, (merged, retired))
    for name in RECORD:
        field = cx.fields[name]
        dtype = cx.dtypes[field.slot]
        if name in updates:
            graph.op('where', field, updates[name], merged)
        cleared = graph.constant(field.shape, 65535 if name == 'particle_id' else 0, dtype)
        graph.op('where', field, cleared, retired)
    graph.release_except(start, ())


def build(m, G=1):
    cx = _conv.Context(G)
    sizes = (m.nparticle, m.nrequest, m.nhistory, m.nfraction)
    if min(sizes) < 1:
        raise ValueError('expected positive capacities')
    widths = (3, 3, 1, 1, 1, 1, 9, 9, m.nhistory, 4, m.nfraction, 3, 1, 1, 1, 1, 1)
    integers = {'material', 'particle_valid', 'particle_id', 'cell', 'request_material', 'count', *EXTRA}
    for name, width in zip(BINDING.reads + EXTRA, widths, strict=True):
        rows = m.nrequest if name in ('cell', 'request_material', 'count', 'reason') else m.nparticle
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(position, velocity, mass, volume, phase, valid, gradient, affine, history, identity, fraction,
               cell, material, count):
        args = (position, velocity, mass, volume, phase, valid, gradient, affine, history, identity, fraction,
                cell, material, count)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _execute(tiles, ops)
        result = tuple(nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs)
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=tiles[slot])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]))


def prepare(particles, particle_id, particle_fraction, cell, material, count, origin=(0, 0, 0), spacing=1.):
    shape = particles.particle_mass.shape
    nenv, size = shape
    history = particles.history.shape[2:]
    tails = ((3,), (3,), (), (), (), (), (3, 3), (3, 3), history)
    if (any(field.shape != (*shape, *tail) for field, tail in zip(particles, tails, strict=True))
            or particle_id.shape != shape or particle_fraction.shape[:2] != shape or count.ndim != 2
            or count.shape[0] != nenv or material.shape != count.shape or cell.shape != (*count.shape, 3)):
        raise ValueError('inconsistent particle or request axes')
    labels = (particles.material, cell, material, count)
    if (any(field.dtype != np.float32 for field in (*particles[:4], *particles[6:], particle_fraction))
            or particles.particle_valid.dtype != np.bool_
            or any(field.dtype.kind != 'i' for field in (*labels, particle_id))):
        raise TypeError('expected float32 fields, boolean validity and signed integer labels')
    if any(field.size and (field.min() < -2147483648 or field.max() > 2147483647) for field in labels):
        raise ValueError('labels and request indices must fit int32')
    origin, spacing = np.asarray(origin, np.float32), np.asarray(spacing, np.float32)
    if (origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or spacing.min() <= 0):
        raise ValueError('expected finite xyz origin and positive spacing')
    spec = Spec(size, count.shape[1], prod(history), prod(particle_fraction.shape[2:]),
                tuple(map(float, origin)), tuple(map(float, np.broadcast_to(spacing, (3,)))))
    valid = particles.particle_valid
    if (not np.isfinite(particles.particle_position[valid]).all()
            or any(ids[mask].min(initial=0) < 0 or len(set(ids[mask])) != mask.sum()
                   for ids, mask in zip(particle_id, valid, strict=True))):
        raise ValueError('live particles need unique nonnegative IDs and finite positions')
    digits = particle_id.astype('<i8', order='C').view('<u2').reshape(*shape, 4).astype(np.int32)
    return spec, Data(nenv, np.float32, *particles, digits, particle_fraction, cell, material, count,
                      np.empty(shape, np.int32), np.empty(shape, bool), np.empty(count.shape, np.int32))


def unpack(particles, outputs):
    digits = outputs[9].astype('<u2')
    identity = digits.view('<i8').reshape(digits.shape[:2])
    return Result(type(particles)(*outputs[:9]), identity, *outputs[10:])


def run(particles, particle_id, particle_fraction, cell, material, count, origin=(0, 0, 0), spacing=1.):
    spec, data = prepare(particles, particle_id, particle_fraction, cell, material, count, origin, spacing)
    result = build(spec).simulate(data)
    return unpack(particles, tuple(getattr(result, name) for name in BINDING.writes))
