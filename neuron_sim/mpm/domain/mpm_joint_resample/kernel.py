"""Joint resampling from one resident snapshot, followed by node-owned P2G."""

from dataclasses import dataclass, field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.domain.mpm_material_coarsen import kernel as coarsen
from neuron_sim.mpm.core import mpm_particle_to_grid as grid
from neuron_sim.mpm.domain.mpm_periodic_transfer.kernel import _floor
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.mpm.domain.mpm_joint_resample.static import BINDING, STATE
from neuron_sim.types import make_data_class

EXTRA = BINDING.writes[len(STATE):]
Data = make_data_class(BINDING.reads + EXTRA)


@dataclass(frozen=True)
class Spec:
    nparticle: int
    nmerge: int
    members: int
    nsplit: int
    width: int
    nhistory: int
    nfraction: int
    grid_shape: tuple
    origin: tuple = (0., 0., 0.)
    spacing: tuple = (1., 1., 1.)
    zero_width: bool = False
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


class _Graph(coarsen._Graph):
    def prefix(self, mask):
        size = mask.shape[0]
        dest, src = self.pair(self.rows.ordinal(size))
        lower = self.not_(self.cx.binary('greater', src, dest))
        return self.rows.total(self.mul(lower, self.rows.expand(mask, size, size)), size)

    def reason(self, shape, cases):
        result = self.constant(shape, 0.)
        for mask, code in cases:
            self.op('where', result, self.constant(shape, float(code)), mask)
        return result

    def serial(self, rank):
        cx = self.cx
        base = self.rows.expand(cx.binary('copy', cx.fields['next_id']), rank.shape[0])
        result = cx.temp(rank.shape[0], 4, nl.int32)
        carry = rank
        for digit in range(4):
            value = self.add(base.cols(digit), carry)
            carry = cx.binary('ge', value, 65536.)
            cx.issue('copy', result.cols(digit), self.sub(value, cx.binary('scale', carry, 65536.)))
        return result


def _claims(graph, spec):
    cx, rows = graph.cx, graph.rows
    fields, binary = cx.fields, cx.binary
    size, merges, splits = spec.nparticle, spec.nmerge, spec.nsplit
    slots = rows.ordinal(size)

    def matches(indices):
        count = indices.shape[0]
        return rows.equal(rows.expand(binary('copy', indices), size), rows.expand(slots, count, size))

    members = rows.total(matches(fields['merge_slot']), spec.members, size)
    count = binary('copy', fields['count'])
    parents = graph.mul(matches(fields['parent_slot']), rows.expand(graph.not_(graph.equal(count, 0.)), size))
    claims = graph.add(rows.total(members, merges, size), rows.total(parents, splits, size))
    conflict = binary('ge', claims, 2.)
    reals = graph.join([fields[name] for name in (*STATE[:4], *STATE[6:9], 'particle_fraction')])
    species = fields['particle_fraction']
    usable = graph.every([binary('copy', fields['particle_valid']), binary('ge', fields['material'], 0),
                          graph.positive(fields['particle_mass']), graph.positive(fields['volume']),
                          graph.all_cols(graph.finite(reals)), graph.all_cols(binary('ge', species, 0.)),
                          graph.all_cols(binary('le', species, 1.))])
    return slots, members, parents, count, conflict, usable


def _merge(graph, spec, slots, members, conflict, usable):
    cx, rows = graph.cx, graph.rows
    fields, binary = cx.fields, cx.binary
    size, groups = spec.nparticle, spec.nmerge
    position = graph.choose(usable, fields['particle_position'])
    coord = graph.join([binary('scale', binary('offset', position.cols(axis), -spec.origin[axis]),
                               1. / spec.spacing[axis]) for axis in range(3)])
    cell = _floor(cx, coord)
    local = graph.sub(coord, cell)
    variance = graph.mul(local, graph.sub(graph.constant(local.shape, 1.), local))
    variance = graph.join([binary('scale', variance.cols(axis), spec.spacing[axis] ** 2) for axis in range(3)])
    scratch = len(cx.shapes)
    compatible = graph.same(fields['material'])
    graph.release_except(scratch, (compatible,))
    for record in (cell, fields['deformation_gradient'], fields['history']):
        for column in range(0, record.shape[1], 3):
            part = record.cols(column, min(3, record.shape[1] - column))
            compatible = graph.mul(compatible, graph.same(part))
            graph.release_except(scratch, (compatible,))
    left, right = graph.pair(binary('copy', fields['particle_id']))
    greater, equal = binary('greater', left, right), rows.equal(left, right)
    older = greater.cols(0)
    for digit in range(1, 4):
        older = graph.add(greater.cols(digit), graph.mul(equal.cols(digit), older))
    graph.release_except(scratch, (compatible, older))
    routes = graph.constant((size * size, 1), 0.)
    active = graph.not_(graph.equal(fields['merge_slot'], -1))
    lengths = rows.total(active, spec.members)
    bad = graph.not_(rows.equal(lengths, rows.total(graph.mul(members, rows.expand(usable, groups, size)), size)))
    clash = graph.positive(rows.total(graph.mul(members, rows.expand(conflict, groups, size)), size))
    incompatible = cx.temp(groups, 1)
    candidates = cx.temp(groups * size, 1)
    for group in range(groups):
        member = members.rows(group * size, size)
        pair = graph.mul(*graph.pair(member))
        mismatch = graph.positive(rows.total(graph.mul(pair, graph.not_(compatible)), size * size))
        cx.issue('copy', incompatible.rows(group, 1), mismatch)
        minimum = graph.not_(rows.total(graph.mul(pair, older), size))
        cx.issue('mul', candidates.rows(group * size, size), minimum, member)
    reason = graph.reason(lengths.shape, [(incompatible, 4), (bad, 2), (binary('lt', lengths, 2.), 2),
                                          (clash, 3), (graph.not_(lengths), 1)])
    cx.issue('copy', fields['merge_reason'], reason)
    ok = graph.not_(reason)
    accepted = rows.expand(ok, size)
    keep = graph.mul(accepted, candidates)
    owners = rows.total(keep, groups, size)
    consumed = rows.total(graph.mul(accepted, members), groups, size)
    target = rows.total(graph.mul(keep, rows.expand(slots, groups, size)), size)
    cx.issue('copy', fields['merge_target'], graph.choose(ok, target, -1.))
    for group in range(groups):
        source = members.rows(group * size, size)
        dest = keep.rows(group * size, size)
        route = graph.mul(rows.expand(dest, size), rows.expand(source, size, size))
        cx.issue('add', routes, routes, route)
    rank = rows.total(graph.mul(keep, rows.expand(graph.prefix(ok), size)), groups, size)
    return routes, variance, consumed, owners, rank, rows.total(ok, groups)


def _allocate(graph, spec, parents, count, conflict, usable, free, slots):
    cx, rows = graph.cx, graph.rows
    fields, binary = cx.fields, cx.binary
    size, groups, width = spec.nparticle, spec.nsplit, spec.width
    children = groups * width
    index = rows.expand(rows.ordinal(width), groups, width)
    live = binary('greater', rows.expand(count, width), index)
    fraction, offset = fields['fraction'], fields['offset']
    legal = graph.every([graph.positive(fraction), binary('le', fraction, 1.), graph.finite(fraction),
                         graph.all_cols(graph.finite(offset))])
    weights = graph.choose(graph.mul(live, legal), fraction)
    amount = rows.total(weights, width)
    error = binary('abs', binary('offset', amount, -1.))
    mismatch = binary('greater', error, binary('scale', count, 2.**-23))
    bad = graph.positive(rows.total(graph.mul(live, graph.not_(legal)), width))

    def selected(mask):
        return rows.total(graph.mul(parents, rows.expand(mask, groups, size)), size)

    limit = 0. if spec.zero_width else float(width)
    reason = graph.reason(count.shape, [(bad, 2), (mismatch, 2), (graph.not_(selected(usable)), 2),
                                        (selected(conflict), 3), (binary('lt', count, 0.), 2),
                                        (graph.not_(binary('le', count, limit)), 2), (graph.not_(count), 1)])
    remaining = rows.total(free, size)
    for group in range(groups):
        code = reason.rows(group, 1)
        need = binary('offset', count.rows(group, 1), -1.)
        full = graph.mul(graph.not_(code), binary('greater', need, remaining))
        graph.op('where', code, graph.constant(code.shape, 5.), full)
        remaining = graph.sub(remaining, graph.choose(graph.not_(code), need))
    cx.issue('copy', fields['split_reason'], reason)
    ok = graph.not_(reason)
    commit = graph.mul(live, rows.expand(ok, width))
    extra = graph.mul(commit, graph.positive(index))
    rank = rows.expand(graph.prefix(extra), size)
    pool = rows.expand(graph.prefix(free), children, size)
    extras = graph.every([rows.equal(rank, pool), rows.expand(free, children, size), rows.expand(extra, size)])
    first = graph.mul(rows.expand(graph.sub(commit, extra), size), rows.expand(parents, width, size))
    dest = graph.add(first, extras)
    address = rows.total(graph.mul(dest, rows.expand(slots, children, size)), size)
    cx.issue('copy', fields['child_slot'], graph.choose(commit, address, -1.))
    retired = rows.total(graph.mul(parents, rows.expand(ok, size)), groups, size)
    return dest, retired, commit, weights, amount


def _split(graph, spec, dest, parents, commit, weights, amount):
    cx, rows = graph.cx, graph.rows
    fields = cx.fields
    size, groups, width = spec.nparticle, spec.nsplit, spec.width
    children = groups * width
    share = graph.mul(weights, rows.expand(emit_recip_or(cx, amount, graph.positive(amount), 0.), width))
    offset = graph.choose(commit, fields['offset'])
    anchor = cx.temp(groups, 3)
    for group in range(groups):
        cx.issue('copy', anchor.rows(group, 1), offset.rows(group * width, 1))
    relative = graph.sub(offset, rows.expand(anchor, width))
    center = rows.total(graph.mul(share, relative), width)
    delta = graph.sub(relative, rows.expand(center, width))

    def gather(field):
        source = graph.choose(parents, rows.expand(field, groups, size))
        return rows.expand(rows.total(source, size), width)

    def scatter(value):
        return rows.total(graph.choose(dest, rows.expand(value, size)), children, size)

    affine = gather(fields['affine'])
    velocity = cx.temp(children, 3)
    for axis in range(3):
        cx.issue('sum_cols', velocity.cols(axis), graph.mul(affine.cols(axis * 3, 3), delta))
    updates = {'particle_position': scatter(graph.add(gather(fields['particle_position']), delta)),
               'particle_velocity': scatter(graph.add(gather(fields['particle_velocity']), velocity)),
               'affine': scatter(affine)}
    for name in ('particle_mass', 'volume'):
        updates[name] = scatter(graph.mul(share, gather(fields[name])))
    for name in ('deformation_gradient', 'history', 'particle_fraction'):
        updates[name] = scatter(gather(fields[name]))
    material = graph.constant((groups, 1), 0, nl.int32)
    for group in range(groups):
        for slot in range(size):
            graph.op('where', material.rows(group, 1), fields['material'].rows(slot, 1),
                     parents.rows(group * size + slot, 1))
    phase = graph.constant((size, 1), 0, nl.int32)
    routes = rows.total(dest, width, size)
    for group in range(groups):
        graph.op('where', phase, material.rows(group, 1), routes.rows(group * size, size))
    updates['material'] = phase
    updates['particle_valid'] = graph.constant((size, 1), 1, nl.int32)
    return updates


def emit(cx, spec):
    graph, fields = _Graph(cx), cx.fields
    rows = graph.rows
    fields['volume'] = fields['reference_volume']
    start = len(cx.shapes)
    slots, members, parents, count, conflict, usable = _claims(graph, spec)
    routes, variance, consumed, owners, rank, births = _merge(graph, spec, slots, members, conflict, usable)
    keep = (slots, parents, count, conflict, usable, consumed, owners, rank, births)
    graph.release_except(start, (*keep, routes, variance))
    merged = coarsen._moments(graph, spec, routes, variance, start, keep)
    graph.release_except(start, (*keep, *merged.values()))
    released = graph.sub(consumed, owners)
    free = graph.add(released, graph.not_(fields['particle_valid']))
    dest, retired, commit, weights, amount = _allocate(graph, spec, parents, count, conflict, usable, free, slots)
    cx.issue('copy', fields['retired'], graph.add(consumed, retired))
    children = spec.nsplit * spec.width
    written = rows.total(dest, children, spec.nparticle)
    order = graph.add(graph.prefix(commit), rows.expand(births, children))
    rank = graph.add(rank, rows.total(graph.mul(dest, rows.expand(order, spec.nparticle)), children, spec.nparticle))
    total = graph.add(births, rows.total(commit, children))
    identity = graph.serial(cx.binary('offset', rank, -1.))
    cx.issue('copy', fields['next_id'], graph.serial(total))
    graph.release_except(start, (*merged.values(), owners, released, written, identity, parents, dest, commit,
                                 weights, amount))
    split = _split(graph, spec, dest, parents, commit, weights, amount)
    for name in coarsen.RECORD:
        field = fields[name]
        if name in merged:
            graph.op('where', field, merged[name], owners)
        clear = graph.constant(field.shape, 65535 if name == 'particle_id' else 0, cx.dtypes[field.slot])
        graph.op('where', field, clear, released)
        if name == 'particle_id':
            graph.op('where', field, identity, graph.add(owners, written))
        else:
            graph.op('where', field, split[name], written)
    graph.release_except(start, ())
    for name in grid.BINDING.reads:
        fields[name] = fields['particle_' + name]
    model = grid.Grid(spec.nparticle, spec.origin, spec.spacing, spec.grid_shape)
    grid.emit(cx, model, model.axes())


def build(m, G=1):
    cx = _conv.Context(G)
    size, groups, splits = m.nparticle, m.nmerge, m.nsplit
    children, nodes = splits * m.width, prod(m.grid_shape)
    if min(size, groups, splits, m.members, m.width, m.nhistory, m.nfraction) < 1:
        raise ValueError('expected positive physical capacities')
    shapes = [(size, width) for width in (3, 3, 1, 1, 1, 1, 9, 9, m.nhistory, 4, m.nfraction)]
    shapes.extend([(1, 4), (groups * m.members, 1), (splits, 1), (splits, 1), (children, 1), (children, 3),
                   (groups, 1), (children, 1), (groups, 1), (splits, 1), (size, 1), (nodes, 1), (nodes, 3)])
    integers = {'material', 'particle_valid', 'particle_id', 'next_id', 'merge_slot', 'parent_slot', 'count',
                *EXTRA[:5]}
    for name, shape in zip(BINDING.reads + EXTRA, shapes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(particle_position, particle_velocity, particle_mass, reference_volume, material, particle_valid,
               deformation_gradient, affine, history, particle_id, particle_fraction, next_id, merge_slot,
               parent_slot, count, fraction, offset):
        args = (particle_position, particle_velocity, particle_mass, reference_volume, material, particle_valid,
                deformation_gradient, affine, history, particle_id, particle_fraction, next_id, merge_slot,
                parent_slot, count, fraction, offset)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        for instruction in ops:
            if instruction[0] == 'sum_particles':
                grid.execute_ops(tiles, (instruction,))
            else:
                coarsen._execute(tiles, (instruction,))
        result = tuple(nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs)
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=tiles[slot])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]))


def _digits(values):
    return values.astype('<i8', order='C').view('<u2').reshape(*values.shape, 4).astype(np.int32)


def prepare(*fields, grid_shape, origin=(0, 0, 0), spacing=1):
    """Encode the flat binding, padding only statically empty request axes."""
    position, velocity, mass, volume, material, valid, gradient, affine, history = fields[:9]
    identity, species, serial, members, parent, count, fraction, offset = fields[9:]
    shape = mass.shape
    batch, size = shape
    labels = (material, members, parent, count)
    reals = (position, velocity, mass, volume, gradient, affine, history, species, fraction, offset)
    if (any(value.dtype != np.float32 for value in reals) or valid.dtype != np.bool_
            or any(value.dtype.kind != 'i' for value in (*labels, identity)) or serial.dtype != identity.dtype):
        raise TypeError('expected float32 state, boolean validity and signed indices with matching ID types')
    if (any(value.shape != shape for value in (volume, material, valid, identity)) or serial.shape != (batch,)
            or position.shape != (*shape, 3) or velocity.shape != position.shape or gradient.shape != (*shape, 3, 3)
            or affine.shape != gradient.shape or history.shape[:2] != shape or species.shape[:2] != shape
            or members.ndim != 3 or members.shape[0] != batch or count.ndim != 2 or count.shape[0] != batch
            or parent.shape != count.shape or fraction.ndim != 3 or fraction.shape[:2] != count.shape
            or offset.shape != (*fraction.shape, 3)):
        raise ValueError('inconsistent particle or request axes')
    if any(value.size and (value.min() < -2147483648 or value.max() > 2147483647) for value in labels):
        raise ValueError('labels and request indices must fit int32')
    for ids, mask, limit in zip(identity, valid, serial, strict=True):
        live = ids[mask]
        if limit < 0 or live.min(initial=0) < 0 or live.max(initial=-1) >= limit or len(set(live)) != len(live):
            raise ValueError('live IDs must be unique and below next_id')
    axes = grid.Grid(size, origin, spacing, grid_shape).axes()
    groups, width = max(1, count.shape[1]), max(1, fraction.shape[2])
    merges, sources = max(1, members.shape[1]), max(1, members.shape[2])
    spec = Spec(size, merges, sources, groups, width, prod(history.shape[2:]), prod(species.shape[2:]),
                tuple(map(int, grid_shape)), tuple(axis[1] for axis in axes), tuple(axis[2] for axis in axes),
                fraction.shape[2] == 0)
    if not members.size:
        members = np.full((batch, merges, sources), -1, np.int32)
    if not count.size:
        parent = count = np.zeros((batch, groups), np.int32)
    if not fraction.size:
        fraction = np.zeros((batch, groups, width), np.float32)
        offset = np.zeros((*fraction.shape, 3), np.float32)
    nodes = prod(grid_shape)
    return spec, Data(batch, np.float32, *fields[:9], _digits(identity), species, _digits(serial), members, parent,
                      count, fraction, offset, np.empty(members.shape[:2], np.int32),
                      np.empty(fraction.shape, np.int32),
                      np.empty(members.shape[:2], np.int32), np.empty(count.shape, np.int32), np.empty(shape, bool),
                      np.empty((batch, nodes), np.float32), np.empty((batch, nodes, 3), np.float32))


def unpack(fields, outputs):
    values = list(outputs)
    for index in (9, 11):
        decoded = values[index].astype('<u2', order='C').view('<i8').reshape(fields[index].shape)
        if index == 11 and (decoded.min(initial=0) < 0 or decoded.max(initial=0) > np.iinfo(fields[index].dtype).max):
            raise OverflowError('next_id exhausted')
        values[index] = decoded.astype(fields[index].dtype, copy=False)
    merges, splits, width = fields[12].shape[1], fields[14].shape[1], fields[15].shape[2]
    values[12] = values[12][:, :merges]
    values[13] = values[13][:, :splits, :width]
    values[14] = values[14][:, :merges]
    values[15] = values[15][:, :splits]
    return tuple(values)


def run(*fields, grid_shape, origin=(0, 0, 0), spacing=1):
    spec, data = prepare(*fields, grid_shape=grid_shape, origin=origin, spacing=spacing)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    return unpack(fields, tuple(getattr(result, name) for name in BINDING.writes))
