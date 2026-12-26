"""Fixed-capacity, versioned SPH refinement and buffered pressure stencil."""

from itertools import combinations, product
from math import cbrt, pi, prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class NeighborCache(NamedTuple):
    pos: np.ndarray
    particle_id: np.ndarray
    valid: np.ndarray
    smoothing_length: np.ndarray
    skin: np.ndarray
    pair: np.ndarray


class TopologyCache(NamedTuple):
    neighbors: NeighborCache
    generation: np.ndarray


_STATE = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
          'particle_id', 'valid', 'next_id', 'generation')
_CACHE = ('old_pos', 'old_id', 'old_valid', 'old_support', 'old_skin', 'old_pair', 'old_generation')
_BOOL = {'valid', 'request_valid', 'old_valid', 'overflow', 'neighbors_dirty', 'rebuild',
         'candidate_valid', 'pair_valid'}
_INT = {'particle_id', 'generation', 'material_id', 'next_id', 'request', 'request_generation',
        'old_id', 'old_generation', 'old_pair', 'pair_id', 'pair_generation', 'pair', 'status', 'count'}
BINDING = Binding('sph_topology_transfer',
                  _STATE + ('request', 'request_valid', 'request_generation', 'support', 'skin') + _CACHE,
                  _STATE + ('status', 'kinetic_delta', 'overflow', 'neighbors_dirty', 'rebuild', 'cache_pos',
                            'pair', 'candidate_valid', 'pair_valid', 'pair_id', 'pair_generation',
                            'density', 'pressure', 'pair_force', 'force', 'count'))


def _shapes(size, requests, channels):
    pairs = size * (size - 1) // 2
    shapes = dict.fromkeys(BINDING.reads + BINDING.writes, ())
    shapes.update(dict.fromkeys(('mass', 'temperature', 'smoothing_length', 'material_id', 'particle_id',
                                 'valid', 'generation', 'old_id', 'old_valid', 'old_generation', 'density',
                                 'pressure', 'count'), (size,)))
    shapes.update(dict.fromkeys(('pos', 'vel', 'old_pos', 'cache_pos', 'force'), (size, 3)))
    shapes.update(dict.fromkeys(('old_pair', 'pair', 'pair_id', 'pair_generation'), (pairs, 2)))
    shapes.update(dict.fromkeys(('request_valid', 'status', 'kinetic_delta'), (requests,)))
    shapes.update(material_params=(size, channels), request=(requests, 2), request_generation=(requests, 2),
                  candidate_valid=(pairs,), pair_valid=(pairs,), pair_force=(pairs, 2, 3))
    return shapes


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('eq', 'before', 'increase'):
            func = nl.equal if kind == 'eq' else (nl.less if kind == 'before' else nl.add)
            nisa.tensor_tensor(dst=conv._view(slots, dest), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=func, engine=nisa.engine.gpsimd)
        elif kind in ('log', 'exponential'):
            nisa.activation(dst=conv._view(slots, dest), data=conv._view(slots, left),
                            op=nl.log if kind == 'log' else nl.exp, engine=nisa.engine.gpsimd)
        else:
            conv.execute_ops(slots, (instruction,))


class _Graph:
    def __init__(self, cx):
        self.cx = cx
        self.constants = {}
        self.zero = self.constant(0.)
        self.one = self.constant(1.)
        self.empty = self.constant(-1, nl.int32)
        self.op = cx.binary

    def constant(self, value, dtype=nl.float32):
        key = value, dtype
        if key not in self.constants:
            tile = self.cx.temp(1, 1, dtype)
            self.cx.issue('fill', tile, tile, value)
            self.constants[key] = tile
        return self.constants[key]

    def special(self, kind, left, right=None):
        dst = self.cx.temp(1, 1, nl.int32 if right is not None else nl.float32)
        self.cx.ops.append((kind, dst.ref(), left.ref(), right.ref() if right is not None else None))
        self.cx.instructions['GpSimd'] += 1
        return dst

    def get(self, name, row=0, col=0):
        tile = self.cx.fields[name].rows(row, 1).cols(col)
        return self.op('copy', tile) if name in _BOOL else tile

    def put(self, name, value, row=0, col=0):
        self.cx.issue('copy', self.cx.fields['out_' + name].rows(row, 1).cols(col), value)

    def select(self, mask, yes, no):
        result = self.cx.temp(1, 1, self.cx.dtypes[yes.slot])
        self.cx.issue('copy', result, no)
        self.cx.issue('copy_if', result, yes, mask)
        return result

    def pick(self, masks, values):
        result = self.cx.temp(1, 1, self.cx.dtypes[values[0].slot])
        self.cx.issue('fill', result, result, 0)
        for mask, value in zip(masks, values, strict=True):
            self.cx.issue('copy_if', result, value, mask)
        return result

    def equal(self, left, right):
        if self.cx.dtypes[left.slot] == nl.int32:
            return self.op('copy', self.special('eq', left, right))
        return self.op('le', self.op('abs', self.op('sub', left, right)), 0.)

    def before(self, left, right):
        return self.op('copy', self.special('before', left, right))

    def inc(self, value, amount=1):
        return self.special('increase', value, self.constant(amount, nl.int32))

    def total(self, values):
        result = None
        for value in values:
            result = value if result is None else self.op('add', result, value)
        return self.zero if result is None else result

    def both(self, *values):
        result = values[0]
        for value in values[1:]:
            result = self.op('mul', result, value)
        return result

    def invert(self, mask):
        return self.op('sub', self.one, mask)

    def any(self, values):
        return self.op('ge', self.total(values), 1.)

    def squared(self, values):
        return self.total(self.both(value, value) for value in values)


def _ordered(graph, requests):
    get, select, equal = graph.get, graph.select, graph.equal
    records = []
    for slot in range(requests):
        first, second = (get('request', slot, end) for end in range(2))
        left, right = (get('request_generation', slot, end) for end in range(2))
        split = equal(second, graph.empty)
        swap = graph.both(graph.invert(split), graph.before(second, first))
        records.append((split, select(swap, second, first), select(swap, first, second),
                        select(swap, right, left), select(swap, left, right), get('request_valid', slot)))
    ranks = [[] for _ in records]
    for earlier, later in combinations(range(requests), 2):
        split, first, second = records[earlier][:3]
        other, low, high = records[later][:3]
        smaller = select(equal(first, low), graph.before(high, second), graph.before(low, first))
        reverse = select(equal(split, other), smaller, split)
        ranks[earlier].append(reverse)
        ranks[later].append(graph.invert(reverse))
    ranks = [graph.total(row) for row in ranks]
    for index in range(requests):
        masks = [equal(rank, graph.constant(float(index))) for rank in ranks]
        yield masks, tuple(graph.pick(masks, column) for column in zip(*records, strict=True))


def _transfer(graph, size, requests, channels, split_count):
    get, put, op = graph.get, graph.put, graph.op
    both, select, equal, inv = graph.both, graph.select, graph.equal, graph.invert
    keys = [('pos', axis) for axis in range(3)] + [('vel', axis) for axis in range(3)]
    keys += [('temperature', 0)] + [('material_params', index) for index in range(channels)]
    attributes = keys + [('mass', 0), ('smoothing_length', 0)]
    slots = range(size)
    active = [get('valid', slot) for slot in slots]
    ids = [get('particle_id', slot) for slot in slots]
    generations = [get('generation', slot) for slot in slots]
    materials = [get('material_id', slot) for slot in slots]
    fields = {key: [get(key[0], slot, key[1]) for slot in slots] for key in attributes}
    entry = active, ids, generations, materials, fields
    claimed = [graph.zero] * size
    cursor = get('next_id')
    status = [graph.zero] * requests
    kinetic = [graph.zero] * requests
    applied, overflow = [], []
    offsets = [(-1, 0, 0), (1, 0, 0)] if split_count == 2 else list(product((-1, 1), repeat=3))
    for order, (split, first, second, left, right, enabled) in _ordered(graph, requests):
        def lookup(identity, version):
            match = [both(entry[0][slot], equal(entry[1][slot], identity), equal(entry[2][slot], version))
                     for slot in slots]
            values = {key: graph.pick(match, column) for key, column in entry[4].items()}
            return match, graph.pick(match, entry[3]), values

        source, material, primary = lookup(first, left)
        partner, other, secondary = lookup(second, right)
        valid = both(graph.any(source), select(split, graph.one, both(inv(equal(first, second)), graph.any(partner))))
        same = select(split, graph.one, equal(material, other))
        conflict = graph.any([graph.pick(source, claimed), graph.pick(partner, claimed)])
        free = [inv(mask) for mask in active]
        full = both(split, op('lt', graph.total(free), float(split_count - 1)))
        ready = both(enabled, valid, same, inv(conflict))
        success = both(ready, inv(full))
        applied.append(success)
        overflow.append(both(ready, full))
        code = select(full, graph.constant(5.), graph.one)
        code = select(conflict, graph.constant(4.), code)
        code = both(enabled, select(valid, select(same, code, graph.constant(3.)), graph.constant(2.)))
        merge = both(success, inv(split))
        refine = both(success, split)
        version = graph.inc(select(both(inv(split), graph.before(left, right)), right, left))
        mass, length = ('mass', 0), ('smoothing_length', 0)
        total = op('add', primary[mass], secondary[mass])
        inverse = emit_recip(graph.cx, select(merge, total, graph.one))
        relative = graph.squared(op('sub', primary['vel', axis], secondary['vel', axis]) for axis in range(3))
        loss = op('scale', both(primary[mass], secondary[mass], inverse, relative), -.5)
        for index, mask in enumerate(order):
            status[index] = select(mask, code, status[index])
            kinetic[index] = select(both(mask, merge), loss, kinetic[index])
        merged = {key: both(op('add', both(primary[mass], primary[key]), both(secondary[mass], secondary[key])),
                            inverse) for key in keys}
        merged[mass] = total
        volume = graph.total(both(*([values[length]] * 3)) for values in (primary, secondary))
        logarithm = graph.special('log', select(merge, volume, graph.one))
        root = graph.special('exponential', op('scale', logarithm, 1 / 3))
        merged[length] = op('scale', op('add', op('scale', root, 2.),
                                             both(volume, emit_recip(graph.cx, both(root, root)))), 1 / 3)
        child = dict(primary)
        child[mass] = op('scale', primary[mass], 1 / split_count)
        child[length] = op('scale', primary[length], 1 / cbrt(split_count))
        children = []
        for offset in offsets:
            values = dict(child)
            for axis, sign in enumerate(offset):
                if sign:
                    values['pos', axis] = op('add', primary['pos', axis], op('scale', primary[length], sign / 4))
            children.append(values)
        fresh_ids = [cursor] + [graph.inc(cursor, index) for index in range(1, split_count - 1)]
        updated = {key: [] for key in attributes}
        rank = graph.zero
        active, ids, generations, materials = map(list, (active, ids, generations, materials))
        for slot in slots:
            keep = both(success, source[slot])
            remove = both(merge, partner[slot])
            claimed[slot] = graph.any([claimed[slot], keep, remove])
            allocate = [both(refine, free[slot], equal(rank, graph.constant(float(index))))
                        for index in range(split_count - 1)]
            rank = op('add', rank, free[slot])
            fresh = graph.any(allocate)
            active[slot] = select(remove, graph.zero, graph.any([active[slot], fresh]))
            ids[slot] = select(fresh, graph.pick(allocate, fresh_ids), ids[slot])
            generations[slot] = select(graph.any([keep, fresh]), version, generations[slot])
            materials[slot] = select(fresh, material, materials[slot])
            masks = [both(merge, source[slot]), both(refine, source[slot]), *allocate]
            for key in attributes:
                value = op('copy', fields[key][slot])
                for mask, record in zip(masks, [merged, *children], strict=True):
                    graph.cx.issue('copy_if', value, record[key], mask)
                updated[key].append(value)
        fields = updated
        cursor = select(refine, graph.inc(cursor, split_count - 1), cursor)
    for index in range(requests):
        put('status', status[index], index)
        put('kinetic_delta', kinetic[index], index)
    put('next_id', cursor)
    put('overflow', graph.any(overflow))
    put('neighbors_dirty', graph.any(applied))
    for slot in slots:
        put('valid', active[slot], slot)
        for key, values in fields.items():
            values[slot] = select(active[slot], values[slot], graph.zero)
            put(key[0], values[slot], slot, key[1])
        for name, values in (('particle_id', ids), ('generation', generations), ('material_id', materials)):
            values[slot] = select(active[slot], values[slot], graph.empty)
            put(name, values[slot], slot)
    return active, ids, generations, fields


def _stencil(graph, active, ids, generations, fields):
    get, put, op = graph.get, graph.put, graph.op
    both, select, equal, inv = graph.both, graph.select, graph.equal, graph.invert
    slots = range(len(active))
    edges = list(combinations(slots, 2))
    support, skin = get('support'), get('skin')
    cutoff = op('add', support, skin)
    radius2, cutoff2 = both(support, support), both(cutoff, cutoff)
    bound = op('scale', both(skin, skin), .25)
    changes = [inv(equal(support, get('old_support'))), inv(equal(skin, get('old_skin')))]
    pos = [[fields['pos', axis][slot] for axis in range(3)] for slot in slots]
    for slot in slots:
        displacement = graph.squared(op('sub', pos[slot][axis], get('old_pos', slot, axis)) for axis in range(3))
        same = both(equal(ids[slot], get('old_id', slot)), equal(generations[slot], get('old_generation', slot)))
        changes.extend([inv(equal(active[slot], get('old_valid', slot))), both(active[slot], inv(same)),
                        both(active[slot], op('greater', displacement, bound))])
    rebuild = graph.any(changes)
    put('rebuild', rebuild)
    for slot in slots:
        for axis in range(3):
            put('cache_pos', select(rebuild, pos[slot][axis], get('old_pos', slot, axis)), slot, axis)
    inverse = emit_recip(graph.cx, radius2)
    scale = op('scale', emit_recip(graph.cx, both(radius2, support)), float(np.float32(315 / (64 * pi))))
    slope = both(op('scale', scale, -6.), inverse)
    mass = fields['mass', 0]
    contributions = [[both(scale, value)] for value in mass]
    counts = [[] for slot in slots]
    candidates, masks, gradients, ranks = [], [], [], []
    rank = graph.zero
    indices = [graph.constant(slot, nl.int32) for slot in slots]
    for left, right in edges:
        delta = [op('sub', pos[left][axis], pos[right][axis]) for axis in range(3)]
        distance = graph.squared(delta)
        inside = both(active[left], active[right], op('greater', cutoff2, distance))
        cached = graph.any(both(equal(get('old_pair', index), indices[left]),
                                equal(get('old_pair', index, 1), indices[right])) for index in range(len(edges)))
        candidate = select(rebuild, inside, cached)
        candidates.append(candidate)
        ranks.append(rank)
        rank = op('add', rank, candidate)
        mask = both(candidate, op('greater', radius2, distance))
        masks.append(mask)
        base = select(mask, inv(both(distance, inverse)), graph.zero)
        square = both(base, base)
        weight = both(scale, both(square, base))
        gradient = both(slope, square)
        gradients.append([both(gradient, component) for component in delta])
        for endpoint, other in ((left, right), (right, left)):
            contributions[endpoint].append(both(weight, mass[other]))
            counts[endpoint].append(mask)
    terms, safe = [], []
    for slot in slots:
        values = contributions[slot]
        for stop in range(len(values) - 1, 0, -1):
            for index in range(stop):
                low, high = values[index:index + 2]
                swap = op('greater', low, high)
                values[index:index + 2] = select(swap, high, low), select(swap, low, high)
        density = graph.total(values)
        pressure = both(fields['material_params', 1][slot], op('sub', density, fields['material_params', 0][slot]))
        put('density', density, slot)
        put('pressure', pressure, slot)
        put('count', graph.total(counts[slot]), slot)
        squared = both(density, density)
        valid = both(op('greater', squared, graph.zero), op('le', squared, float(np.finfo(np.float32).max)))
        safe.append(valid)
        terms.append(both(pressure, emit_recip(graph.cx, select(valid, squared, graph.one))))
    forces = [[graph.zero] * 3 for slot in slots]
    edge_forces = []
    for index, (left, right) in enumerate(edges):
        factor = both(op('neg', both(mass[left], mass[right])), op('add', terms[left], terms[right]))
        enabled = both(masks[index], safe[left], safe[right])
        components = []
        for axis, gradient in enumerate(gradients[index]):
            value = select(enabled, both(factor, gradient), graph.zero)
            components.append(value)
            forces[left][axis] = op('add', forces[left][axis], value)
            forces[right][axis] = op('sub', forces[right][axis], value)
        edge_forces.append(components)
    for slot in slots:
        for axis in range(3):
            put('force', forces[slot][axis], slot, axis)
    for index in range(len(edges)):
        matches = [both(candidate, equal(rank, graph.constant(float(index))))
                   for candidate, rank in zip(candidates, ranks, strict=True)]
        present = graph.any(matches)
        put('candidate_valid', present, index)
        put('pair_valid', graph.pick(matches, masks), index)
        for end in range(2):
            for name, column in (('pair', indices), ('pair_id', ids), ('pair_generation', generations)):
                value = graph.pick(matches, [column[edge[end]] for edge in edges])
                put(name, select(present, value, graph.empty), index, end)
        for axis in range(3):
            value = graph.pick(matches, [force[axis] for force in edge_forces])
            put('pair_force', value, index, axis)
            put('pair_force', op('neg', value), index, axis + 3)


def emit(cx, model, constants):
    graph = _Graph(cx)
    _stencil(graph, *_transfer(graph, *constants))


def build(m=None, G=1, *, size=3, requests=2, channels=2, split_count=2):
    if m is not None:
        return m.cache((__name__, G, size, requests, channels, split_count),
                       lambda: build(G=G, size=size, requests=requests, channels=channels, split_count=split_count))
    if size < 1 or requests < 0 or channels < 2 or split_count not in (2, 8):
        raise ValueError('invalid SPH capacity, material channels or split count')
    cx = conv.Context(G)
    layout = _shapes(size, requests, channels)
    for prefix, names in (('', BINDING.reads), ('out_', BINDING.writes)):
        for name in names:
            shape = layout[name]
            dtype = nl.int32 if name in _INT | _BOOL else nl.float32
            tile = cx.temp(max(1, shape[0]) if shape else 1, prod(shape[1:]), dtype)
            cx.fields[prefix + name] = tile
            if prefix and not prod(shape):
                cx.issue('fill', tile, tile, 0)
    emit(cx, m, (size, requests, channels, split_count))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields['out_' + name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(pos, vel, mass, temperature, smoothing_length, material_id, material_params, particle_id, valid,
               next_id, generation, request, request_valid, request_generation, support, skin, old_pos, old_id,
               old_valid, old_support, old_skin, old_pair, old_generation):
        sources = (pos, vel, mass, temperature, smoothing_length, material_id, material_params, particle_id, valid,
                   next_id, generation, request, request_valid, request_generation, support, skin, old_pos, old_id,
                   old_valid, old_support, old_skin, old_pair, old_generation)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT | _BOOL else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def sph_topology_transfer(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                          particle_id, valid, next_id, request, request_valid, generation, request_generation,
                          support, skin, cache=None, *, split_count=2, eos='linear', G=1, launch=None):
    """Pack raw state, launch one fused leaf per batch and restore logical shapes."""
    inputs = locals().copy()
    if eos != 'linear' or np.asarray(pos).dtype != np.float32:
        raise ValueError('expected float32 positions and linear pressure')
    nenv, size = np.shape(pos)[:2]
    requests, channels = np.shape(request)[1], np.shape(material_params)[2]
    layout = _shapes(size, requests, channels)
    if (cache is None or cache.generation.shape != (nenv, size) or cache.neighbors.pos.shape != np.shape(pos)
            or cache.neighbors.pos.dtype != np.float32 or cache.neighbors.particle_id.dtype != np.int64):
        for name in _CACHE:
            inputs[name] = np.zeros((nenv, *layout[name]), np.int32 if name in _INT | _BOOL else np.float32)
    else:
        inputs.update(zip(_CACHE, (*cache.neighbors, cache.generation), strict=True))
    data = SimpleNamespace(nenv=nenv)
    for name in BINDING.reads:
        array = np.asarray(inputs[name])
        if name in ('support', 'skin'):
            array = np.broadcast_to(array, (nenv,))
        if array.shape != (nenv, *layout[name]):
            raise ValueError(f'invalid {name} shape')
        if name in _INT and (array.dtype.kind != 'i' or any(not -2**31 <= int(value) < 2**31 for value in array.flat)):
            raise ValueError(f'{name} must fit signed int32')
        if not prod(layout[name]):
            array = np.zeros((nenv, 1, *layout[name][1:]), array.dtype)
        setattr(data, name, array)
    leaf = build(G=G, size=size, requests=requests, channels=channels, split_count=split_count)
    result = {}
    for name in leaf.writes:
        dtype = bool if name in _BOOL else np.float32
        if name in _INT:
            dtype = np.int32 if name in ('status', 'pair', 'count') else np.int64
        result[name] = np.empty((nenv, *layout[name]), dtype)
    for batch, args in enumerate(leaf.batches(data)):
        outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
        start = batch * 128 * G
        for name, tile in zip(leaf.writes, outputs, strict=True):
            chunk = result[name][start:start + 128 * G]
            if chunk.size:
                chunk[:] = tile.reshape(128 * G, *layout[name])[:len(chunk)]
    table = NeighborCache(result.pop('cache_pos'), result['particle_id'].copy(), result['valid'].copy(),
                          data.support.astype(np.float32), data.skin.astype(np.float32), result['pair'].copy())
    result['cache'] = TopologyCache(table, result['generation'].copy())
    return result
