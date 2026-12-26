"""Ordered XPBD sweeps with environment-local material and history lookup."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.coupling.deformable.mpm_pbd_attachment.static import BINDING, History, Result
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.runtime import conv as _conv


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _broadcast(cx, op, dest, value, factor):
    cx.ops.append((op, dest.ref(), value.ref(), factor.ref()))
    cx.instructions['Vector'] += 1
    return dest


def _scale(cx, value, factor):
    return _broadcast(cx, 'times', cx.temp(*value.shape), value, factor)


def _put(cx, dest, value, mask):
    return _broadcast(cx, 'put', dest, value, mask)


def _zero(cx, template):
    return cx.binary('fill', template, 0.)


def _safe(cx, value, mask):
    return _put(cx, _zero(cx, value), value, mask)


def _equal(cx, left, right):
    diff = cx.binary('abs', cx.binary('sub', left, right))
    same = cx.binary('le', diff, 0.)
    if same.shape[1] == 1:
        return same
    result = cx.temp(same.shape[0], 1)
    cx.issue('min_cols', result, same)
    return result


def _canonical(cx, nodes, weights):
    pairs = []
    for col, node in enumerate(nodes):
        pairs.append((cx.fields['node_id'].rows(node, 1), weights.cols(col)))
        for index in range(col, 0, -1):
            left, right = pairs[index - 1:index + 1]
            diff = cx.binary('sub', left[0], right[0])
            key = diff.cols(0)
            for digit in (1, 2):
                part = diff.cols(digit)
                key = cx.select(cx.binary('le', cx.binary('abs', part), 0.), key, part)
            swap = cx.binary('greater', key, _zero(cx, key))
            pairs[index - 1] = tuple(_put(cx, cx.binary('copy', before), after, swap)
                                     for before, after in zip(left, right, strict=True))
            pairs[index] = tuple(_put(cx, cx.binary('copy', after), before, swap)
                                 for before, after in zip(left, right, strict=True))
    return pairs


def _claim(cx, row, nodes, valid, scale):
    fields = cx.fields
    pairs = _canonical(cx, nodes, fields['weights'].rows(row, 1))
    for col, (identity, weight) in enumerate(pairs):
        cx.issue('copy', fields['sorted_id'].rows(row, 1).cols(3 * col, 3), identity)
        cx.issue('copy', fields['sorted_weights'].rows(row, 1).cols(col), weight)
    claimed = fields['claimed_slot'].rows(row, 1)
    initial = fields['initial_multiplier'].rows(row, 1)
    for prev in range(fields['old_valid'].shape[0]):
        match = cx.binary('mul', valid, fields['old_valid'].rows(prev, 1))
        for current, old in (('constraint_id', 'constraint_id'), ('target_id', 'target_id'),
                             ('sorted_id', 'node_id'), ('sorted_weights', 'weights'), ('compliance', 'compliance')):
            same = _equal(cx, fields[current].rows(row, 1), fields['old_' + old].rows(prev, 1))
            cx.issue('mul', match, match, same)
        cx.issue('copy_if', claimed, cx.binary('fill', match, float(prev)), match)
        _put(cx, initial, fields['old_multiplier'].rows(prev, 1), match)
    cx.issue('copy', initial, _scale(cx, initial, scale))


def _gather(cx, positions, hits):
    result = _zero(cx, positions.rows(0, 1))
    for index, hit in enumerate(hits):
        _put(cx, result, positions.rows(index, 1), hit)
    return result


def _anchor(cx, nodes, weights):
    position = cx.fields['node_position']
    result = _zero(cx, position.rows(0, 1))
    for node, weight in zip(nodes, weights, strict=True):
        cx.issue('add', result, result, _scale(cx, position.rows(node, 1), weight))
    return result


def _prepare(cx, row, nodes, iterations, scale, inv_dt2):
    fields = cx.fields

    def link(name):
        return fields[name].rows(row, 1)

    hits = []
    slot = link('particle_slot')
    for index in range(fields['material_id'].shape[0]):
        hit = _equal(cx, fields['material_id'].rows(index, 1), link('target_id'))
        cx.issue('mul', hit, hit, fields['particle_valid'].rows(index, 1))
        cx.issue('mul', hit, hit, link('constraint_valid'))
        cx.issue('copy_if', slot, cx.binary('fill', hit, float(index)), hit)
        hits.append(hit)
    active = cx.binary('ge', slot, 0.)
    for node in nodes:
        cx.issue('mul', active, active, fields['node_valid'].rows(node, 1))
    weights, mobilities = [], []
    for col, node in enumerate(nodes):
        weight = _safe(cx, link('weights').cols(col), active)
        mass = _safe(cx, fields['node_inv_mass'].rows(node, 1), active)
        weights.append(weight)
        mobilities.append(cx.binary('mul', weight, mass))
        term = cx.binary('mul', cx.binary('mul', weight), mass)
        cx.issue('add', link('node_response'), link('node_response'), term)
    _put(cx, link('particle_anchor'), _gather(cx, fields['particle_position'], hits), active)
    _put(cx, link('node_anchor'), _anchor(cx, nodes, weights), active)
    mass = link('particle_response')
    _put(cx, mass, _gather(cx, fields['particle_inv_mass'], hits), active)
    response = cx.binary('add', mass, link('node_response'))
    valid = link('valid')
    if iterations:
        cx.issue('greater', valid, response, _zero(cx, response))
    _claim(cx, row, nodes, valid, scale)
    alpha = cx.binary('mul', _safe(cx, link('compliance'), valid), inv_dt2)
    denominator = cx.select(valid, cx.binary('add', response, alpha), 1.)
    inverse = _inverse(cx, denominator)
    moving = cx.binary('greater', mass, _zero(cx, mass))
    movers = [cx.binary('mul', hit, moving) for hit in hits]
    mobile = [cx.binary('greater', value, _zero(cx, value)) for value in mobilities]
    return hits, movers, weights, mobilities, mobile, alpha, inverse


def _project(cx, row, nodes, state, preapply):
    hits, movers, weights, mobilities, mobile, alpha, inverse = state
    fields = cx.fields
    particles = fields['particle_position']
    multiplier = fields['multiplier'].rows(row, 1)
    delta = multiplier
    if preapply:
        claimed = cx.binary('ge', fields['claimed_slot'].rows(row, 1), 0.)
        movers = [cx.binary('mul', mask, claimed) for mask in movers]
        mobile = [cx.binary('mul', mask, claimed) for mask in mobile]
    else:
        gap = cx.binary('sub', _gather(cx, particles, hits), _anchor(cx, nodes, weights))
        rhs = cx.binary('add', gap, _scale(cx, multiplier, alpha))
        delta = _safe(cx, _scale(cx, cx.binary('neg', rhs), inverse), fields['valid'].rows(row, 1))
        cx.issue('add', multiplier, multiplier, delta)
    change = _scale(cx, delta, fields['particle_response'].rows(row, 1))
    for index, mask in enumerate(movers):
        position = particles.rows(index, 1)
        _put(cx, position, cx.binary('add', position, change), mask)
    for node, mobility, mask in zip(nodes, mobilities, mobile, strict=True):
        position = fields['node_position'].rows(node, 1)
        _put(cx, position, cx.binary('sub', position, _scale(cx, delta, mobility)), mask)


def emit(cx, bindings, iterations):
    fields = cx.fields
    step = fields['timestep']
    ratio = cx.binary('mul', step, _inverse(cx, fields['old_timestep']))
    scale = cx.binary('mul', ratio)
    inv_dt2 = _inverse(cx, cx.binary('mul', step))
    before = {}
    for side in ('particle', 'node'):
        key = side + '_position'
        before[side] = fields[key]
        fields[key] = cx.binary('copy', before[side])
    for name in BINDING.writes[:9]:
        tile = fields[name]
        cx.issue('fill', tile, tile, -1. if name.endswith('slot') else 0.)
    states = [_prepare(cx, row, nodes, iterations, scale, inv_dt2) for row, nodes in enumerate(bindings)]
    cx.issue('copy', fields['multiplier'], fields['initial_multiplier'])
    for sweep in range(-1 if iterations else 0, iterations):
        for row, nodes in enumerate(bindings):
            live = set(range(len(cx.shapes))) - cx.free
            _project(cx, row, nodes, states[row], sweep == -1)
            for slot in set(range(len(cx.shapes))) - cx.free - live:
                cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))
    inverse = _inverse(cx, step)
    for side, original in before.items():
        change = cx.binary('sub', fields[side + '_position'], original)
        change = _safe(cx, change, fields[side + '_valid'])
        fields[side + '_correction'] = change
        velocity = fields[side + '_velocity']
        updated = cx.binary('copy', velocity)
        for axis in range(3):
            component = change.cols(axis)
            increment = cx.binary('mul_rows', component, inverse)
            moved = cx.binary('greater', cx.binary('abs', component), _zero(cx, component))
            cx.issue('copy_if', updated.cols(axis), cx.binary('add', velocity.cols(axis), increment), moved)
        fields[side + '_velocity'] = updated


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('put', 'times'):
            target = _conv._view(slots, dest)
            value = _conv._view(slots, left)
            factor = _conv._view(slots, right)
            if op == 'put':
                predicate = factor.view(nl.uint32).broadcast(3, target.shape[3])
                nisa.tensor_copy_predicated(dst=target, src=value, predicate=predicate)
            else:
                nisa.tensor_tensor(dst=target, data1=value, data2=factor.broadcast(3, target.shape[3]),
                                   op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(bindings, nparticle, nnode, iterations, G=1, *, previous=None):
    """Specialize shared node slots, capacities and sweep count, never runtime identities."""
    table = np.asarray(bindings)
    if table.ndim != 2 or table.dtype.kind not in 'iu' or not table.shape[1]:
        raise ValueError('expected integer (C,K) bindings')
    count, width = table.shape
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    nodes = table.tolist()
    if any(min(row) < 0 or max(row) >= nnode or len(set(row)) != width for row in nodes):
        raise ValueError('expected distinct in-range nodes')
    old = max(1, count if previous is None else previous)
    particles = max(1, nparticle)
    count = max(1, count)
    nnode = max(1, nnode)
    cx = _conv.Context(G)
    sizes = {'timestep': (1, 1)}
    for side, size, identity in (('particle', particles, 'material_id'), ('node', nnode, 'node_id')):
        for field in ('position', 'velocity', 'inv_mass', 'valid'):
            sizes[side + '_' + field] = (size, 3 if field in ('position', 'velocity') else 1)
        sizes[identity] = (size, 3)
    sizes.update(constraint_id=(count, 3), target_id=(count, 3), weights=(count, width), compliance=(count, 1),
                 constraint_valid=(count, 1), old_timestep=(1, 1), old_constraint_id=(old, 3), old_target_id=(old, 3),
                 old_node_id=(old, 3 * width), old_weights=(old, width), old_compliance=(old, 1),
                 old_multiplier=(old, 3), old_valid=(old, 1))
    for name, size in sizes.items():
        dtype = nl.int32 if name.endswith(('_id', '_valid')) else nl.float32
        cx.fields[name] = cx.temp(*size, dtype)
    for name in sizes:
        if name.endswith(('_id', '_valid')):
            cx.fields[name] = cx.binary('copy', cx.fields[name])
    for name in BINDING.writes[:9]:
        cx.fields[name] = cx.temp(count, 3 if name.endswith(('anchor', 'multiplier')) else 1)
    cx.fields['sorted_id'] = cx.temp(count, 3 * width)
    cx.fields['sorted_weights'] = cx.temp(count, width)
    if not nodes:
        for name in ('sorted_id', 'sorted_weights'):
            tile = cx.fields[name]
            cx.issue('fill', tile, tile, 0.)
    emit(cx, nodes, int(iterations))
    for name in ('particle_slot', 'claimed_slot', 'valid', 'sorted_id', 'constraint_id', 'target_id'):
        value = cx.fields[name]
        cx.fields[name] = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', cx.fields[name], value)
    names = (*BINDING.writes[:-1], 'timestep', 'constraint_id', 'target_id',
             'sorted_id', 'sorted_weights', 'compliance')
    outputs = tuple(cx.fields[name].slot for name in names)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(dt, px, pv, pm, pok, pid, nx, nv, nm, nok, nid, cid, target, weights, compliance, enabled,
               old_dt, old_cid, old_target, old_nid, old_weights, old_compliance, old_multiplier, old_valid):
        args = (dt, px, pv, pm, pok, pid, nx, nv, nm, nok, nid, cid, target, weights, compliance, enabled,
                old_dt, old_cid, old_target, old_nid, old_weights, old_compliance, old_multiplier, old_valid)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(sizes)])
    return AttachmentKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(sizes)], dtypes, tuple(sizes), names)


def _pack_id(array):
    """Three exact integer lanes: two low 22-bit words and a signed or unsigned high word."""
    if array.dtype.kind not in 'iu':
        raise TypeError('expected integer IDs')
    wide = array.astype(np.uint64 if array.dtype.kind == 'u' else np.int64, copy=False)
    mask = (1 << 22) - 1
    return np.stack((wide & mask, (wide >> 22) & mask, wide >> 44), axis=-1).astype(np.int32)


def _unpack_id(array, dtype):
    words = array.astype(np.int64).reshape(*array.shape[:-1], array.shape[-1] // 3, 3)
    return (words[..., 0] | (words[..., 1] << 22) | (words[..., 2] << 44)).astype(dtype)


def _history(data):
    old = data.get('history') if data.get('warm_start') else None
    if old is not None and old.valid.shape[1] and old.node_id.shape[2] == data['bindings'].shape[1]:
        return old
    return None


class AttachmentKernel(_conv.Kernel):
    def simulate(self, data):
        envs, links = data['constraint_valid'].shape
        width = data['bindings'].shape[1]
        old = _history(data)
        packed = SimpleNamespace(nenv=envs)
        for name, shape, dtype in zip(self.input_names, self.shapes, self.dtypes, strict=True):
            if name == 'timestep' or name == 'old_timestep':
                step = old.timestep if name == 'old_timestep' and old is not None else data['timestep']
                value = np.full((envs, 1), step, np.float32)
            elif name.startswith('old_') and old is None:
                value = np.zeros((envs, *shape[2:]), dtype)
            else:
                value = getattr(old, name[4:]) if name.startswith('old_') else data[name]
                if name.endswith('_id'):
                    value = _pack_id(value)
                elif dtype == np.float32 and value.dtype != np.float32:
                    raise TypeError('expected float32 motion and coefficients')
                if not value.shape[1]:
                    value = np.zeros((envs, *shape[2:]), dtype)
            setattr(packed, name, value)
        chunks = {name: [] for name in self.output_names}
        for batch in self.batches(packed):
            for name, tile in zip(self.output_names, self.simulate_batch(*batch), strict=True):
                chunks[name].append(tile.reshape(128 * self.G, *tile.shape[2:]))

        def read(name, rows, cols, dtype=np.float32):
            if not envs:
                return np.empty((0, rows, cols), dtype)
            return np.concatenate(chunks[name])[:envs, :rows].astype(dtype, copy=False)

        values = []
        for name in BINDING.writes[:-1]:
            if name.endswith(('correction', 'position', 'velocity')):
                rows = data[name.split('_')[0] + '_valid'].shape[1]
                values.append(read(name, rows, 3))
            elif name.endswith(('anchor', 'multiplier')):
                values.append(read(name, links, 3))
            else:
                dtype = np.bool_ if name == 'valid' else np.int32 if name.endswith('slot') else np.float32
                values.append(read(name, links, 1, dtype)[..., 0])
        step = read('timestep', 1, 1)[0, 0, 0] if envs else np.float32(data['timestep'])
        ids = [_unpack_id(read(name, links, 3, np.int32), data[name].dtype)[..., 0]
               for name in ('constraint_id', 'target_id')]
        nodes = _unpack_id(read('sorted_id', links, 3 * width, np.int32), data['node_id'].dtype)
        snapshot = History(step, *ids, nodes, read('sorted_weights', links, width),
                           read('compliance', links, 1)[..., 0], values[7], values[8])
        return Result(*values, snapshot)


def run(timestep, particle_position, particle_velocity, particle_inv_mass, particle_valid, material_id,
        node_position, node_velocity, node_inv_mass, node_valid, node_id, constraint_id, target_id,
        bindings, weights, compliance, constraint_valid, iterations, history=None, warm_start=False):
    data = locals()
    old = _history(data)
    kernel = build(bindings, particle_valid.shape[1], node_valid.shape[1], iterations,
                   previous=old.valid.shape[1] if old is not None else 1)
    return kernel.simulate(data)
