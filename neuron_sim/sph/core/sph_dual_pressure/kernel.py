"""Two Jacobi projections on one resident SPH graph, followed by one drift."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('sph_dual_pressure',
                  ('pos', 'vel', 'mass', 'density', 'reference_density', 'valid', 'fixed',
                   'pair', 'pair_valid', 'grad_i', 'dt'),
                  ('divergence', 'divergence_vel', 'divergence_pressure_delta', 'density_pressure_delta',
                   'density_rate', 'predicted_density', 'constraint', 'pos', 'vel'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _vector(cx, op, dst, source, other):
    cx.ops.append((op, dst.ref(), source.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1


def _component(array, axis):
    groups, count = array.shape[1:3]
    pitch = count * 3
    return array.ap(pattern=[[groups * pitch, 128], [pitch, groups], [0, 1], [3, count]], offset=axis)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'read_axis':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_component(slots[left[0]], right),
                             engine=nisa.vector_engine)
        elif op == 'write_axis':
            nisa.tensor_copy(dst=_component(slots[dest[0]], right), src=_conv._view(slots, left),
                             engine=nisa.vector_engine)
        elif op == 'owner':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                               data2=_conv._view(slots, right).broadcast(3, dst.shape[3]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif op in ('gather', 'scatter'):
            dst = _conv._view(slots, dest)
            axis = 2 if op == 'gather' else 3
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(axis, dst.shape[axis]),
                                        predicate=_conv._view(slots, right).view(nl.uint32))
        elif op == 'broadcast':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy(dst=dst, src=_conv._view(slots, left).broadcast(right, dst.shape[right]),
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


class _Graph:
    """Runtime incidence masks; gather one endpoint and scatter in original slot order."""

    def __init__(self, cx, active):
        self.cx = cx
        pair = cx.fields['pair']
        self.slots, self.count = pair.shape[0], active.shape[1]
        ids = cx.temp(1, self.count, nl.int32)
        for particle in range(self.count):
            column = ids.cols(particle)
            cx.issue('fill', column, column, particle)
        self.owners = [cx.temp(self.slots, self.count) for _ in range(2)]
        for end, mask in enumerate(self.owners):
            _vector(cx, 'owner', mask, ids, pair.cols(end))
        cx.release(ids)
        enabled = cx.binary('mul', *self.ends(active))
        self.enabled = cx.select(cx.fields['pair_valid'], enabled, 0.)
        for end, mask in enumerate(self.owners):
            filtered = cx.temp(self.slots, self.count)
            cx.issue('fill', filtered, filtered, 0.)
            _vector(cx, 'scatter', filtered, self.enabled, mask)
            self.owners[end] = filtered
            cx.release(mask)

    def ends(self, field):
        cx = self.cx
        matrix = cx.temp(self.slots, self.count)
        values = []
        for mask in self.owners:
            cx.issue('fill', matrix, matrix, 0.)
            _vector(cx, 'gather', matrix, field, mask)
            value = cx.temp(self.slots, 1)
            cx.issue('sum_cols', value, matrix)
            values.append(value)
        cx.release(matrix)
        return values

    def scatter(self, first, second, initial=None):
        cx = self.cx
        matrix = cx.temp(self.slots, self.count)
        cx.issue('fill', matrix, matrix, 0.)
        for mask, value in zip(self.owners, (first, second), strict=True):
            _vector(cx, 'scatter', matrix, value, mask)
        total = initial if initial is not None else cx.temp(1, self.count)
        if initial is None:
            cx.issue('fill', total, total, 0.)
        for slot in range(self.slots):
            cx.issue('add', total, total, matrix.rows(slot, 1))
        cx.release(matrix)
        return total


def _rounds(cx, iterations):
    """Only histories and the two velocity buffers survive a round."""
    resident = set(range(len(cx.shapes))) - cx.free
    for iteration in range(iterations + 1):
        yield iteration
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))


def emit(cx, divergence_iterations, density_iterations, min_neighbors):
    fields = cx.fields
    count = fields['mass'].shape[1]
    binary = cx.binary
    zero = binary('fill', fields['mass'], 0.)

    def positive(value):
        return binary('mul', binary('greater', value, zero), binary('le', value, 3.4028234663852886e38))

    def dot(left, right):
        terms = [binary('mul', lhs, rhs) for lhs, rhs in zip(left, right, strict=True)]
        return binary('add', binary('add', terms[0], terms[1]), terms[2])

    def components(source):
        result = [cx.temp(1, count) for _ in range(3)]
        for axis, value in enumerate(result):
            _vector(cx, 'read_axis', value, source, axis)
        return result

    active = cx.select(fields['valid'], binary('mul', positive(fields['mass']), positive(fields['density'])), 0.)
    mobile = cx.select(fields['fixed'], zero, active)
    mass = cx.select(active, fields['mass'], 0.)
    density = cx.select(active, fields['density'], 0.)
    rest = cx.select(active, fields['reference_density'], 0.)
    inverse = emit_recip_or(cx, mass, mobile, 0., seed=_exact, steps=0)
    volume = emit_div(cx, mass, cx.select(active, density, 1.), seed=_exact, steps=0)
    graph = _Graph(cx, active)
    gradient = [cx.select(graph.enabled, fields['grad_i'].cols(axis), 0.) for axis in range(3)]
    weights = graph.ends(mass)
    volumes = graph.ends(volume)
    inv = graph.ends(inverse)
    blocks = [[binary('mul', volumes[1 - end], component if end == 0 else binary('neg', component))
               for component in gradient] for end in range(2)]
    center = [graph.scatter(binary('neg', left), binary('neg', right))
              for left, right in zip(*blocks, strict=True)]
    response = graph.scatter(binary('mul', inv[1], dot(blocks[0], blocks[0])),
                             binary('mul', inv[0], dot(blocks[1], blocks[1])),
                             binary('mul', inverse, dot(center, center)))
    solve = binary('mul', mobile, positive(response))
    div_inverse = emit_recip_or(cx, response, solve, 0., seed=_exact, steps=0)
    step = cx.temp(1, count)
    _vector(cx, 'broadcast', step, fields['dt'], 3)
    edge_step = cx.temp(graph.slots, 1)
    _vector(cx, 'broadcast', edge_step, fields['dt'], 2)
    summed = [graph.scatter(binary('mul', weights[1], component), binary('mul', weights[0], binary('neg', component)))
              for component in gradient]
    mobile_mass = graph.ends(cx.select(mobile, mass, 0.))
    squared = dot(gradient, gradient)
    diagonal = graph.scatter(binary('mul', mobile_mass[1], squared), binary('mul', mobile_mass[0], squared))
    denominator = binary('mul', binary('mul', step), binary('add', dot(summed, summed), binary('mul', mass, diagonal)))
    neighbors = graph.scatter(graph.enabled, graph.enabled)
    eligible = binary('mul', mobile, binary('ge', neighbors, min_neighbors))
    density_solve = binary('mul', eligible, binary('greater', denominator, zero))
    density_inverse = emit_recip_or(cx, denominator, density_solve, 0., seed=_exact, steps=0)

    def history(name, rounds):
        fields[name] = cx.temp(max(1, rounds), count)
        if not rounds:
            cx.issue('fill', fields[name], fields[name], 0.)
        return fields[name]

    divergence = history('divergence', divergence_iterations + 1)
    div_delta = history('divergence_pressure_delta', divergence_iterations)
    density_delta = history('density_pressure_delta', density_iterations)
    rates = history('density_rate', density_iterations + 1)
    predictions = history('predicted_density', density_iterations + 1)
    constraints = history('constraint', density_iterations + 1)
    fields['divergence_vel'] = cx.temp(count, 3)
    velocity = components(fields['vel'])
    scratch = [cx.temp(1, count) for _ in range(3)]

    def difference():
        return [binary('sub', *graph.ends(value)) for value in velocity]

    def pressure(dst, excess, reciprocal, mask):
        value = binary('mul', binary('scale', excess, 0.5), reciprocal)
        cx.issue('fill', dst, dst, 0.)
        cx.issue('copy_if', dst, value, mask)
        return graph.ends(dst)

    for iteration in _rounds(cx, divergence_iterations):
        relative = difference()
        current = graph.scatter(dot(blocks[0], [binary('neg', value) for value in relative]), dot(blocks[1], relative))
        cx.issue('copy', divergence.rows(iteration, 1), current)
        if iteration == divergence_iterations:
            continue
        excess = cx.select(binary('greater', zero, current), binary('neg', current), 0.)
        delta = div_delta.rows(iteration, 1)
        left, right = pressure(delta, excess, div_inverse, solve)
        for axis, value in enumerate(velocity):
            impulse = graph.scatter(binary('mul', blocks[1][axis], right), binary('mul', blocks[0][axis], left),
                                    binary('mul', center[axis], delta))
            updated = binary('add', value, binary('mul', inverse, impulse))
            cx.issue('copy', scratch[axis], value)
            cx.issue('copy_if', scratch[axis], updated, solve)
        velocity, scratch = scratch, velocity
    for axis, value in enumerate(velocity):
        _vector(cx, 'write_axis', fields['divergence_vel'], value, axis)

    for iteration in _rounds(cx, density_iterations):
        flux = dot(difference(), gradient)
        rate = graph.scatter(binary('mul', weights[1], flux), binary('mul', weights[0], flux))
        predicted = binary('add', density, binary('mul', step, rate))
        error = binary('sub', predicted, rest)
        excess = cx.select(binary('greater', zero, error), zero, error)
        for target, value in ((rates, rate), (predictions, predicted), (constraints, excess)):
            cx.issue('copy', target.rows(iteration, 1), value)
        if iteration == density_iterations:
            continue
        ends = pressure(density_delta.rows(iteration, 1), excess, density_inverse, density_solve)
        scale = binary('mul', edge_step, binary('add', *ends))
        for axis, value in enumerate(velocity):
            push = binary('mul', scale, gradient[axis])
            change = graph.scatter(binary('mul', weights[1], binary('neg', push)), binary('mul', weights[0], push))
            cx.issue('copy', scratch[axis], value)
            cx.issue('copy_if', scratch[axis], binary('add', value, change), mobile)
        velocity, scratch = scratch, velocity

    moved = binary('mul', mobile, binary('greater', step, zero))
    for axis, position in enumerate(components(fields['pos'])):
        updated = binary('add', position, binary('mul', step, velocity[axis]))
        cx.issue('copy_if', position, updated, moved)
        _vector(cx, 'write_axis', fields['pos'], position, axis)
        _vector(cx, 'write_axis', fields['vel'], velocity[axis], axis)


def build(nparticle, nslot, divergence_iterations, density_iterations, *, min_neighbors=1, G=1):
    if any(not isinstance(size, (int, np.integer)) or size < 0
           for size in (divergence_iterations, density_iterations, min_neighbors)):
        raise ValueError('expected nonnegative integer iteration and neighbor counts')
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    vector, scalar = (nparticle, 3), (1, nparticle)
    inputs = (vector, vector, scalar, scalar, scalar, scalar, scalar, (nslot, 2), (nslot, 1), (nslot, 3), (1, 1))
    integers = ('valid', 'fixed', 'pair', 'pair_valid')
    for name, shape in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, int(divergence_iterations), int(density_iterations), int(min_neighbors))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, density, reference_density, valid, fixed, pair, pair_valid, grad_i, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, density, reference_density, valid, fixed, pair, pair_valid, grad_i, dt)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(pos, vel, mass, density, reference_density, valid, fixed, pair, pair_valid, grad_i, dt,
        divergence_iterations, density_iterations, *, min_neighbors=1, G=1):
    """Pack the float32 array interface, launch physical batches and trim padding."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), mass=np.asarray(mass),
                           density=np.asarray(density), valid=np.asarray(valid, bool), fixed=np.asarray(fixed, bool),
                           pair=np.asarray(pair), pair_valid=np.asarray(pair_valid, bool), grad_i=np.asarray(grad_i),
                           reference_density=np.broadcast_to(reference_density, (nenv, count)),
                           dt=np.broadcast_to(np.asarray(dt, np.float32), (nenv,)))
    if data.vel.shape != pos.shape or any(field.shape != (nenv, count) for field in
                                         (data.mass, data.density, data.valid, data.fixed)):
        raise ValueError('particle fields must match pos')
    if any(not np.isfinite(step) or step < 0 for step in data.dt):
        raise ValueError('expected finite nonnegative dt')
    if (data.pair_valid.ndim != 2 or len(data.pair_valid) != nenv or data.pair.dtype.kind not in 'iu'
            or data.pair.shape != (*data.pair_valid.shape, 2) or data.grad_i.shape != (*data.pair_valid.shape, 3)):
        raise ValueError('expected integer pairs, validity and gradient per slot')
    for first, second in data.pair[data.pair_valid]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = data.pair_valid.shape[1]
    if not slots:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
        data.grad_i = np.zeros((nenv, 1, 3), np.float32)
    leaf = build(max(1, count), max(1, slots), divergence_iterations, density_iterations,
                 min_neighbors=min_neighbors, G=G)
    rounds = (divergence_iterations + 1, None, divergence_iterations, density_iterations,
              density_iterations + 1, density_iterations + 1, density_iterations + 1, None, None)
    results = {name: np.empty(pos.shape if size is None else (nenv, size, count), np.float32)
               for name, size in zip(leaf.writes, rounds, strict=True)}
    if not count:
        return results
    width = 128 * G
    for batch, args in enumerate(leaf.batches(data)):
        for target, output in zip(results.values(), leaf.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *output.shape[2:])[:len(chunk), :target.shape[1]]
    return results
