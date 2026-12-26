"""Runtime island unions and interleaved, independent rigid-body PGS sweeps."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pgs_island_step',
                  ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'efc_J', 'bias', 'efc_active', 'unilateral'),
                  ('body_island', 'row_island', 'impulse', 'delta', 'cvel'))


def _issue(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op in ('body_min', 'body_sum'):
            data = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=data, axis=(3,),
                               op=nl.min if op == 'body_min' else nl.add, engine=nisa.vector_engine)
        elif op in ('match', 'product', 'assign'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            other = _conv._view(slots, right)
            if op == 'assign':
                mask = other.view(nl.uint32).broadcast(3, dst.shape[3])
                values = src.broadcast(2, dst.shape[2]) if src.shape[2] == 1 else src
                nisa.tensor_copy_predicated(dst=dst, src=values, predicate=mask)
            else:
                rhs = other.broadcast(2, dst.shape[2]) if other.shape[2] == 1 else other
                rhs = rhs.broadcast(3, dst.shape[3]) if rhs.shape[3] == 1 else rhs
                nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=nl.equal if op == 'match' else nl.multiply,
                                   engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _owners(cx, labels, mask, dest):
    selected = cx.select(mask, labels, float(labels.shape[0]))
    _issue(cx, 'body_min', dest, selected)
    cx.release(selected)


def _partition(cx, mass, inertia, ends=None, active=None):
    bodies, rows = mass.shape[0], ends.shape[0] if ends is not None else 0
    magnitude = cx.binary('abs', inertia)
    total = cx.temp(bodies, 1)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    weight = cx.binary('abs', mass)
    cx.issue('add', total, total, weight)
    cx.release(weight)
    fixed = cx.binary('le', total, 0.)
    cx.release(total)
    indices = cx.temp(bodies, 1)
    for body in range(bodies):
        cx.issue('fill', indices.rows(body, 1), indices.rows(body, 1), float(body))
    labels = cx.binary('copy', indices)
    sentinel = cx.binary('fill', labels, float(bodies))
    cx.issue('copy_if', labels, sentinel, fixed)
    endpoint_masks = []
    for row in range(rows):
        pair = []
        roots = cx.temp(1, 2)
        for side in range(2):
            mask = cx.temp(bodies, 1)
            _issue(cx, 'match', mask, indices, ends.rows(row, 1).cols(side))
            _issue(cx, 'product', mask, mask, active.cols(row))
            pair.append(mask)
            _owners(cx, labels, mask, roots.cols(side))
        endpoint_masks.append(pair)
        first, second = roots.cols(0), roots.cols(1)
        reverse = cx.binary('greater', first, second)
        high = cx.select(reverse, first, second)
        low = cx.select(reverse, second, first)
        cx.release(reverse)
        cx.release(roots)
        members = cx.temp(bodies, 1)
        _issue(cx, 'match', members, labels, high)
        _issue(cx, 'assign', labels, low, members)
        cx.issue('copy_if', labels, sentinel, fixed)
        for tile in (members, high, low):
            cx.release(tile)
    cx.release(indices)
    cx.release(sentinel)
    row_labels = cx.temp(1, rows) if rows else None
    for row, (first, second) in enumerate(endpoint_masks):
        incident = cx.binary('add', first, second)
        _owners(cx, labels, incident, row_labels.cols(row))
        cx.release(incident)
    outputs = []
    for values in (labels, row_labels):
        if values is None:
            outputs.append(None)
            continue
        valid = cx.binary('lt', values, float(bodies))
        signed = cx.select(valid, values, -1.)
        result = cx.temp(*values.shape, nl.int32)
        cx.issue('copy', result, signed)
        outputs.append(result)
        for tile in (values, valid, signed):
            cx.release(tile)
    return *outputs, fixed, endpoint_masks


def _dot(cx, left, right, dest):
    product = cx.binary('mul', left, right)
    partial = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', partial, product)
    cx.release(product)
    _issue(cx, 'body_sum', dest, partial)
    cx.release(partial)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral, iterations):
    """Borrow the frame. Disjoint islands commute; retain slot order within each sweep."""
    rows = bias.shape[1]
    bodies, owners, fixed, pairs = _partition(cx, inv_mass, inv_inertia, body_id, efc_active)
    velocity = cx.binary('copy', cvel)
    if not rows:
        cx.release(fixed)
        return bodies, cx.temp(1, 0, nl.int32), cx.temp(1, 0), cx.temp(iterations, 0), velocity
    impulse = cx.binary('fill', bias, 0.)
    delta = cx.temp(iterations, rows)
    diagonal = cx.temp(1, rows)
    constraints = []
    for row, pair in enumerate(pairs):
        jac = cx.binary('fill', cvel, 0.)
        for side, mask in enumerate(pair):
            _issue(cx, 'assign', jac, efc_J.rows(row, 1).cols(6 * side, 6), mask)
            cx.release(mask)
        response = cx.temp(*jac.shape)
        angular = _math.emit_mat_vec(cx, inv_inertia, jac.cols(0, 3))
        cx.issue('copy', response.cols(0, 3), angular)
        cx.release(angular)
        _issue(cx, 'product', response.cols(3, 3), jac.cols(3, 3), inv_mass)
        _dot(cx, jac, response, diagonal.cols(row))
        constraints.append((jac, response))
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.binary('greater', diagonal, zero)
    safe = cx.select(live, diagonal, 1.)
    target = cx.select(live, bias, 0.)
    cx.release(diagonal)
    for step in range(iterations):
        for row, (jac, response) in enumerate(constraints):
            old = impulse.cols(row)
            change = delta.rows(step, 1).cols(row)
            residual = cx.temp(1, 1)
            _dot(cx, jac, velocity, residual)
            cx.issue('add', residual, residual, target.cols(row))
            correction = emit_div(cx, residual, safe.cols(row), seed=_vector_recip, steps=0)
            cx.release(residual)
            new = cx.binary('sub', old, correction)
            cx.release(correction)
            negative = cx.binary('lt', new, 0.)
            projected = cx.select(negative, zero.cols(row), new)
            cx.release(negative)
            cx.issue('copy_if', new, projected, unilateral.cols(row))
            cx.release(projected)
            applied = cx.select(live.cols(row), new, 0.)
            cx.release(new)
            cx.issue('sub', change, applied, old)
            cx.issue('copy', old, applied)
            cx.release(applied)
            update = cx.temp(*velocity.shape)
            _issue(cx, 'product', update, response, change)
            changed = cx.binary('abs', update)
            cx.issue('add', update, velocity, update)
            cx.issue('copy_if', velocity, update, changed)
            cx.release(changed)
            cx.release(update)
    for jac, response in constraints:
        cx.release(jac)
        cx.release(response)
    for tile in (live, safe, zero, target):
        cx.release(tile)
    _issue(cx, 'assign', velocity, cvel, fixed)
    cx.release(fixed)
    return bodies, owners, impulse, delta, velocity


def build(m=None, G=1, *, bodies, rows, iterations):
    """Specialize only sizes, not endpoint identities, activity or inverse properties."""
    if any(type(size) is not int for size in (bodies, rows, iterations)) or bodies < 1 or min(rows, iterations) < 0:
        raise ValueError('expected positive bodies and nonnegative rows and iterations')
    if m is not None:
        return m.cache((__name__, G, bodies, rows, iterations),
                       lambda: build(G=G, bodies=bodies, rows=rows, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(bodies, 6), cx.temp(bodies, 1), cx.temp(bodies, 9))
    if rows:
        inputs += (cx.temp(rows, 2, nl.int32), cx.temp(rows, 12), cx.temp(1, rows),
                   cx.temp(1, rows, nl.int32), cx.temp(1, rows, nl.int32))
        results = emit(cx, *inputs, iterations)
    else:
        labels, _, fixed, _ = _partition(cx, inputs[1], inputs[2])
        cx.release(fixed)
        results = (labels, None, None, None, inputs[0])
    outputs = {name: tile.slot for name, tile in zip(BINDING.writes, results, strict=True)
               if tile is not None and all(tile.shape)}
    dests = tuple(outputs.values())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(dests)

    def run(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in dests:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    if rows:
        @nki.jit
        def kernel(cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral):
            return run((cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral))
    else:
        @nki.jit
        def kernel(cvel, inv_mass, inv_inertia):
            return run((cvel, inv_mass, inv_inertia))

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(dtypes[:len(inputs)]), BINDING.reads[:len(inputs)],
                        tuple(outputs))
