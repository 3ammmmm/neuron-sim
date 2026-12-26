"""Resident weighted slack allocation and unilateral pool projection."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.chains.pbd_arc_transmission.kernel import _accumulate, _predict, _topology
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class SlackPoolStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    allocation: np.ndarray
    remaining: np.ndarray
    released: np.ndarray


BINDING = Binding('pbd_slack_pool', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                     'budget', 'compliance', 'rest_length', 'lower', 'upper', 'weight',
                                     'branch_valid'), SlackPoolStep._fields)


def _sum(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(row, 1))
    return total


def _replace_if_greater(cx, dest, source, left, right):
    mask = cx.binary('greater', left, right)
    cx.issue('copy_if', dest, source, mask)
    cx.release(mask)


def _bounds(cx, paths):
    fields = cx.fields
    ones = cx.binary('fill', fields['lower'], 1.)
    enabled = cx.select(fields['branch_valid'], ones, 0.)
    for branch, path in enumerate(paths):
        row = enabled.rows(branch, 1)
        for node in sorted(set(path)):
            active = cx.select(fields['valid'].rows(node, 1), row, 0.)
            cx.issue('copy', row, active)
            cx.release(active)
    lower, upper, weight = (cx.select(enabled, fields[name], fill)
                            for name, fill in (('lower', 0.), ('upper', 0.), ('weight', 1.)))
    return enabled, lower, upper, weight, emit_recip(cx, weight), ones


def _allocate(cx, demand, lower, upper, weight, inverse, ones):
    """Find the least feasible breakpoint, then solve on its left affine interval."""
    budget = cx.fields['budget']
    allocation = cx.fields['allocation']
    cx.issue('copy', allocation, demand)
    _replace_if_greater(cx, allocation, lower, lower, allocation)
    _replace_if_greater(cx, allocation, upper, allocation, upper)
    total = _sum(cx, allocation)
    limited = cx.binary('greater', total, budget)
    cx.release(total)
    enter = cx.binary('sub', demand, upper)
    leave = cx.binary('sub', demand, lower)
    for tile in (enter, leave):
        cx.issue('mul', tile, tile, weight)
    stop = cx.binary('copy', leave.rows(0, 1))
    for branch in range(1, leave.shape[0]):
        price = leave.rows(branch, 1)
        _replace_if_greater(cx, stop, price, price, stop)
    for breaks in (enter, leave):
        for branch in range(breaks.shape[0]):
            price = breaks.rows(branch, 1)
            trial = cx.binary('mul_rows', inverse, price)
            cx.issue('sub', trial, demand, trial)
            expanded = cx.binary('mul_rows', ones, price)
            interior = cx.binary('greater', expanded, enter)
            clipped = cx.select(interior, trial, upper)
            above = cx.binary('greater', leave, expanded)
            bounded = cx.select(above, clipped, lower)
            cost = _sum(cx, bounded)
            over = cx.binary('greater', cost, budget)
            candidate = cx.select(over, stop, price)
            _replace_if_greater(cx, stop, candidate, stop, candidate)
            for tile in (trial, expanded, interior, clipped, above, bounded, cost, over, candidate):
                cx.release(tile)
    price = cx.binary('mul_rows', ones, stop)
    interior = cx.binary('greater', price, enter)
    below = cx.binary('greater', price, leave)
    zero = cx.binary('fill', ones, 0.)
    free = cx.select(below, zero, interior)
    slope = cx.select(free, inverse, 0.)
    at_stop = cx.binary('sub', leave, price)
    cx.issue('mul', at_stop, at_stop, slope)
    cx.issue('add', at_stop, at_stop, lower)
    base = cx.select(interior, at_stop, upper)
    for tile in (enter, leave, stop, price, interior, below, free, at_stop, zero):
        cx.release(tile)
    denom = _sum(cx, slope)
    flat = cx.binary('le', denom, 0.)
    cx.issue('copy_if', denom, ones.rows(0, 1), flat)
    cx.release(flat)
    unused = _sum(cx, base)
    cx.issue('sub', unused, budget, unused)
    offset = emit_div(cx, unused, denom)
    cx.issue('mul_rows', slope, slope, offset)
    cx.issue('add', base, base, slope)
    _replace_if_greater(cx, base, lower, lower, base)
    _replace_if_greater(cx, base, allocation, base, allocation)
    floor_sum = _sum(cx, lower)
    available = cx.binary('greater', budget, floor_sum)
    room = cx.binary('mul_rows', ones, available)
    solution = cx.select(room, base, lower)
    mask = cx.binary('mul_rows', ones, limited)
    cx.issue('copy_if', allocation, solution, mask)
    for tile in (limited, slope, base, denom, unused, offset, floor_sum, available, room, solution, mask):
        cx.release(tile)


def _geometry(cx, points, topology, enabled):
    start, end, incidence = topology
    origin = conv.gather_static(cx, points, start)
    direction = conv.gather_static(cx, points, end)
    cx.issue('sub', direction, direction, origin)
    cx.release(origin)
    lengths = _normalize(cx, direction)
    arcs = cx.binary('fill', enabled, 0.)
    for branch, terms in enumerate(incidence):
        for edge, count in terms:
            _accumulate(cx, arcs.rows(branch, 1), lengths.rows(edge, 1), count)
    cx.release(lengths)
    cx.issue('sub', arcs, arcs, cx.fields['rest_length'])
    demand = cx.select(enabled, arcs, 0.)
    cx.issue('fill', arcs, arcs, 0.)
    _replace_if_greater(cx, demand, arcs, arcs, demand)
    cx.release(arcs)
    return direction, demand


def _project(cx, points, mass, topology, direction, active, demand, alpha):
    start, end, incidence = topology
    counts = cx.binary('fill', direction.cols(0), 0.)
    for branch, terms in enumerate(incidence):
        for edge, count in terms:
            _accumulate(cx, counts.rows(edge, 1), active.rows(branch, 1), count)
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), counts)
    cx.release(counts)
    gradient = cx.binary('fill', points, 0.)
    cx.issue('neg', direction, direction)
    conv.scatter_add_static(cx, gradient, start, direction)
    cx.issue('neg', direction, direction)
    conv.scatter_add_static(cx, gradient, end, direction)
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, mass)
    response = _sum(cx, terms)
    cx.release(terms)
    gap = cx.binary('sub', demand, cx.fields['allocation'])
    cx.issue('mul', gap, gap, active)
    excess = _sum(cx, gap)
    cx.release(gap)
    multiplier = cx.fields['multiplier']
    zero = cx.binary('fill', excess, 0.)
    clear = cx.binary('le', excess, 0.)
    cx.issue('copy_if', multiplier, zero, clear)
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, residual, excess)
    cx.issue('neg', residual, residual)
    movable = cx.binary('greater', response, zero)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(movable, response, 1.)
    numerator = cx.select(movable, residual, 0.)
    change = emit_div(cx, numerator, denominator)
    cx.issue('add', multiplier, multiplier, change)
    scale = cx.binary('mul_rows', mass, change)
    for axis in range(3):
        correction = gradient.cols(axis)
        cx.issue('mul', correction, correction, scale)
        updated = cx.binary('add', points.cols(axis), correction)
        magnitude = cx.binary('abs', correction)
        cx.issue('copy_if', points.cols(axis), updated, magnitude)
        cx.release(updated)
        cx.release(magnitude)
    for tile in (gradient, response, excess, zero, clear, residual, movable, denominator, numerator, change, scale):
        cx.release(tile)


def emit(cx, model, constants):
    paths, iterations = model
    fields = cx.fields
    mass, dynamic = _predict(cx)
    points = cx.binary('copy', fields['predicted_position'])
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    remaining = fields['remaining']
    cx.issue('copy', remaining, fields['budget'])
    if paths:
        topology = _topology(paths)
        enabled, *bounds = _bounds(cx, paths)
        step = fields['timestep'].cols(0)
        squared = cx.binary('mul', step, step)
        alpha = emit_div(cx, fields['compliance'], squared)
        cx.release(squared)
        for turn in range(iterations + 1):
            direction, demand = _geometry(cx, points, topology, enabled)
            _allocate(cx, demand, *bounds)
            active = cx.binary('greater', demand, fields['allocation'])
            if turn < iterations:
                _project(cx, points, mass, topology, direction, active, demand, alpha)
            else:
                cx.issue('le', fields['released'], active, 0.)
                spent = _sum(cx, fields['allocation'])
                cx.issue('sub', remaining, fields['budget'], spent)
                cx.issue('fill', spent, spent, 0.)
                _replace_if_greater(cx, remaining, spent, spent, remaining)
                cx.release(spent)
            for tile in (direction, demand, active):
                cx.release(tile)
        for tile in (enabled, *bounds, alpha):
            cx.release(tile)
    delta = cx.binary('sub', points, fields['position'])
    inverse = emit_recip(cx, fields['timestep'])
    cx.issue('mul_rows', delta, delta, inverse)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), delta.cols(axis), dynamic)
    cx.issue('copy', fields['position'], points)
    for tile in (points, mass, dynamic, delta, inverse):
        cx.release(tile)


def build(paths, nparticle, iterations, G=1):
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    paths = tuple(np.asarray(path) for path in paths)
    if any(path.ndim != 1 or path.size < 2 or path.dtype.kind not in 'iu'
           or any(not 0 <= node < nparticle for node in path) for path in paths):
        raise ValueError('expected paths of at least two in-range particle indices')
    paths = tuple(path.tolist() for path in paths)
    reads = BINDING.reads if paths else BINDING.reads[:7]
    writes = BINDING.writes if paths else (*BINDING.writes[:4], 'remaining')
    cx = conv.Context(G)
    for name in dict.fromkeys(reads + writes):
        if name == 'timestep':
            shape = (1, 3)
        elif name in ('position', 'velocity', 'acceleration', 'predicted_position'):
            shape = (nparticle, 3)
        elif name in ('inv_mass', 'valid'):
            shape = (nparticle, 1)
        elif name in ('budget', 'compliance', 'multiplier', 'remaining'):
            shape = (1, 1)
        else:
            shape = (len(paths), 1)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name.endswith('valid') else nl.float32)
    emit(cx, (paths, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def pool_kernel(timestep, position, velocity, acceleration, inv_mass, valid, budget, compliance=None,
                    rest_length=None, lower=None, upper=None, weight=None, branch_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, budget, compliance,
                rest_length, lower, upper, weight, branch_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name.endswith('valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       pool_kernel, shapes[:inputs], types, input_names=reads, output_names=writes)


def pbd_slack_pool(timestep, position, velocity, acceleration, inv_mass, rest_length, lower, upper,
                   weight, budget, compliance, paths, valid, branch_valid, iterations) -> SlackPoolStep:
    """Validate standalone float32 inputs and launch the resident NKI step."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected (E,N,3) particle vectors')
    size, nodes = position.shape[:2]
    paths = tuple(paths)
    kernel = build(paths, nodes, iterations)
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    data = SimpleNamespace(nenv=size, timestep=np.broadcast_to(step, (size, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, valid=valid, budget=budget,
                           compliance=compliance, rest_length=rest_length, lower=lower, upper=upper,
                           weight=weight, branch_valid=branch_valid)
    branch_shape = (size, len(paths))
    shapes = ((size, 3), *([position.shape] * 3), (size, nodes), (size, nodes), (size,), (size,), *([branch_shape] * 5))
    for name, shape in zip(kernel.reads, shapes, strict=True):
        field = getattr(data, name)
        if field.dtype != (np.bool_ if name.endswith('valid') else np.float32):
            raise TypeError('expected float32 fields and boolean masks')
        if field.shape != shape:
            raise ValueError(f'invalid shape for {name}')
    if not np.isfinite(inv_mass[valid]).all() or not (inv_mass[valid] >= 0).all():
        raise ValueError('expected finite nonnegative inverse masses')
    checked = branch_valid.copy()
    for branch, path in enumerate(paths):
        checked[:, branch] &= valid[:, path].all(axis=1)
    if (not all(np.isfinite(field[checked]).all() for field in (rest_length, lower, upper, weight))
            or not np.isfinite(budget).all() or not np.isfinite(compliance).all() or not (compliance >= 0).all()
            or not (rest_length[checked] >= 0).all() or not (lower[checked] >= 0).all()
            or not (weight[checked] > 0).all() or not (upper[checked] >= lower[checked]).all()
            or not (budget >= lower.sum(axis=1, where=checked)).all()):
        raise ValueError('expected finite feasible pool parameters')
    result = SlackPoolStep(*(np.empty_like(field) for field in (position, position, velocity, budget,
                                                                lower, budget, branch_valid)))
    for batch, args in enumerate(kernel.batches(data)):
        for name, tile in zip(kernel.output_names, kernel.simulate_batch(*args), strict=True):
            chunk = getattr(result, name)[batch * 128:(batch + 1) * 128]
            chunk[:] = tile[:len(chunk)].reshape(chunk.shape)
    return result
