"""Fixed-order clutch sweeps with resident, shared shaft speeds."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_clutch', ('qvel', 'inv_inertia', 'ratio', 'torque_limit', 'engagement', 'dt',
                                 'initial_impulse', 'initial_valid'),
                  ('qvel', 'impulse', 'connected', 'slip', 'slip_power', 'round_impulse', 'round_delta'))


def _clip(cx, value, lower, upper):
    for left, right, bound in ((lower, value, lower), (value, upper, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, bound, outside)
        cx.release(outside)


def _commit(cx, velocity, pair, first, second, delta):
    for shaft, response in zip(pair, (first, second), strict=True):
        change = cx.binary('mul', response, delta)
        speed = velocity.cols(shaft)
        cx.issue('add', speed, speed, change)
        cx.release(change)


def _slip(cx, dest, velocity, pair, ratio):
    first, second = pair
    cx.issue('mul', dest, velocity.cols(second), ratio)
    cx.issue('sub', dest, velocity.cols(first), dest)


def emit(cx, qvel, inv_inertia, ratio, torque_limit, engagement, dt, initial_impulse, initial_valid,
         shaft_id, order, iterations):
    """Borrow inputs. A zero-round solve produces no physical trace tiles."""
    rows = len(shaft_id)
    first = cx.temp(1, rows)
    second = cx.temp(1, rows)
    timestep = cx.temp(1, rows)
    for row, (left, right) in enumerate(shaft_id):
        cx.issue('copy', first.cols(row), inv_inertia.cols(left))
        cx.issue('copy', second.cols(row), inv_inertia.cols(right))
        cx.issue('copy', timestep.cols(row), dt)
    cx.issue('mul', second, ratio, second)
    diagonal = cx.binary('mul', ratio, second)
    cx.issue('add', diagonal, first, diagonal)
    cx.issue('neg', second, second)

    zero = cx.binary('fill', ratio, 0.)
    one = cx.binary('fill', ratio, 1.)
    budget = cx.binary('copy', engagement)
    _clip(cx, budget, zero, one)
    cx.issue('mul', budget, torque_limit, budget)
    cx.issue('mul', budget, budget, timestep)
    live = cx.binary('greater', diagonal, zero)
    engaged = cx.binary('greater', budget, zero)
    cx.issue('mul', live, live, engaged)
    cx.release(engaged)
    cx.release(zero)
    cx.release(one)
    connected = cx.temp(1, rows, nl.int32)
    cx.issue('copy', connected, live)
    lower = cx.binary('neg', budget)

    magnitude = cx.binary('abs', initial_impulse)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    valid = cx.select(initial_valid, finite, 0.)
    cx.release(finite)
    cx.issue('mul', valid, valid, live)
    impulse = cx.select(valid, initial_impulse, 0.)
    cx.release(valid)
    _clip(cx, impulse, lower, budget)
    warm = cx.binary('fill', qvel, 0.)
    for row, pair in enumerate(shaft_id):
        _commit(cx, warm, pair, first.cols(row), second.cols(row), impulse.cols(row))
    velocity = cx.binary('add', qvel, warm)
    cx.release(warm)

    traces = ()
    if iterations:
        safe = cx.select(live, diagonal, 1.)
        inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
        cx.release(safe)
        history = cx.temp(iterations, rows)
        changes = cx.temp(iterations, rows)
        traces = history, changes
        trial = cx.temp(1, 1)
        for step in range(iterations):
            for row in order:
                old = impulse.cols(row)
                delta = changes.rows(step, 1).cols(row)
                _slip(cx, trial, velocity, shaft_id[row], ratio.cols(row))
                cx.issue('mul', trial, trial, inverse.cols(row))
                cx.issue('sub', trial, old, trial)
                _clip(cx, trial, lower.cols(row), budget.cols(row))
                new = history.rows(step, 1).cols(row)
                cx.issue('fill', new, new, 0.)
                cx.issue('copy_if', new, trial, live.cols(row))
                cx.issue('sub', delta, new, old)
                cx.issue('copy', old, new)
                _commit(cx, velocity, shaft_id[row], first.cols(row), second.cols(row), delta)
        cx.release(trial)
        cx.release(inverse)
    for tile in (diagonal, live, first, second, lower, budget):
        cx.release(tile)
    slip = cx.temp(1, rows)
    for row, pair in enumerate(shaft_id):
        _slip(cx, slip.cols(row), velocity, pair, ratio.cols(row))
    product = cx.binary('mul', impulse, slip)
    power = cx.binary('abs', product)
    cx.release(product)
    rate = emit_recip(cx, timestep, seed=_vector_recip, steps=0)
    cx.issue('mul', power, power, rate)
    cx.release(rate)
    cx.release(timestep)
    return velocity, impulse, connected, slip, power, *traces


def build(m=None, G=1, *, shaft_id, order, iterations, shafts=None):
    """Specialize topology and schedule; dt is one positive scalar per environment."""
    pairs = np.asarray(shaft_id)
    scan = np.asarray(order)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or pairs.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer shaft pairs')
    rows = len(pairs)
    if shafts is None:
        shafts = int(pairs.max()) + 1
    topology = tuple(map(tuple, pairs.tolist()))
    if any(not (0 <= left < shafts and 0 <= right < shafts) or left == right for left, right in topology):
        raise ValueError('each clutch requires two distinct shaft indices in range')
    if scan.dtype.kind not in 'iu' or scan.shape != (rows,) or sorted(scan.tolist()) != list(range(rows)):
        raise ValueError('order must be a permutation of row indices')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    schedule = tuple(scan.tolist())
    if m is not None:
        key = (__name__, G, shafts, topology, schedule, iterations)
        return m.cache(key, lambda: build(G=G, shafts=shafts, shaft_id=topology, order=schedule, iterations=iterations))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, width) for width in (shafts, shafts, rows, rows, rows, 1, rows))
    inputs += (cx.temp(1, rows, nl.int32),)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, topology, schedule, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(qvel, inv_inertia, ratio, torque_limit, engagement, dt, initial_impulse, initial_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (qvel, inv_inertia, ratio, torque_limit, engagement, dt, initial_impulse, initial_valid)
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,),
                        output_names=BINDING.writes[:len(outputs)])
