"""Static preload on private physical ports. Moment rows are generalized axes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

_STATE = ('rotor_position', 'rotor_velocity', 'deflection', 'actuator_force', 'qfrc_actuator', 'unbalanced', 'energy')
BINDING = Binding('drive_preload_balance',
                  (*_STATE, 'qpos', 'target', 'actuator_moment', 'stiffness', 'force_min', 'force_max', 'selected'),
                  (*_STATE, 'committed'))


def _sum(cx, terms):
    result, *rest = terms
    for term in rest:
        result = cx.binary('add', result, term)
    return result


def _dot(cx, left, right):
    result = cx.temp(1, 1)
    cx.issue('sum_cols', result, cx.binary('mul', left, right))
    return result


def _expand(cx, scalar, width):
    if width == 1:
        return scalar
    result = cx.temp(1, width)
    cx.ops.append(('expand', result.ref(), scalar.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _linear(cx, vectors, coefficients):
    return _sum(cx, (cx.binary('mul', vector, _expand(cx, coeff, vector.shape[1]))
                     for vector, coeff in zip(vectors, coefficients, strict=True)))


def _inverse(cx, columns, free_spring, eps):
    """Weighted Greville update, including the dependent-column branch."""
    op = cx.binary
    inverse = []
    norms = [_dot(cx, col, op('mul', free_spring, col)) for col in columns]
    cutoff = op('scale', _sum(cx, norms), eps * eps)
    for axis, col in enumerate(columns):
        projection = [_dot(cx, row, col) for row in inverse]
        orthogonal = op('sub', col, _linear(cx, columns[:axis], projection)) if axis else col
        weighted = op('mul', free_spring, orthogonal)
        norm = _dot(cx, orthogonal, weighted)
        independent = op('greater', norm, cutoff)
        if axis:
            dependent = _linear(cx, inverse, projection)
            length = op('offset', _sum(cx, (op('mul', coef) for coef in projection)), 1.)
            divisor = cx.select(independent, norm, length)
            weighted = cx.select(_expand(cx, independent, col.shape[1]), weighted, dependent)
        else:
            divisor = cx.select(independent, norm, 1.)
            weighted = cx.select(_expand(cx, independent, col.shape[1]), weighted, 0.)
        row = _linear(cx, [weighted], [emit_recip(cx, divisor)])
        inverse = [op('sub', old, _linear(cx, [row], [coef]))
                   for old, coef in zip(inverse, projection, strict=True)]
        inverse.append(row)
    return inverse


def _minimum(cx, values, limit):
    """Minimum and first winning lane, excluding the sentinel."""
    best = cx.temp(1, 1)
    cx.issue('min_cols', best, values)
    remaining = cx.binary('lt', best, limit)
    winner = cx.temp(*values.shape)
    for index in range(values.shape[1]):
        exceeds = cx.binary('greater', values.cols(index), best)
        take = winner.cols(index)
        cx.issue('copy', take, remaining)
        cx.issue('mul', remaining, remaining, exceeds)
        cx.issue('sub', take, take, remaining)
    return best, winner


def _clip(cx, value, lower, upper):
    value = cx.select(cx.binary('greater', lower, value), lower, value)
    return cx.select(cx.binary('greater', value, upper), upper, value)


def _face(cx, columns, target, spring, compliance, lower, upper, unlocked, force, active, live):
    op = cx.binary
    width = force.shape[1]
    eps = 2.**-23 * max(width, len(columns))
    fixed = op('mul', force, active)
    remainder = [op('sub', target.cols(axis), _dot(cx, col, fixed)) for axis, col in enumerate(columns)]
    inverse = _inverse(cx, columns, cx.select(op('lt', active, .5), spring, 0.), eps)
    free = _linear(cx, inverse, remainder)
    trial = op('add', fixed, free)
    clipped = _clip(cx, trial, lower, upper)
    tolerance = op('scale', op('offset', op('abs', clipped), 1.), eps)
    outside = op('greater', op('abs', op('sub', trial, clipped)), tolerance)
    delta = op('sub', trial, force)
    fraction = op('mul', op('sub', clipped, force), emit_recip(cx, cx.select(outside, delta, 1.)))
    step, block = _minimum(cx, cx.select(outside, fraction, 2.), 2.)
    hit = _expand(cx, op('lt', step, 2.), width)
    step = cx.select(op('lt', step, 1.), step, 1.)
    moved = _clip(cx, op('add', force, _linear(cx, [delta], [step])), lower, upper)
    updated = cx.select(op('sub', hit, block), moved, clipped)

    residual = [op('sub', rhs, _dot(cx, col, free)) for col, rhs in zip(columns, remainder, strict=True)]
    magnitudes = [op('abs', col) for col in columns]
    scale = [op('add', op('abs', rhs), _dot(cx, col, op('abs', free)))
             for col, rhs in zip(magnitudes, remainder, strict=True)]
    noise = op('scale', op('offset', _linear(cx, magnitudes, scale), 1.), eps)
    sign = op('offset', op('scale', op('greater', updated, lower), -2.), 1.)
    gain = op('mul', sign, _linear(cx, columns, residual))
    stretch = op('mul', updated, compliance)
    dual = [_dot(cx, row, stretch) for row in inverse]
    saving = op('mul', sign, op('sub', _linear(cx, columns, dual), stretch))
    eligible = op('mul', op('mul', active, unlocked), op('lt', hit, .5))
    improve = cx.select(op('mul', eligible, op('greater', gain, noise)), gain, 0.)
    threshold = op('scale', op('offset', op('abs', stretch), 1.), eps)
    cheaper = op('mul', eligible, op('greater', saving, threshold))
    cheaper = op('mul', cheaper, op('le', op('greater', op('abs', gain), noise), 0.))
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, improve)
    score = cx.select(_expand(cx, op('le', total, 0.), width), cx.select(cheaper, saving, 0.), improve)
    best, release = _minimum(cx, op('scale', score, -1.), 0.)
    cx.issue('copy_if', force, updated, live)
    cx.issue('copy_if', active, op('sub', op('add', active, block), release), live)
    changed = op('add', hit, _expand(cx, op('lt', best, 0.), width))
    cx.issue('mul', live, live, op('ge', changed, 1.))


def emit(cx, state, qpos, target, moment, spring, lower, upper, selected):
    """Emit the whole solve and commit; lower this stream with execute_ops."""
    op = cx.binary
    nv, nu = moment.shape
    mask = op('copy', selected)
    live = _expand(cx, mask, nu) if nu > 1 else op('copy', mask)
    columns = [moment.rows(axis, 1) for axis in range(nv)]
    positive = op('lt', op('le', spring, 0.), .5)
    lower, upper = (cx.select(positive, bound, 0.) for bound in (lower, upper))
    compliance = emit_recip(cx, cx.select(positive, spring, 1.))
    unlocked = op('greater', upper, lower)
    active = op('lt', unlocked, .5)
    zero = cx.temp(1, nu)
    cx.issue('fill', zero, zero, 0.)
    force = _clip(cx, zero, lower, upper)
    start = len(cx.ops)
    counts = cx.instructions.copy()
    rounds = 4 * nu + 1
    _face(cx, columns, target, spring, compliance, lower, upper, unlocked, force, active, live)
    cx.ops[start:] = [('faces', rounds, tuple(cx.ops[start:]), None)]
    for engine, before in counts.items():
        cx.instructions[engine] += (rounds - 1) * (cx.instructions[engine] - before)

    stretch = op('mul', force, compliance)
    position = op('add', _linear(cx, columns, [qpos.cols(axis) for axis in range(nv)]), stretch)
    actual = cx.temp(1, nv)
    for axis, col in enumerate(columns):
        cx.issue('copy', actual.cols(axis), _dot(cx, col, force))
    energy = op('scale', _dot(cx, force, stretch), .5)
    values = (position, zero, stretch, force, actual, op('sub', target, actual), energy)
    masks = {width: _expand(cx, mask, width) for width in {nu, nv, 1}}
    return tuple(cx.select(masks[new.shape[1]], new, old) for new, old in zip(values, state, strict=True)) + (selected,)


def _execute(tiles, ops):
    for code, dest, left, right in ops:
        if code == 'expand':
            dst = _conv._view(tiles, dest)
            src = _conv._view(tiles, left).broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, ((code, dest, left, right),))


def _iterate(tiles, rounds, ops):
    def body(index):
        _execute(tiles, ops)

    nl.fori_loop(0, rounds, body, unroll=False)


def execute_ops(tiles, ops):
    for code, dest, left, right in ops:
        if code == 'faces':
            _iterate(tiles, dest, left)
        else:
            _execute(tiles, ((code, dest, left, right),))


def build(m=None, G=1, *, nu=None, nv=None):
    """Supply broadcast bounds, transposed moments and an int32 0/1 selection mask."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    drive, axis, scalar = (1, nu), (1, nv), (1, 1)
    sizes = (drive,) * 4 + (axis, axis, scalar, axis, axis, (nv, nu), drive, drive, drive, (1, 1, nl.int32))
    inputs = tuple(cx.temp(*size) for size in sizes)
    outputs = tuple(tile.slot for tile in emit(cx, inputs[:7], *inputs[7:]))
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)

    @nki.jit
    def kernel(position, velocity, stretch, force, actual, residual, energy, qpos, target, moment,
               spring, lower, upper, selected):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate((position, velocity, stretch, force, actual, residual, energy,
                                      qpos, target, moment, spring, lower, upper, selected)):
            nisa.dma_copy(dst=tiles[index], src=data)
        execute_ops(tiles, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    cx.instructions['DMA'] = len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * (len(inputs) - 1) + (np.int32,))
