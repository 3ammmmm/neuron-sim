"""Batched mass and first-moment projection with transactional inertia updates."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.drives.drive_smooth_allocation import kernel as drive_smooth_allocation
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('body_mass_redistribution',
                  ('base_mass', 'body_ipos', 'base_inertia', 'group', 'mass_delta', 'lower', 'upper',
                   'preserve_com', 'selected', 'body_mass', 'body_inertia'), ('body_mass', 'body_inertia', 'bad'))
_Data = make_data_class((*BINDING.reads, 'bad'))
_EPS = 2.**-20


def bind(body_mass, body_ipos, body_inertia, *, group, mass_delta, lower, upper,
         preserve_com=False, selected=None, current=None):
    size, count = len(body_mass), len(mass_delta)
    batch = (count, size)
    if any(value.dtype != np.float32 for value in (body_mass, body_ipos, body_inertia, mass_delta, lower, upper)):
        raise TypeError('expected float32')
    if (not size or body_mass.shape != (size,) or body_ipos.shape != (size, 3)
            or body_inertia.shape not in ((size, 3), (size, 3, 3)) or mass_delta.shape != batch
            or any(value.shape not in ((size,), batch) for value in (lower, upper))):
        raise ValueError('invalid array shape')
    if (not all(np.isfinite(value).all() for value in (body_mass, body_ipos, body_inertia))
            or (body_mass < 0).any() or body_inertia[body_mass == 0].any()):
        raise ValueError('invalid shared inertial parameters')
    ids = np.unique(group)
    groups = len(ids)
    if (group.shape != (size,) or group.dtype.kind not in 'iu'
            or not np.array_equal(ids, np.arange(groups))):
        raise ValueError('expected contiguous integer groups')
    axes = np.asarray(preserve_com)
    if axes.dtype != bool or axes.shape not in ((), (groups,), (groups, 3)):
        raise ValueError('invalid moment mask')
    axes = np.broadcast_to(axes[:, None] if axes.ndim == 1 else axes, (count, groups, 3))
    if selected is None:
        selected = np.ones(count, bool)
    if selected.shape != (count,) or selected.dtype != bool:
        raise ValueError('invalid selection')

    def shared(value):
        return np.broadcast_to(value, (count, *value.shape))

    mass, inertia = shared(body_mass), shared(body_inertia)
    sources = []
    for name, base in (('body_mass', mass), ('body_inertia', inertia)):
        source = base if current is None else current[name]
        if source.shape != base.shape or source.dtype != np.float32:
            raise ValueError(f'invalid current {name}')
        sources.append(source)
    model = Model(Option(), dict(nbody=size, ngroup=groups, width=body_inertia.size // size), {}, {}, np.float32)
    return model, _Data(count, np.float32, mass, shared(body_ipos), inertia, shared(group), mass_delta,
                         np.broadcast_to(lower, batch), np.broadcast_to(upper, batch), axes, selected, *sources,
                         np.empty(count, bool))


def body_mass_redistribution(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return dict(body_mass=result.body_mass, body_inertia=result.body_inertia), result.bad


class _Work(drive_smooth_allocation._Scratch):
    def tile(self, rows, cols):
        return self.own(self.cx.temp(rows, cols))

    def reduce(self, value, kind='sum_cols'):
        result = self.tile(value.shape[0], 1)
        self.cx.issue(kind, result, value)
        return result

    def dot(self, left, right):
        return self.reduce(self.op('mul', left, right))

    def scale(self, value, factor):
        rows, cols = value.shape
        result = self.tile(rows, cols)
        pattern = _chol._pattern
        _chol._binary(self.cx, 'broadcast_mul', pattern(self.cx, result, rows, cols, cols, 1),
                      pattern(self.cx, value, rows, cols, self.cx.shapes[value.slot][-1], 1),
                      pattern(self.cx, factor, rows, cols, self.cx.shapes[factor.slot][-1], 0))
        return result

    def inverse(self, norm, cutoff=0.):
        mask = self.op('le', self.op('le', norm, cutoff), 0.)
        return self.own(emit_recip_or(self.cx, norm, mask, 0.))

    def tolerance(self, value, eps=_EPS):
        return self.op('scale', self.op('offset', self.op('abs', value), 1.), eps)

    def finite(self, value):
        return self.op('lt', self.op('mask_bits', value, 0x7fffffff), float('inf'))

    def first(self, mask):
        result = self.tile(*mask.shape)
        remain = self.op('fill', mask.cols(0), 1.)
        for index in range(mask.shape[1]):
            col = result.cols(index)
            self.cx.issue('mul', col, mask.cols(index), remain)
            self.cx.issue('sub', remain, remain, col)
        return result

    def apply(self, matrix, vector):
        result = self.tile(vector.shape[0], len(matrix))
        for index, row in enumerate(matrix):
            self.cx.issue('sum_cols', result.cols(index), self.op('mul', row, vector))
        return result

    def combine(self, matrix, weights):
        total = self.scale(matrix[0], weights.cols(0))
        for index, row in enumerate(matrix[1:], 1):
            self.cx.issue('add', total, total, self.scale(row, weights.cols(index)))
        return total


def _solve(work, matrix, free, origin):
    """Factor the free row space, then orthogonalize its images in constraint space.

    For orthogonal images u=A v, A+ = sum(v u.T / dot(u,u)). Applying
    the transpose to the correction gives the minimum-norm bound dual.
    """
    op = work.op
    basis, pairs = [], []
    for row in matrix:
        direction = op('mul', row, free)
        for axis, inverse in basis:
            coeff = op('mul', work.dot(direction, axis), inverse)
            direction = op('sub', direction, work.scale(axis, coeff))
        norm = work.dot(direction, direction)
        inverse = work.inverse(norm, _EPS ** 2)
        direction = work.scale(direction, op('le', op('le', inverse, 0.), 0.))
        basis.append((direction, inverse))
        image = work.apply(matrix, direction)
        for vector, mapped, reciprocal in pairs:
            coeff = op('mul', work.dot(image, mapped), reciprocal)
            image = op('sub', image, work.scale(mapped, coeff))
            direction = op('sub', direction, work.scale(vector, coeff))
        pairs.append((direction, image, work.inverse(work.dot(image, image))))
    trial = origin
    for _ in range(2):
        residual = work.apply(matrix, trial)
        for vector, mapped, reciprocal in pairs:
            coeff = op('mul', work.dot(residual, mapped), reciprocal)
            trial = op('sub', trial, work.scale(vector, coeff))
    correction = op('sub', origin, trial)
    dual = op('fill', residual, 0.)
    for vector, mapped, reciprocal in pairs:
        coeff = op('mul', work.dot(correction, vector), reciprocal)
        work.cx.issue('add', dual, dual, work.scale(mapped, coeff))
    return trial, dual


def _step(cx, matrix, low, high, target, locked, point, active, phase, done, budget, remaining):
    work = _Work(cx)
    op = work.op
    free = op('le', active, 0.)
    objective = work.scale(free, phase)
    origin = work.select(objective, target, point)
    trial, dual = _solve(work, matrix, free, origin)
    work.clear(trial, dual)
    clipped = work.clip(trial, low, high)
    outside = op('greater', op('abs', op('sub', trial, clipped)), work.tolerance(clipped))
    delta = op('sub', trial, point)
    fraction = work.own(emit_div(cx, op('sub', clipped, point), work.select(outside, delta, 1.)))
    fraction = work.select(outside, fraction, 2.)
    first = work.reduce(fraction, 'min_cols')
    hit = op('lt', first, 2.)
    ones = op('fill', point, 1.)
    block = work.first(op('mul', outside, op('eq', fraction, work.scale(ones, first))))
    moved = work.clip(op('add', point, work.scale(delta, op('min', first, op('fill', first, 1.)))), low, high)
    update = work.select(work.scale(op('le', block, 0.), hit), moved, clipped)
    live = op('mul', op('le', done, 0.), op('ge', remaining, 1.))
    cx.issue('copy_if', point, update, work.scale(ones, live))
    work.clear(block, hit, dual, ones, live)
    gradient = work.combine(matrix, work.apply(matrix, point))
    distance = op('add', op('sub', point, target), work.combine(matrix, dual))
    gradient = work.select(work.scale(ones, phase), distance, gradient)
    gain = work.select(op('eq', point, low), op('neg', gradient), gradient)
    eligible = work.scale(op('sub', active, locked), op('le', hit, 0.))
    score = work.select(op('mul', eligible, op('greater', gain, work.tolerance(point))), gain, 0.)
    best = op('neg', work.reduce(op('neg', score), 'min_cols'))
    release = work.first(op('mul', op('eq', score, work.scale(ones, best)), op('le', op('le', score, 0.), 0.)))
    finished = op('mul', live, op('le', op('add', hit, work.reduce(release)), 0.))
    switch = op('mul', finished, op('le', phase, 0.))
    next_active = op('sub', op('add', active, block), release)
    cx.issue('copy_if', active, work.select(work.scale(ones, switch), locked, next_active), work.scale(ones, live))
    cx.issue('copy', remaining, work.select(switch, budget, op('sub', remaining, live)))
    cx.issue('copy', done, op('max', done, op('mul', phase, finished)))
    cx.issue('copy', phase, op('max', phase, finished))
    work.clear()


def emit(cx, rounds):
    fields = cx.fields
    work = _Work(cx)
    op = work.op
    base, lower, upper, delta = (fields[name] for name in ('base_mass', 'lower', 'upper', 'mass_delta'))
    groups, size = fields['preserve_com'].shape[0], base.shape[1]
    members = work.tile(groups, size)
    for index in range(groups):
        _chol._binary(cx, 'member', members.rows(index, 1).ref(), fields['group'].ref(), index)
    valid = op('mul', op('ge', lower, 0.), op('le', op('greater', lower, upper), 0.))
    for value in (lower, upper, delta):
        valid = op('mul', valid, work.finite(value))
    zero = op('le', base, 0.)
    valid = op('mul', valid, op('le', op('mul', zero, lower), 0.))
    upper = work.select(zero, op('fill', upper, 0.), upper)
    low, high, target = (op('mul_rows', members, work.select(valid, value, 0.)) for value in
                         (op('sub', lower, base), op('sub', upper, base), delta))
    matrix = [members]
    first = work.first(members)
    for axis in range(3):
        position = work.tile(1, size)
        for index in range(size):
            cx.issue('copy', position.cols(index), fields['body_ipos'].rows(index, 1).cols(axis))
        values = op('mul_rows', members, position)
        offset = op('sub', values, work.scale(members, work.dot(first, values)))
        norm = op('neg', work.reduce(op('neg', op('abs', offset)), 'min_cols'))
        scale = work.select(fields['preserve_com'].cols(axis), work.inverse(norm), 0.)
        matrix.append(work.scale(offset, scale))
    locked = op('eq', low, high)
    point = work.clip(op('fill', target, 0.), low, high)
    active = op('copy', locked)
    phase = op('le', work.reduce(op('abs', point)), 0.)
    done = op('fill', phase, 0.)
    budget = op('offset', op('scale', work.reduce(members), 8.), 1.)
    remaining = op('copy', budget)
    work.clear(*matrix, valid, upper, low, high, target, locked, point, active, phase, done, budget, remaining)
    start = len(cx.ops)
    before = cx.instructions.copy()
    _step(cx, matrix, low, high, target, locked, point, active, phase, done, budget, remaining)
    end = len(cx.ops)
    for engine, count in before.items():
        cx.instructions[engine] += (rounds - 1) * (cx.instructions[engine] - count)
    ok = work.reduce(valid, 'min_cols')
    change = op('fill', base, 0.)
    feasible = op('mul', done, op('mul', op('le', work.reduce(low), 0.), op('ge', work.reduce(high), 0.)))
    for index in range(groups):
        cx.issue('mul', ok, ok, feasible.rows(index, 1))
        cx.issue('add', change, change, point.rows(index, 1))
    mass = work.clip(op('add', base, change), lower, upper)
    for limit in (upper, lower):
        mass = work.select(op('eq', change, op('sub', limit, base)), limit, mass)
    residual = work.apply(matrix, op('mul_rows', members, op('sub', mass, base)))
    magnitude = work.apply([op('abs', row) for row in matrix], op('mul_rows', members, op('add', mass, base)))
    failed = work.reduce(op('greater', op('abs', residual), work.tolerance(magnitude, 2 * _EPS)))
    for index in range(groups):
        cx.issue('mul', ok, ok, op('le', failed.rows(index, 1), 0.))
    one = op('fill', base, 1.)
    zero = op('le', base, 0.)
    ratio = work.own(emit_div(cx, work.select(zero, one, mass), work.select(zero, one, base)))
    tensor = fields['base_inertia']
    inertia = work.tile(*tensor.shape)
    for index in range(size):
        row = work.scale(tensor.rows(index, 1), ratio.cols(index))
        cx.issue('copy', inertia.rows(index, 1), row)
        cx.issue('mul', ok, ok, work.reduce(work.finite(row), 'min_cols'))
    selected = work.select(fields['selected'], op('fill', ok, 1.), 0.)
    commit = op('mul', ok, selected)
    cx.issue('fill', fields['bad'], fields['bad'], 0)
    cx.issue('copy_if', fields['bad'], fields['selected'], op('le', ok, 0.))
    for name, value in (('body_mass', mass), ('body_inertia', inertia)):
        mask = op('mul_rows', op('fill', value, 1.), work.scale(op('fill', value.rows(0, 1), 1.), commit))
        cx.issue('copy_if', fields[name], value, mask)
    work.clear()
    return start, end


def _execute(slots, ops):
    for name, dest, left, right in ops:
        if name == 'member':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        else:
            drive_smooth_allocation.execute_ops(slots, ((name, dest, left, right),))


def build(m, G=1):
    size, groups, width = m.nbody, m.ngroup, m.width
    cx = _conv.Context(G)
    shapes = dict.fromkeys((*BINDING.reads, 'bad'), (1, size))
    shapes.update(body_ipos=(size, 3), base_inertia=(size, width), body_inertia=(size, width),
                  preserve_com=(groups, 3), selected=(1, 1), bad=(1, 1))
    integers = ('group', 'preserve_com', 'selected', 'bad')
    for name, shape in shapes.items():
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    rounds = 2 * (8 * (size - groups + 1) + 1)
    start, end = emit(cx, rounds)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    setup, body, commit = tuple(cx.ops[:start]), tuple(cx.ops[start:end]), tuple(cx.ops[end:])
    layouts, types = tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(base_mass, body_ipos, base_inertia, group, mass_delta, lower, upper, preserve_com, selected,
               body_mass, body_inertia):
        args = (base_mass, body_ipos, base_inertia, group, mass_delta, lower, upper, preserve_com, selected,
                body_mass, body_inertia)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(layouts)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, setup)

        def iteration(index):
            _execute(slots, body)

        nl.fori_loop(0, rounds, iteration, unroll=False)
        _execute(slots, commit)
        results = []
        for slot in outputs:
            result = nl.ndarray(layouts[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, layouts[:count], dtypes)
