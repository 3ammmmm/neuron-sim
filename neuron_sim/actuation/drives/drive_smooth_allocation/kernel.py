"""Resident active-set allocation. All coefficients, including J and dt, are runtime inputs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('drive_smooth_allocation',
                  ('target', 'actuator_moment', 'previous', 'dt', 'lower', 'upper', 'rise', 'fall', 'derate',
                   'available', 'weight', 'change_weight', 'tracking_weight'),
                  ('actuator_force', 'qfrc_actuator', 'unmet', 'history'))


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op in ('min', 'max', 'eq'):
            func = nl.minimum if op == 'min' else (nl.maximum if op == 'max' else nl.equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


class _Scratch:
    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def own(self, tile):
        self.tiles.append(tile)
        return tile

    def release(self, tile):
        self.tiles.remove(tile)
        self.cx.release(tile)

    def clear(self, *keep):
        for tile in self.tiles:
            if tile not in keep:
                self.cx.release(tile)
        self.tiles = list(keep)

    def op(self, name, left, right=None):
        if name in ('min', 'max', 'eq'):
            result = self.cx.temp(*left.shape)
            _chol._binary(self.cx, name, result.ref(), left.ref(), right.ref())
            return self.own(result)
        return self.own(self.cx.binary(name, left, right))

    def select(self, mask, yes, no):
        return self.own(self.cx.select(mask, yes, no))

    def clip(self, value, low, high):
        """np.clip, signed zeros included: a value equal to a bound takes the bound's bits, the upper one last.

        A tie of +0 and -0 is left to the engine by maximum and minimum: the chip returns -0 where the reference
        (np.clip) returns the bound, so the bounds are copied over every tie.
        """
        result = self.op('min', self.op('max', value, low), high)
        for bound in (low, high):
            self.cx.issue('copy_if', result, bound, self.op('eq', result, bound))
        return result

    def product(self, matrix, column, *, transpose=False):
        rows, cols = matrix.shape
        if transpose:
            rows, cols = cols, rows
        result = self.own(self.cx.temp(rows, cols))
        pitch = self.cx.shapes[matrix.slot][-1]
        stride = (1, pitch) if transpose else (pitch, 1)
        _chol._binary(self.cx, 'broadcast_mul', _chol._pattern(self.cx, result, rows, cols, cols, 1),
                      _chol._pattern(self.cx, matrix, rows, cols, *stride),
                      _chol._pattern(self.cx, column, rows, cols, 0, 1))
        return result

    def mv(self, matrix, column, *, transpose=False, out=None):
        product = self.product(matrix, column, transpose=transpose)
        if out is None:
            out = self.own(self.cx.temp(product.shape[0], 1))
        self.cx.issue('sum_cols', out, product)
        self.release(product)
        return out

    def winner(self, values, minimum=False):
        """Strict improvement keeps the lowest axis on ties; the sentinel never wins."""
        best = self.op('fill', values.rows(0, 1), 2. if minimum else 0.)
        chosen = self.own(self.cx.temp(*values.shape))
        for axis in range(values.shape[0]):
            candidate = values.rows(axis, 1)
            better = chosen.rows(axis, 1)
            left, right = (best, candidate) if minimum else (candidate, best)
            self.cx.issue('greater', better, left, right)
            self.cx.issue('copy_if', best, candidate, better)
            if axis:
                prefix = chosen.rows(0, axis)
                retain = self.cx.binary('le', better, 0.)
                self.cx.issue('mul_rows', prefix, prefix, retain)
                self.cx.release(retain)
        return best, chosen


def _step(cx, hessian, rhs, low, high, locked, active, force):
    work = _Scratch(cx)
    op = work.op
    free = op('le', active, 0.)
    fixed = op('mul', active, force)
    matrix = work.product(hessian, free)
    size = force.shape[0]
    block_view = _chol._pattern(cx, matrix, size, size, size, 1)
    _chol._binary(cx, 'broadcast_mul', block_view, block_view, _chol._pattern(cx, free, size, size, 1, 0))
    for axis in range(force.shape[0]):
        row = matrix.rows(axis, 1)
        diag = row.cols(axis)
        cx.issue('add', diag, diag, active.rows(axis, 1))
    trial = op('mul', free, op('sub', rhs, work.mv(hessian, fixed)))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, trial)
    cx.release(inverse)
    cx.release(failed)
    cx.issue('add', trial, trial, fixed)
    work.clear(trial)

    endpoint = work.clip(trial, low, high)
    delta = op('sub', trial, force)
    outside = op('le', op('eq', endpoint, trial), 0.)
    safe = work.select(outside, delta, 1.)
    fraction = work.own(emit_div(cx, op('sub', endpoint, force), safe))
    first, block = work.winner(work.select(outside, fraction, 2.), minimum=True)
    hit = op('lt', first, 2.)
    step = op('min', first, op('fill', first, 1.))
    moved = work.clip(op('add', force, op('mul_rows', delta, step)), low, high)
    partial = op('mul_rows', op('le', block, 0.), hit)
    cx.issue('copy', force, endpoint)
    cx.issue('copy_if', force, moved, partial)
    work.clear(block, hit)

    gradient = op('sub', work.mv(hessian, force), rhs)
    gain = work.select(op('eq', force, low), op('neg', gradient), gradient)
    eligible = op('mul_rows', op('sub', active, locked), op('le', hit, 0.))
    _, release = work.winner(op('mul', gain, eligible))
    cx.issue('add', active, active, block)
    cx.issue('sub', active, active, release)
    work.clear()


def emit(cx, rounds):
    """Emit setup, one repeatable body and commit. Return the loop boundaries."""
    fields = cx.fields
    force, actual, unmet, history = (fields[name] for name in BINDING.writes)
    target, available = fields['target'], fields['available']
    nu, nv = fields['actuator_moment'].shape
    work = _Scratch(cx)
    op = work.op
    moment = work.own(cx.temp(nu, nv))
    cx.issue('fill', moment, moment, 0.)
    for dof in range(nv):
        cx.issue('copy_if', moment.cols(dof), fields['actuator_moment'].cols(dof), available)
    previous, lower, upper, rise, fall, derate, change = (
        work.select(available, fields[name], 0.)
        for name in ('previous', 'lower', 'upper', 'rise', 'fall', 'derate', 'change_weight'))
    minimum, maximum = op('mul', lower, derate), op('mul', upper, derate)
    low = work.clip(op('sub', previous, op('mul_rows', fall, fields['dt'])), minimum, maximum)
    high = work.clip(op('add', previous, op('mul_rows', rise, fields['dt'])), minimum, maximum)
    cx.issue('copy', force, work.clip(previous, low, high))
    work.clear(moment, low, high, previous, change)
    start = end = len(cx.ops)
    if rounds:
        locked = op('eq', low, high)
        active = op('copy', locked)
        weighted = work.product(moment, fields['tracking_weight'])
        hessian = work.own(cx.temp(nu, nu))
        regularizer = op('add', work.select(available, fields['weight'], 1.), change)
        for axis in range(nu):
            row = op('mul_rows', weighted, moment.rows(axis, 1))
            cx.issue('sum_cols', hessian.cols(axis), row)
            diagonal = hessian.rows(axis, 1).cols(axis)
            cx.issue('add', diagonal, diagonal, regularizer.rows(axis, 1))
            work.release(row)
        rhs = op('add', work.mv(weighted, target), op('mul', change, previous))
        work.clear(moment, low, high, locked, active, hessian, rhs)
        start = len(cx.ops)
        before = cx.instructions.copy()
        _step(cx, hessian, rhs, low, high, locked, active, force)
        end = len(cx.ops)
        for engine, count in before.items():
            cx.instructions[engine] += (rounds - 1) * (cx.instructions[engine] - count)
    work.clear(moment)
    work.mv(moment, force, transpose=True, out=actual)
    cx.issue('sub', unmet, target, actual)
    cx.issue('copy', history, force)
    work.clear()
    return start, end


def _empty(group, nv):
    cx = _conv.Context(group)
    target, actual = cx.temp(nv, 1), cx.temp(nv, 1)
    shape = cx.shapes[target.slot]
    cx.issue('fill', actual, actual, 0.)
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += 3

    @nki.jit
    def kernel(target):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for index in range(2)]
        nisa.dma_copy(dst=slots[0], src=target)
        _conv.execute_ops(slots, ops)
        actual = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        unmet = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=actual, src=slots[1])
        nisa.dma_copy(dst=unmet, src=slots[0])
        return actual, unmet

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        (shape,), input_names=('target',), output_names=('qfrc_actuator', 'unmet'))


def build(m=None, G=1, *, nu=None, nv=None, rounds=None):
    if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 0):
        raise ValueError('expected a nonnegative integer round count')
    if m is not None:
        size = m.nout if nu is None else nu
        width = m.nv if nv is None else nv
        return m.cache((__name__, G, size, width, rounds), lambda: build(G=G, nu=size, nv=width, rounds=rounds))
    if type(nu) is not int or type(nv) is not int or nu < 0 or nv < 1:
        raise ValueError('expected nonnegative nu and positive nv')
    if not nu:
        return _empty(G, nv)
    rounds = 4 * nu + 1 if rounds is None else int(rounds)
    cx = _conv.Context(G)
    sizes = dict.fromkeys(BINDING.reads + BINDING.writes, (nu, 1))
    sizes.update(actuator_moment=(nu, nv), dt=(1, 1), target=(nv, 1), tracking_weight=(nv, 1),
                 qfrc_actuator=(nv, 1), unmet=(nv, 1))
    for name, shape in sizes.items():
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'available' else nl.float32)
    start, end = emit(cx, rounds)
    setup, body, commit = tuple(cx.ops[:start]), tuple(cx.ops[start:end]), tuple(cx.ops[end:])
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(target, actuator_moment, previous, dt, lower, upper, rise, fall, derate, available, weight,
               change_weight, tracking_weight):
        args = (target, actuator_moment, previous, dt, lower, upper, rise, fall, derate, available, weight,
                change_weight, tracking_weight)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, setup)

        def iteration(index):
            execute_ops(slots, body)

        if rounds:
            nl.fori_loop(0, rounds, iteration, unroll=False)
        execute_ops(slots, commit)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    dtypes = tuple(np.int32 if name == 'available' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:count], dtypes)
