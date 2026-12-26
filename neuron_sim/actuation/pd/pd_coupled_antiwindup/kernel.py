"""Implicit feedback with a bounded, dynamically ranked transmission."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

_AXES = ('qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied')
_DRIVES = ('integral', 'ki', 'force_min', 'force_max', 'available', 'reset', 'weight')
BINDING = Binding('pd_coupled_antiwindup', ('inertia', *_AXES, 'timestep', 'backcalc', 'actuator_moment', *_DRIVES),
                  ('target', 'actuator_force', 'qfrc_actuator', 'unmet', 'qacc', 'delta_qvel', 'next_integral'))
Result = namedtuple('Result', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _rows(tile):
    return [tile.rows(index, 1) for index in range(tile.shape[0])]


def _seed(cx, value):
    return cx.binary('recip_exact', value)


class _Ops:
    """Column-vector algebra. Matrix arguments are lists of resident columns."""

    def __init__(self, cx, nv, nu):
        self.cx = cx
        self.eps = float(np.finfo(np.float32).eps * max(nv, nu))
        self.zero = cx.temp(1, 1)
        cx.issue('fill', self.zero, self.zero, 0.)

    def add(self, left, right):
        return self.cx.binary('add', left, right)

    def sub(self, left, right):
        return self.cx.binary('sub', left, right)

    def mul(self, left, right):
        return self.cx.binary('mul' if left.shape == right.shape else 'mul_rows', left, right)

    def gt(self, left, right):
        return self.cx.binary('greater', left, right)

    def invert(self, mask):
        return self.cx.binary('le', mask, 0.)

    def total(self, values):
        result = values[0]
        for value in values[1:]:
            result = self.add(result, value)
        return result

    def stack(self, values):
        result = self.cx.temp(len(values), 1)
        for dest, value in zip(_rows(result), values, strict=True):
            self.cx.issue('copy', dest, value)
        return result

    def dot(self, left, right):
        return self.total(_rows(self.mul(left, right)))

    def mv(self, columns, vector):
        return self.total([self.mul(col, value) for col, value in zip(columns, _rows(vector), strict=True)])

    def tmv(self, columns, vector):
        return self.stack([self.dot(col, vector) for col in columns])

    def reciprocal(self, value):
        return emit_recip(self.cx, value, seed=_seed, steps=0)

    def inverse_columns(self, columns):
        """Greville row updates of (columns.T)^+, including the dependent-row formula."""
        cx = self.cx
        cutoff = cx.binary('scale', self.total([self.dot(col, col) for col in columns]), self.eps**2)
        inverse = []
        for index, col in enumerate(columns):
            residual = col
            if inverse:
                coeff = self.tmv(inverse, col)
                residual = self.sub(col, self.mv(columns[:index], coeff))
                correction = self.tmv(inverse, residual)
                residual = self.sub(residual, self.mv(columns[:index], correction))
                coeff = self.add(coeff, correction)
                dependent = self.mv(inverse, coeff)
                denominator = cx.binary('offset', self.dot(coeff, coeff), 1.)
            else:
                dependent = cx.binary('fill', col, 0.)
                denominator = cx.binary('fill', self.zero, 1.)
            norm = self.dot(residual, residual)
            independent = self.gt(norm, cutoff)
            direction = cx.select(self.mul(cx.binary('fill', col, 1.), independent), residual, dependent)
            new = self.mul(direction, self.reciprocal(cx.select(independent, norm, denominator)))
            if inverse:
                inverse = [self.sub(old, self.mul(new, value))
                           for old, value in zip(inverse, _rows(coeff), strict=True)]
            inverse.append(new)
        return inverse

    def clip(self, value, lower, upper):
        value = self.cx.select(self.gt(lower, value), lower, value)
        return self.cx.select(self.gt(value, upper), upper, value)

    def winner(self, scores, *, minimum=False):
        """Strict comparisons retain the first admissible extremum."""
        best = self.cx.binary('fill', self.zero, 2.) if minimum else self.zero
        picks = []
        for score in _rows(scores):
            take = self.gt(best, score) if minimum else self.gt(score, best)
            best = self.cx.select(take, score, best)
            picks.append(take)
        keep = self.cx.binary('fill', best, 1.)
        for index in reversed(range(len(picks))):
            picks[index] = self.mul(picks[index], keep)
            keep = self.sub(keep, picks[index])
        return best, self.stack(picks)

    def tolerance(self, magnitude):
        return self.cx.binary('scale', self.cx.binary('offset', magnitude, 1.), self.eps)

    def allocate(self, columns, target, weight, lower, upper):
        """Move to the first blocking bound or release one improving constraint per round."""
        cx = self.cx
        force = self.clip(cx.binary('fill', lower, 0.), lower, upper)
        movable = self.gt(upper, lower)
        active = self.invert(movable)
        scale = emit_rsqrt(cx, weight)
        absolute = [cx.binary('abs', col) for col in columns]
        start = len(cx.ops)
        fixed = cx.select(active, force, 0.)
        rhs = self.sub(target, self.tmv(columns, fixed))
        free = cx.select(self.invert(active), scale, 0.)
        design = [self.mul(col, free) for col in columns]
        inverse = self.inverse_columns(design)
        scaled = self.mv(inverse, rhs)
        trial = self.add(fixed, self.mul(free, scaled))
        clipped = self.clip(trial, lower, upper)
        outside = self.gt(cx.binary('abs', self.sub(trial, clipped)), self.tolerance(cx.binary('abs', clipped)))
        change = self.sub(trial, force)
        fraction = self.mul(self.sub(clipped, force), self.reciprocal(cx.select(outside, change, 1.)))
        best, block = self.winner(cx.select(outside, fraction, 2.), minimum=True)
        hit = cx.binary('lt', best, 2.)
        step = cx.select(cx.binary('lt', best, 1.), best, 1.)
        moved = self.clip(self.add(force, self.mul(change, step)), lower, upper)
        updated = cx.select(self.mul(self.invert(block), hit), moved, clipped)
        residual = self.sub(rhs, self.tmv(design, scaled))
        sign = cx.binary('offset', cx.binary('scale', self.gt(updated, lower), -2.), 1.)
        gain = self.mul(sign, self.mv(columns, residual))
        size = self.tmv([cx.binary('abs', col) for col in design], cx.binary('abs', scaled))
        noise = self.tolerance(self.mv(absolute, self.add(cx.binary('abs', rhs), size)))
        dual = self.tmv(inverse, scaled)
        cost = self.mul(weight, updated)
        saving = self.mul(sign, self.sub(self.mv(columns, dual), cost))
        eligible = self.mul(self.mul(active, movable), self.invert(hit))
        improve = self.mul(eligible, self.gt(gain, noise))
        cheaper = self.mul(eligible, self.invert(self.gt(cx.binary('abs', gain), noise)))
        cheaper = self.mul(cheaper, self.gt(saving, self.tolerance(cx.binary('abs', cost))))
        cheaper = self.mul(cheaper, self.invert(self.total(_rows(improve))))
        _, release = self.winner(cx.select(improve, gain, cx.select(cheaper, saving, 0.)))
        next_active = self.sub(self.add(active, block), release)
        cx.issue('copy', force, updated)
        cx.issue('copy', active, next_active)
        body = tuple(cx.ops[start:])
        rounds = 4 * weight.shape[0] + 1
        cx.ops[start:] = [('allocate', rounds, body, None)]
        return force


def _solve(cx, mass, rhs, diagonal=None):
    matrix = cx.binary('copy', mass)
    if diagonal is not None:
        for index, value in enumerate(_rows(diagonal)):
            pivot = matrix.rows(index, 1).cols(index)
            cx.issue('add', pivot, pivot, value)
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (matrix, inverse, failed):
        cx.release(tile)
    return rhs


def emit(cx, model, constants):
    fields = cx.fields
    mass, dt = fields['inertia'], fields['timestep']
    pos, vel, goal, speed, kp, kd, applied = (fields[name] for name in _AXES)
    nv = mass.shape[0]
    nu = fields['ki'].shape[0] if 'ki' in fields else 0
    ops = _Ops(cx, nv, nu)
    add, sub, mul = ops.add, ops.sub, ops.mul
    feedback = add(mul(kp, sub(sub(goal, pos), mul(vel, dt))), mul(kd, sub(speed, vel)))
    if nu:
        history, ki, lower, upper, available, reset, weight = (fields[name] for name in _DRIVES)
        lower, upper = cx.select(available, lower, 0.), cx.select(available, upper, 0.)
        weight = cx.select(available, weight, 1.)
        ki = cx.select(available, ki, 0.)
        history = cx.select(ops.invert(reset), history, 0.)
        columns = [cx.select(available, fields['actuator_moment'].cols(axis), 0.) for axis in range(nv)]
        nonzero = ops.total([cx.binary('abs', col) for col in columns])
        enabled = mul(ops.invert(reset), ops.invert(cx.binary('le', ki, 0.)))
        active = mul(enabled, ops.invert(cx.binary('le', nonzero, 0.)))
        arms = [mul(col, active) for col in columns]
        feedback = add(feedback, ops.tmv(arms, cx.select(active, history, 0.)))
    diagonal = mul(add(kd, mul(kp, dt)), dt)
    target = sub(feedback, mul(diagonal, _solve(cx, mass, add(feedback, applied), diagonal)))
    if nu:
        force = ops.allocate(columns, target, weight, lower, upper)
        actual = ops.tmv(columns, force)
        cx.issue('copy', fields['actuator_force'], force)
    else:
        actual = cx.binary('fill', target, 0.)
    unmet = sub(target, actual)
    acc = _solve(cx, mass, add(actual, applied))
    delta = mul(acc, dt)
    if nu:
        error = sub(goal, add(pos, mul(add(vel, delta), dt)))
        drive = ops.tmv(arms, mul(ki, ops.mv(arms, error)))
        reachable = ops.total(_rows(cx.binary('abs', ops.mv(arms, unmet))))
        backcalc = cx.select(ops.gt(reachable, ops.zero), fields['backcalc'], 0.)
        rate = ops.mv(ops.inverse_columns(arms), sub(drive, mul(unmet, backcalc)))
        updated = cx.select(active, add(history, mul(rate, dt)), history)
        cx.issue('copy', fields['next_integral'], updated)
    for name, value in zip(('target', 'qfrc_actuator', 'unmet', 'qacc', 'delta_qvel'),
                           (target, actual, unmet, acc, delta), strict=True):
        cx.issue('copy', fields[name], value)


def _loop(slots, rounds, body):
    def iteration(index):
        _chol.execute_ops(slots, body)
    nl.fori_loop(0, rounds, iteration, unroll=False)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'allocate':
            _loop(slots, dest, left)
        else:
            _chol.execute_ops(slots, ((op, dest, left, right),))


def _shapes(nv, nu):
    return {'inertia': (nv, nv), 'actuator_moment': (nu, nv), 'timestep': (1, 1), 'backcalc': (1, 1),
            **dict.fromkeys((*_AXES, *BINDING.writes), (nv, 1)),
            **dict.fromkeys((*_DRIVES, 'actuator_force', 'next_integral'), (nu, 1))}


def build(m=None, G=1, *, nv=None, nu=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv, nu=m.nu))
    if not isinstance(nv, int) or not isinstance(nu, int) or nv < 1 or nu < 0:
        raise ValueError('Expected positive nv and nonnegative nu')
    cx = _conv.Context(G)
    sizes = _shapes(nv, nu)
    reads = tuple(name for name in BINDING.reads if sizes[name][0] and (nu or name != 'backcalc'))
    writes = tuple(name for name in BINDING.writes if sizes[name][0])
    for name in reads + writes:
        cx.fields[name] = cx.temp(*sizes[name], dtype=nl.int32 if name in ('available', 'reset') else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(reads) + len(writes)

    def run(inputs):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, backcalc,
               actuator_moment, integral, ki, force_min, force_max, available, reset, weight):
        return run((inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, backcalc,
                    actuator_moment, integral, ki, force_min, force_max, available, reset, weight))

    @nki.jit
    def empty(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep):
        return run((inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep))

    types = tuple(np.int32 if name in ('available', 'reset') else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if nu else empty, shapes[:len(reads)], types, reads, writes)


def bind(inertia, actuator_moment, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep,
         integral, ki, backcalc, *, force_min=-np.inf, force_max=np.inf, available=True,
         reset=False, weight=1, qfrc_applied=0):
    values = locals()
    nenv, nu, nv = np.shape(actuator_moment)
    if np.shape(inertia) != (nenv, nv, nv):
        raise ValueError('Incompatible inertia and transmission')
    sizes = _shapes(nv, nu)
    arrays = {}
    for name in BINDING.reads:
        value = np.asarray(values[name], bool if name in ('available', 'reset') else np.float32)
        if name in ('inertia', 'actuator_moment'):
            arrays[name] = value
        else:
            if name in ('timestep', 'backcalc', 'reset') and value.ndim == 1:
                value = value[:, None]
            arrays[name] = np.broadcast_to(value, (nenv, sizes[name][0]))
    for name in BINDING.writes:
        arrays[name] = np.empty((nenv, sizes[name][0]), np.float32)
    return _Data(nenv, np.float32, **arrays)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    _, nu, nv = data.actuator_moment.shape
    result = build(nv=nv, nu=nu).simulate(data)
    return Result(*(getattr(result, name) for name in BINDING.writes))
