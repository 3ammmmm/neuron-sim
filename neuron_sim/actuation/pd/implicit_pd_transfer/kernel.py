"""Implicit transmission feedback with device-side primary/standby transfer."""

from collections import namedtuple
from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.pd.implicit_pd import _vector_seed
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'implicit_pd_transfer',
    ('inertia', 'actuator_moment', 'actuator_length', 'actuator_velocity', 'target_length', 'target_velocity',
     'kp', 'kd', 'timestep', 'available', 'derating', 'gain', 'act', 'active', 'previous_force', 'tau',
     'act_min', 'act_max', 'rate_down', 'rate_up', 'qfrc_applied'),
    ('active', 'initial_act', 'act', 'unlimited_force', 'actuator_force', 'qfrc_actuator', 'delta_qvel'),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
TransferResult = namedtuple('TransferResult', BINDING.writes)
_MASKS = ('available', 'active')


def _shapes(nu, nv):
    fields = dict.fromkeys(BINDING.reads + BINDING.writes, (nu, 1))
    for name in ('available', 'derating', 'gain', 'act', 'active', 'tau', 'act_min', 'act_max',
                 'rate_down', 'rate_up', 'initial_act'):
        fields[name] = (nu, 2)
    for name in ('qfrc_applied', 'qfrc_actuator', 'delta_qvel'):
        fields[name] = (nv, 1)
    fields.update(inertia=(nv, nv), actuator_moment=(nu, nv), timestep=(1, 1))
    return fields


def _fraction(cx, dt, tau):
    """Evaluate -expm1(-x) on x/32 then double five times without cancellation."""
    op = cx.binary
    direct = op('le', tau, 0.)
    inverse = emit_recip_or(cx, tau, op('le', direct, 0.), 0., seed=_vector_seed, steps=0)
    ratio = op('mul_rows', inverse, dt)
    argument = cx.select(op('ge', ratio, 18.), op('fill', tau, 18.), ratio)
    cx.issue('scale', argument, argument, -1 / 32)
    value = op('fill', tau, 1 / factorial(9))
    for degree in range(8, 0, -1):
        cx.issue('mul', value, value, argument)
        cx.issue('offset', value, value, 1 / factorial(degree))
    cx.issue('mul', value, value, argument)
    cx.issue('neg', value, value)
    other = cx.temp(*tau.shape)
    for _ in range(5):
        cx.issue('neg', other, value)
        cx.issue('offset', other, other, 2.)
        cx.issue('mul', value, value, other)
    return cx.select(direct, op('fill', tau, 1.), value)


def _matvec(cx, matrix, vector, transpose=False):
    rows, cols = matrix.shape
    strides = (cols, 1)
    if transpose:
        rows, cols = cols, rows
        strides = (1, rows)
    product = cx.temp(rows, cols)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, product, rows, cols, cols, 1),
                  _chol._pattern(cx, matrix, rows, cols, *strides), _chol._pattern(cx, vector, rows, cols, 0, 1))
    result = cx.temp(rows, 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _solve(cx, load, weights=None):
    fields = cx.fields
    matrix = cx.binary('copy', fields['inertia'])
    if weights is not None:
        moment = fields['actuator_moment']
        for column in range(moment.shape[1]):
            weighted = cx.binary('mul', weights, moment.cols(column))
            update = _matvec(cx, moment, weighted, transpose=True)
            cx.issue('add', matrix.cols(column), matrix.cols(column), update)
            cx.release(weighted)
            cx.release(update)
    rhs = cx.binary('add', load, fields['qfrc_applied'])
    cx.issue('mul_rows', rhs, rhs, fields['timestep'])
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(matrix)
    cx.release(inverse)
    cx.release(failed)
    return rhs


def emit(cx, model, constants):
    fields, op = cx.fields, cx.binary
    moment, dt = fields['actuator_moment'], fields['timestep']
    scale = op('mul', fields['gain'], fields['derating'])
    eligible = op('mul', fields['available'], op('greater', scale, op('fill', scale, 0.)))
    main, spare = eligible.cols(0), eligible.cols(1)
    cx.issue('mul', spare, spare, op('le', main, 0.))
    live = op('add', main, spare)

    def pick(tile):
        return cx.select(main, tile.cols(0), tile.cols(1))

    def clip(value, lower, upper):
        bounded = cx.select(op('greater', lower, value), lower, value)
        return cx.select(op('greater', bounded, upper), upper, bounded)

    def commit(dst, value):
        if dst != fields['act']:
            cx.issue('copy', dst, fields['act'])
        for drive in range(2):
            cx.issue('copy_if', dst.cols(drive), value, eligible.cols(drive))

    gain = cx.select(live, pick(scale), 0.)
    inverse = emit_recip_or(cx, gain, live, 0., seed=_vector_seed, steps=0)
    seed = op('mul', fields['previous_force'], inverse)
    lower, upper = pick(fields['act_min']), pick(fields['act_max'])
    start = clip(cx.select(pick(fields['active']), pick(fields['act']), seed), lower, upper)
    commit(fields['initial_act'], start)
    cx.issue('copy', fields['active'], eligible)
    fraction = _fraction(cx, dt, pick(fields['tau']))
    retained = op('mul', start, op('sub', op('fill', fraction, 1.), fraction))
    response = op('mul', gain, fraction)
    velocity = fields['actuator_velocity']
    error = op('sub', op('sub', fields['target_length'], fields['actuator_length']), op('mul_rows', velocity, dt))
    demand = op('add', op('mul', fields['kp'], error),
                op('mul', fields['kd'], op('sub', fields['target_velocity'], velocity)))
    slope = op('add', fields['kd'], op('mul_rows', fields['kp'], dt))
    free = op('add', op('mul', gain, retained), op('mul', response, demand))
    weights = op('mul', op('mul_rows', response, dt), slope)
    delta = _solve(cx, _matvec(cx, moment, free, transpose=True), weights)
    feedback = op('sub', demand, op('mul', slope, _matvec(cx, moment, delta)))
    raw = op('add', retained, op('mul', fraction, feedback))
    cx.issue('copy', fields['unlimited_force'], cx.select(live, op('mul', gain, raw), 0.))
    down = op('sub', start, op('mul_rows', pick(fields['rate_down']), dt))
    up = op('add', start, op('mul_rows', pick(fields['rate_up']), dt))
    actual = clip(clip(raw, down, up), lower, upper)
    commit(fields['act'], actual)
    cx.issue('copy', fields['actuator_force'], cx.select(live, op('mul', gain, actual), 0.))
    load = _matvec(cx, moment, fields['actuator_force'], transpose=True)
    cx.issue('copy', fields['qfrc_actuator'], load)
    cx.issue('copy', fields['delta_qvel'], _solve(cx, load))


def build(m=None, G=1, *, nu=1, nv=1) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    for name, shape in _shapes(nu, nv).items():
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
               kp, kd, timestep, available, derating, gain, act, active, previous_force, tau, act_min, act_max,
               rate_down, rate_up, qfrc_applied):
        inputs = (inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
                  kp, kd, timestep, available, derating, gain, act, active, previous_force, tau, act_min, act_max,
                  rate_down, rate_up, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index, slot in enumerate(outputs):
            out = nl.ndarray(shapes[slot], dtype=nl.int32 if index == 0 else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
         kp, kd, timestep, *, available, derating, gain, act, active, previous_force, tau,
         act_min=-np.inf, act_max=np.inf, rate_down=np.inf, rate_up=np.inf, qfrc_applied=0):
    """Broadcast validated standalone inputs; history fields are never derived here."""
    inputs = locals()
    nenv, nu, nv = np.shape(actuator_moment)
    if np.shape(inertia) != (nenv, nv, nv) or np.asarray(inertia).dtype != np.float32:
        raise ValueError('expected float32 inertia batch matching moment')
    arrays = {}
    for name, (rows, width) in _shapes(nu, nv).items():
        shape = (nenv, rows, width) if width != 1 or name in ('inertia', 'actuator_moment') else (nenv, rows)
        if name not in inputs:
            arrays[name] = np.empty(shape, np.float32)
            continue
        value = np.asarray(inputs[name], dtype=None if name in _MASKS else np.float32)
        if name in _MASKS and value.dtype != bool:
            raise TypeError('expected boolean masks')
        if name == 'timestep' and value.ndim == 1:
            value = value[:, None]
        arrays[name] = np.broadcast_to(value, shape)
    if (arrays['active'][..., 0] & arrays['active'][..., 1]).any():
        raise ValueError('at most one previous active drive')
    if not np.array_equal(arrays['inertia'], arrays['inertia'].swapaxes(1, 2)):
        raise ValueError('expected symmetric inertia')
    nonnegative = ('kp', 'kd', 'gain', 'derating', 'tau')
    if not all(np.isfinite(arrays[name]).all() for name in (*nonnegative, 'act', 'previous_force', 'timestep')):
        raise ValueError('expected finite feedback parameters and history')
    if (arrays['timestep'] <= 0).any() or any((arrays[name] < 0).any() for name in nonnegative):
        raise ValueError('expected positive timestep and nonnegative gains and tau')
    if (arrays['derating'] > 1).any() or not (arrays['act_min'] <= 0).all() or not all(
            (arrays[name] >= 0).all() for name in ('act_max', 'rate_down', 'rate_up')):
        raise ValueError('invalid derating, activation range or slew limits')
    return _Data(nenv, np.float32, **arrays)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    _, nu, nv = data.actuator_moment.shape
    result = build(nu=nu, nv=nv).simulate(data)
    return TransferResult(*(getattr(result, name) for name in BINDING.writes))
