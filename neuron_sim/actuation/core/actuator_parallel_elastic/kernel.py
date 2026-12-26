"""Batched parallel springs and limited motors on a shared implicit load."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('actuator_parallel_elastic',
                  ('inertia', 'actuator_moment', 'qvel', 'actuator_length', 'ctrl', 'stiffness', 'timestep',
                   'rest_length', 'preload', 'force_min', 'force_max', 'enabled', 'qfrc_applied'),
                  ('qvel', 'actuator_length', 'actuator_velocity', 'active_force', 'spring_force', 'actuator_force',
                   'qfrc_actuator', 'elastic_energy', 'active_power', 'spring_power', 'drive_work', 'regen_work',
                   'load_work'))
ParallelElasticResult = namedtuple('ParallelElasticResult', BINDING.writes)


def _mv(cx, matrix, vector, *, transpose=False):
    height, width = matrix.shape
    rows, count = (width, height) if transpose else (height, width)
    strides = (1, width) if transpose else (width, 1)
    products = cx.temp(rows, count)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, products, rows, count, count, 1),
                  _chol._pattern(cx, matrix, rows, count, *strides), _chol._pattern(cx, vector, rows, count, 0, 1))
    result = cx.temp(rows, 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _sum(cx, vector):
    result = cx.temp(1, 1)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, 1, 1, 1, 0),
                  _chol._pattern(cx, vector, 1, vector.shape[0], 0, 1), None)
    return result


def _minimum(cx, vector):
    count = vector.shape[0]
    packed = cx.temp(1, count)
    for channel in range(count):
        cx.issue('copy', packed.cols(channel), vector.rows(channel, 1))
    result = cx.temp(1, 1)
    cx.issue('min_cols', result, packed)
    cx.release(packed)
    return result


def _positive(cx, value):
    return cx.select(cx.binary('ge', value, 0.), value, 0.)


def _pivot(cx, taut, tension, trial):
    """Take a feasible blocking step, or admit all tied maximum violations."""
    op = cx.binary
    blocked = op('mul', taut, op('lt', trial, 0.))
    denominator = cx.select(blocked, op('sub', tension, trial), 1.)
    fraction = cx.select(blocked, emit_div(cx, tension, denominator), 2.)
    alpha = _minimum(cx, fraction)
    free = op('ge', alpha, 2.)
    step = cx.select(free, op('fill', alpha, 1.), alpha)
    updated = _positive(cx, op('add', tension, op('mul_rows', op('sub', trial, tension), step)))
    ones = op('fill', trial, 1.)
    above = op('greater', fraction, op('mul_rows', ones, alpha))
    keep = op('mul', taut, above)
    cx.issue('copy_if', keep, taut, op('mul_rows', ones, free))
    candidates = cx.select(taut, op('fill', trial, 0.), _positive(cx, trial))
    largest = op('neg', _minimum(cx, op('neg', candidates)))
    lower = op('greater', op('mul_rows', ones, largest), candidates)
    enter = op('mul_rows', op('sub', ones, lower), op('mul', free, op('greater', largest, op('fill', alpha, 0.))))
    done = op('mul', free, op('le', largest, 0.))
    pending = op('mul_rows', ones, op('le', done, 0.))
    cx.issue('copy_if', tension, op('mul', keep, updated), pending)
    cx.issue('copy_if', taut, op('add', keep, enter), pending)
    return done


def emit(cx, inputs):
    """Emit setup, one rolled pivot body and settlement on resident tiles."""
    (mass, moment, old, length, ctrl, stiffness, dt, rest, preload, lower, upper, enabled, external) = inputs
    channels, dofs = moment.shape
    op = cx.binary
    limited = cx.select(op('greater', lower, ctrl), lower, ctrl)
    cx.issue('copy_if', limited, upper, op('greater', limited, upper))
    active = cx.select(enabled, limited, 0.)
    applied = op('add', external, _mv(cx, moment, active, transpose=True))
    stretch = op('add', op('sub', length, rest), preload)
    free_stretch = op('add', stretch, op('mul_rows', _mv(cx, moment, old), dt))
    squared = op('mul', dt, dt)
    taut = op('fill', stiffness, 0.)
    tension = op('fill', stiffness, 0.)
    failed = op('fill', dt, 0.)
    start = len(cx.ops)
    gain = op('mul', taut, stiffness)
    weights = op('mul_rows', gain, squared)
    effective = cx.temp(dofs, dofs)
    for column in range(dofs):
        weighted = op('mul', weights, moment.cols(column))
        delta = _mv(cx, moment, weighted, transpose=True)
        cx.issue('add', effective.cols(column), mass.cols(column), delta)
        cx.release(weighted)
        cx.release(delta)
    inverse, bad = _chol.emit_factor(cx, effective)
    cx.issue('copy_if', failed, bad, bad)
    restoring = _mv(cx, moment, op('mul', gain, free_stretch), transpose=True)
    impulse = op('mul_rows', op('sub', applied, restoring), dt)
    _chol.emit_solve(cx, effective, inverse, impulse)
    velocity = op('add', old, impulse)
    speed = _mv(cx, moment, velocity)
    travel = op('mul_rows', speed, dt)
    end = op('add', stretch, travel)
    done = _pivot(cx, taut, tension, op('mul', stiffness, end))
    stop = len(cx.ops)
    extension = _positive(cx, end)
    spring = op('mul', op('neg', stiffness), extension)
    force = op('add', active, spring)
    energy = op('mul', op('scale', spring, -0.5), extension)
    motor_power = op('mul', active, speed)
    spring_power = op('mul', spring, speed)
    drive = op('mul', dt, _sum(cx, _positive(cx, motor_power)))
    regen = op('mul', dt, _sum(cx, _positive(cx, op('neg', motor_power))))
    work = op('mul', dt, _sum(cx, op('add', motor_power, spring_power)))
    outputs = (velocity, op('add', length, travel), speed, active, spring, force,
               _mv(cx, moment, force, transpose=True), energy, motor_power, spring_power,
               drive, regen, work, failed, done)
    return start, stop, 2 * (channels + 1) ** 2, outputs


def _iterate(slots, body, count):
    def iteration(index):
        _chol.execute_ops(slots, body)
    nl.fori_loop(0, count, iteration, unroll=False)


def build(m=None, G=1, *, nv=None, nu=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv, nu=m.nu))
    if type(nv) is not int or type(nu) is not int or min(nv, nu) < 1:
        raise ValueError('positive nv and nu required')
    cx = _conv.Context(G)
    sizes = dict(inertia=(nv, nv), actuator_moment=(nu, nv), qvel=(nv, 1), timestep=(1, 1), qfrc_applied=(nv, 1))
    inputs = tuple(cx.temp(*sizes.get(name, (nu, 1))) for name in BINDING.reads)
    start, stop, count, outputs = emit(cx, inputs)
    shapes = tuple(cx.shapes)
    setup, body, settle = tuple(cx.ops[:start]), tuple(cx.ops[start:stop]), tuple(cx.ops[stop:])
    writes = tuple(tile.slot for tile in outputs)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep, rest_length,
               preload, force_min, force_max, enabled, qfrc_applied):
        args = (inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep, rest_length,
                preload, force_min, force_max, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, setup)
        _iterate(slots, body, count)
        _chol.execute_ops(slots, settle)
        result = []
        for slot in writes:
            target = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[slot])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], output_names=(*BINDING.writes, 'failed', 'done'))


def _prepare(inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep, *,
             rest_length=0, preload=0, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    mass = np.asarray(inertia)
    if mass.dtype != np.float32 or mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('expected a symmetric float32 inertia batch')
    nenv, nv, _ = mass.shape
    moment = np.asarray(actuator_moment, np.float32)
    velocity = np.asarray(qvel, np.float32)
    if moment.ndim != 3 or moment.shape[::2] != (nenv, nv) or velocity.shape != (nenv, nv):
        raise ValueError('inconsistent transmission or velocity shape')
    shape = moment.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (nenv, 1))
    external = np.broadcast_to(np.asarray(qfrc_applied, np.float32), velocity.shape)
    length, control, gain, rest, offset, lower, upper = (
        np.broadcast_to(np.asarray(value, np.float32), shape)
        for value in (actuator_length, ctrl, stiffness, rest_length, preload, force_min, force_max)
    )
    mask = np.broadcast_to(enabled, shape)
    if mask.dtype != np.bool_ or not ((lower <= upper) & (lower < np.inf) & (upper > -np.inf)).all():
        raise ValueError('expected boolean enabled and ordered force limits')
    fields = mass, moment, velocity, length, control, gain, dt, rest, offset, lower, upper, mask, external
    if not all(np.isfinite(array).all() for array in (*fields[:9], external)) or (dt < 0).any() or (gain < 0).any():
        raise ValueError('expected finite inputs, nonnegative timestep and stiffness')
    return SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, fields, strict=True)))


def _collect(data, batches):
    chunks = [[] for name in BINDING.writes]
    for *values, failed, done in batches:
        if failed.any():
            raise ValueError('expected positive definite inertia')
        if not done.all():
            raise RuntimeError('parallel spring active set did not converge')
        for parts, value in zip(chunks, values, strict=True):
            parts.append(value.reshape(-1, value.shape[2]))
    arrays = [np.concatenate(parts)[:data.nenv] for parts in chunks]
    return ParallelElasticResult(*arrays[:-3], *(work[:, 0] for work in arrays[-3:]))


def step(inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep, *,
         rest_length=0, preload=0, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    """Simulate one float32 step. Only raw length and velocity carry to the next step."""
    data = _prepare(inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep,
                    rest_length=rest_length, preload=preload, force_min=force_min, force_max=force_max,
                    enabled=enabled, qfrc_applied=qfrc_applied)
    kernel = build(nv=data.qvel.shape[1], nu=data.ctrl.shape[1])
    return _collect(data, (kernel.simulate_batch(*args) for args in kernel.batches(data)))
