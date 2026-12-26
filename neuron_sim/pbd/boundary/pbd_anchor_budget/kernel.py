"""Ordered moving point constraints with resident, shared energy accounts."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class AnchorBudget(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction_force: np.ndarray
    work: np.ndarray
    balance: np.ndarray


class Model(NamedTuple):
    particles: int
    rows: int
    drives: int


BINDING = Binding('pbd_anchor_budget',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass',
                   'previous_anchor', 'current_anchor', 'compliance', 'initial_balance', 'capacity', 'recovery',
                   'bindings', 'valid', 'constraint_valid', 'reset'), AnchorBudget._fields)


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _assign(cx, dst, src, mask):
    for axis in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(axis), src.cols(axis), mask)


def _matches(cx, indices, count):
    masks = []
    for index in range(count):
        lower = cx.binary('ge', indices, index)
        upper = cx.binary('lt', indices, index + 1)
        cx.issue('mul', lower, lower, upper)
        cx.release(upper)
        masks.append(lower)
    return masks


def _read(cx, src, masks):
    value = cx.binary('fill', src.rows(0, 1), 0.)
    for index, mask in enumerate(masks):
        _assign(cx, value, src.rows(index, 1), mask)
    return value


def _work(cx, force, travel):
    value = _math.emit_dot3(cx, force, travel)
    cx.issue('neg', value, value)
    return value


def _project(cx, row, nodes, drives, mass, square):
    fields = cx.fields
    point = _read(cx, fields['position'], nodes)
    weight = _read(cx, mass, nodes)
    available = _read(cx, fields['balance'], drives)
    capacity = _read(cx, fields['capacity'], drives)
    recovery = _read(cx, fields['recovery'], drives)
    zero = cx.binary('fill', weight, 0.)
    positive = cx.binary('greater', weight, zero)
    active = cx.select(fields['constraint_valid'].rows(row, 1), positive, 0.)
    _math._release(cx, positive, zero)
    response = cx.binary('mul', weight, square)
    cx.release(weight)
    divisor = cx.binary('add', response, fields['compliance'].rows(row, 1))
    safe = cx.select(active, divisor, 1.)
    cx.release(divisor)
    inverse = emit_recip(cx, safe, seed=_seed, steps=0)
    cx.release(safe)
    anchor = fields['current_anchor'].rows(row, 1)
    error = cx.binary('sub', point, anchor)
    travel = cx.binary('sub', anchor, fields['previous_anchor'].rows(row, 1))
    target = _math._scale(cx, inverse, error)
    _math._release(cx, inverse, error)
    requested = _work(cx, target, travel)
    limited = cx.binary('greater', requested, available)
    denominator = cx.select(limited, requested, 1.)
    fraction = emit_div(cx, available, denominator, seed=_seed, steps=0)
    scale = cx.select(limited, fraction, 1.)
    _math._release(cx, requested, denominator, fraction)
    committed = _math._scale(cx, scale, target)
    _math._release(cx, scale, target)
    actual = _work(cx, committed, travel)
    cx.release(travel)
    _assign(cx, fields['reaction_force'].rows(row, 1), committed, active)
    _assign(cx, fields['work'].rows(row, 1), actual, active)
    correction = _math._scale(cx, response, committed)
    cx.issue('sub', point, point, correction)
    _math._release(cx, correction, response, committed)
    negative = cx.binary('lt', actual, 0.)
    recovered = cx.binary('mul', actual, recovery)
    cx.issue('copy_if', actual, recovered, negative)
    _math._release(cx, negative, recovered, recovery)
    cx.issue('sub', available, available, actual)
    cx.release(actual)
    overflow = cx.binary('greater', available, capacity)
    cx.issue('copy_if', available, capacity, overflow)
    zero = cx.binary('fill', available, 0.)
    cx.issue('copy_if', available, zero, limited)
    _math._release(cx, zero, limited, overflow, capacity)
    for dest, value, masks in ((fields['position'], point, nodes), (fields['balance'], available, drives)):
        for index, mask in enumerate(masks):
            write = cx.binary('mul', mask, active)
            _assign(cx, dest.rows(index, 1), value, write)
            cx.release(write)
    _math._release(cx, point, available, active)


def emit(cx, model, constants):
    fields = cx.fields
    step = fields['timestep']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    original = fields['initial_position']
    predicted, position, velocity = (fields[name] for name in AnchorBudget._fields[:3])
    cx.issue('mul_rows', velocity, fields['acceleration'], step)
    cx.issue('add', velocity, fields['initial_velocity'], velocity)
    cx.issue('mul_rows', velocity, velocity, step)
    cx.issue('add', velocity, original, velocity)
    cx.issue('fill', predicted, predicted, 0.)
    _assign(cx, predicted, original, fields['valid'])
    _assign(cx, predicted, velocity, dynamic)
    cx.issue('copy', position, predicted)
    cx.issue('copy', fields['balance'], fields['initial_balance'])
    cx.issue('copy_if', fields['balance'], fields['capacity'], fields['reset'])
    for name in ('reaction_force', 'work'):
        cx.issue('fill', fields[name], fields[name], 0.)
    nodes = _matches(cx, fields['bindings'].cols(0), model.particles)
    drives = _matches(cx, fields['bindings'].cols(1), model.drives)
    square = cx.binary('mul', step.cols(0), step.cols(0))
    for row in range(model.rows):
        _project(cx, row, [mask.rows(row, 1) for mask in nodes], [mask.rows(row, 1) for mask in drives], mass, square)
    _math._release(cx, *nodes, *drives, square, mass)
    displacement = cx.binary('sub', position, original)
    inverse = emit_recip(cx, step, seed=_seed, steps=0)
    cx.issue('mul_rows', displacement, displacement, inverse)
    cx.issue('fill', velocity, velocity, 0.)
    _assign(cx, velocity, displacement, dynamic)
    _math._release(cx, displacement, inverse, dynamic)


def build(m, G=1):
    cx = conv.Context(G)
    particles, rows, drives = m
    inputs = ((1, 3),) + ((particles, 3),) * 3 + ((particles, 1), (rows, 3), (rows, 3), (rows, 1))
    inputs += ((drives, 1),) * 3 + ((rows, 2), (particles, 1), (rows, 1), (drives, 1))
    outputs = ((particles, 3),) * 3 + ((rows, 3), (rows, 1), (drives, 1))
    types = (np.float32,) * 11 + (np.int32,) * 4
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        integer = name in ('bindings', 'valid', 'constraint_valid', 'reset')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def anchor_kernel(step, position, velocity, acceleration, inv_mass, previous, current, compliance,
                      balance, capacity, recovery, bindings, valid, constraint_valid, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((step, position, velocity, acceleration, inv_mass, previous, current, compliance,
                                       balance, capacity, recovery, bindings, valid, constraint_valid, reset)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in results:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       anchor_kernel, shapes[:len(inputs)], types)


def prepare(timestep, position, velocity, acceleration, inv_mass, bindings, previous_anchor, current_anchor,
            compliance, valid, constraint_valid, balance, capacity, recovery, *, reset=None):
    """Pack raw inputs; binding values, reset and activation remain launch data."""
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape):
        raise ValueError('expected matching particle fields')
    envs, particles = valid.shape
    if (balance.ndim != 2 or balance.shape[0] != envs or capacity.shape != balance.shape
            or recovery.shape != balance.shape):
        raise ValueError('expected matching (E,D) accounts')
    if reset is None:
        reset = np.zeros(balance.shape, bool)
    if reset.shape != balance.shape or any(mask.dtype != np.bool_ for mask in (reset, valid, constraint_valid)):
        raise ValueError('expected boolean validity and account reset masks')
    if bindings.ndim != 2 or bindings.shape[1] != 2 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, drive) pairs')
    rows, drives = len(bindings), balance.shape[1]
    if (bindings < 0).any() or (bindings[:, 0] >= particles).any() or (bindings[:, 1] >= drives).any():
        raise ValueError('binding index out of range')
    if (compliance.shape != (envs, rows) or constraint_valid.shape != compliance.shape
            or previous_anchor.shape != (envs, rows, 3) or current_anchor.shape != previous_anchor.shape):
        raise ValueError('expected matching anchor fields')
    arrays = (position, velocity, acceleration, inv_mass, previous_anchor, current_anchor, compliance,
              balance, capacity, recovery)
    if any(array.dtype != np.float32 for array in arrays):
        raise TypeError('kernel simulation requires float32 arrays')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse masses')
    if (not np.isfinite(capacity).all() or (capacity < 0).any() or not ((recovery >= 0) & (recovery <= 1)).all()
            or not ((balance[~reset] >= 0) & (balance[~reset] <= capacity[~reset])).all()):
        raise ValueError('invalid account values')
    invalid = (~np.isfinite(previous_anchor).all(axis=2) | ~np.isfinite(current_anchor).all(axis=2)
               | ~np.isfinite(compliance) | (compliance < 0))
    env, row = np.nonzero(invalid & constraint_valid)
    node = bindings[row, 0]
    if (valid[env, node] & (inv_mass[env, node] > 0)).any():
        raise ValueError('invalid anchor or compliance on moving particle')
    if not rows:
        bindings = np.zeros((1, 2), np.int32)
        previous_anchor = current_anchor = np.zeros((envs, 1, 3), np.float32)
        compliance = np.zeros((envs, 1), np.float32)
        constraint_valid = np.zeros((envs, 1), bool)
        if not particles:
            position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
            inv_mass = np.zeros((envs, 1), np.float32)
            valid = np.zeros((envs, 1), bool)
        if not drives:
            balance = capacity = recovery = np.zeros((envs, 1), np.float32)
            reset = np.zeros((envs, 1), bool)
    model = Model(max(1, particles), max(1, rows), max(1, drives))
    packed = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(step, (envs, 3)), initial_position=position,
                             initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                             previous_anchor=previous_anchor, current_anchor=current_anchor, compliance=compliance,
                             initial_balance=balance, capacity=capacity, recovery=recovery, reset=reset,
                             bindings=np.broadcast_to(bindings, (envs, *bindings.shape)), valid=valid,
                             constraint_valid=constraint_valid)
    return model, packed


def pbd_anchor_budget(timestep, position, velocity, acceleration, inv_mass, bindings, previous_anchor, current_anchor,
                      compliance, valid, constraint_valid, balance, capacity, recovery, *, reset=None) -> AnchorBudget:
    model, packed = prepare(timestep, position, velocity, acceleration, inv_mass, bindings, previous_anchor,
                            current_anchor, compliance, valid, constraint_valid, balance, capacity, recovery,
                            reset=reset)
    shapes = (position.shape,) * 3 + (current_anchor.shape, compliance.shape, balance.shape)
    if not packed.nenv:
        return AnchorBudget(*(np.empty(shape, np.float32) for shape in shapes))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(packed)]
    return AnchorBudget(*(np.concatenate(parts)[:packed.nenv, 0, :shape[1]].reshape(shape)
                          for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)))
