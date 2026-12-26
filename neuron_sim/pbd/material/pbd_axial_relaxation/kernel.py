"""Resident sequential Maxwell projection with one end-of-step material commit."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class AxialRelaxationStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history: np.ndarray
    branch_force: np.ndarray
    tension: np.ndarray
    stored_energy: np.ndarray
    dissipation: np.ndarray


class Model(NamedTuple):
    particles: int
    endpoints: tuple
    branches: int
    iterations: int


BINDING = Binding('pbd_axial_relaxation',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass', 'rest_length',
                   'equilibrium_stiffness', 'branch_stiffness', 'relaxation_time', 'initial_history', 'valid',
                   'constraint_valid'), AxialRelaxationStep._fields)


def _masked(cx, tile, mask, fallback=0.):
    result = cx.binary('fill', tile, fallback)
    for col in range(tile.shape[1]):
        cx.issue('copy_if', result.cols(col), tile.cols(col), mask)
    return result


def _predict(cx):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    target = fields['predicted_position']
    trial = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', trial, fields['initial_velocity'], trial)
    cx.issue('mul_rows', trial, trial, fields['timestep'])
    cx.issue('add', trial, fields['original_position'], trial)
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['original_position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), trial.cols(axis), dynamic)
    cx.issue('copy', fields['position'], target)
    cx.release(trial)
    return mass, dynamic


def _coefficients(cx, active, step):
    fields = cx.fields
    tau = _masked(cx, fields['relaxation_time'], active, 1.)
    duration = cx.binary('fill', tau, 1.)
    for col in range(tau.shape[1]):
        cx.issue('mul_rows', duration.cols(col), duration.cols(col), step)
    ratio = emit_div(cx, duration, tau)
    cx.release(duration)
    cx.release(tau)
    argument = cx.binary('neg', ratio)
    decay = emit_exp(cx, argument)
    cx.release(argument)
    fraction = cx.binary('fill', ratio, 1.)
    cx.issue('sub', fraction, fraction, decay)
    small = cx.binary('lt', ratio, .125)
    reduced = cx.select(small, ratio, 0.)
    cx.release(ratio)
    series = cx.binary('fill', reduced, -1 / 720)
    for coefficient in (1 / 120, -1 / 24, 1 / 6, -.5, 1.):
        cx.issue('mul', series, series, reduced)
        cx.issue('offset', series, series, coefficient)
    cx.issue('mul', series, series, reduced)
    cx.issue('copy_if', fraction, series, small)
    cx.issue('neg', series, series)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    for tile in (series, small, reduced):
        cx.release(tile)
    stiffness = _masked(cx, fields['branch_stiffness'], active)
    effective = cx.binary('mul', stiffness, decay)
    return stiffness, effective, decay, fraction


def _trial(cx, extension, history, effective, equilibrium, force):
    trial = cx.temp(*history.shape)
    for col in range(history.shape[1]):
        cx.issue('sub', trial.cols(col), extension, history.cols(col))
    cx.issue('mul', force, effective, trial)
    total = cx.temp(*extension.shape)
    cx.issue('sum_cols', total, force)
    spring = cx.binary('mul', equilibrium, extension)
    cx.issue('add', total, spring, total)
    cx.release(spring)
    return trial, total


def _project(cx, model, mass, dynamic, equilibrium, effective, history, rest, step_sq):
    fields = cx.fields
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    if not model.iterations:
        return
    position = fields['position']
    left, right = zip(*model.endpoints, strict=True)
    weight = conv.gather_static(cx, mass, left)
    other = conv.gather_static(cx, mass, right)
    cx.issue('add', weight, weight, other)
    cx.release(other)
    tangent = cx.temp(*weight.shape)
    cx.issue('sum_cols', tangent, effective)
    cx.issue('add', tangent, equilibrium, tangent)
    zero = cx.binary('fill', tangent, 0.)
    movable = cx.binary('greater', weight, zero)
    elastic = cx.binary('greater', tangent, zero)
    cx.issue('mul', movable, movable, elastic)
    cx.release(elastic)
    cx.issue('mul_rows', tangent, tangent, step_sq)
    cx.issue('mul', tangent, tangent, weight)
    cx.release(weight)
    cx.issue('offset', tangent, tangent, 1.)
    inverse = emit_recip(cx, tangent)
    cx.release(tangent)
    force = cx.temp(1, model.branches)
    for _ in range(model.iterations):
        for edge, pair in enumerate(model.endpoints):
            delta = cx.binary('sub', position.rows(pair[0], 1), position.rows(pair[1], 1))
            length = _normalize(cx, delta)
            solve = cx.binary('greater', length, zero.rows(edge, 1))
            cx.issue('mul', solve, solve, movable.rows(edge, 1))
            cx.issue('sub', length, length, rest.rows(edge, 1))
            trial, change = _trial(cx, length, history.rows(edge, 1), effective.rows(edge, 1),
                                   equilibrium.rows(edge, 1), force)
            cx.release(trial)
            cx.release(length)
            current = multiplier.rows(edge, 1)
            cx.issue('mul', change, change, step_sq)
            cx.issue('add', change, change, current)
            cx.issue('neg', change, change)
            cx.issue('mul', change, change, inverse.rows(edge, 1))
            increment = cx.select(solve, change, 0.)
            cx.release(change)
            cx.issue('add', current, current, increment)
            for axis in range(3):
                cx.issue('mul', delta.cols(axis), delta.cols(axis), increment)
            cx.release(increment)
            for node, operation in zip(pair, ('add', 'sub'), strict=True):
                update = cx.binary('mul', solve, dynamic.rows(node, 1))
                for axis in range(3):
                    coord = position.rows(node, 1).cols(axis)
                    move = cx.binary('mul', delta.cols(axis), mass.rows(node, 1))
                    cx.issue(operation, move, coord, move)
                    cx.issue('copy_if', coord, move, update)
                    cx.release(move)
                cx.release(update)
            cx.release(solve)
            cx.release(delta)
    for tile in (force, inverse, movable, zero):
        cx.release(tile)


def emit(cx, model, constants):
    fields = cx.fields
    mass, dynamic = _predict(cx)
    left, right = zip(*model.endpoints, strict=True)
    ones = cx.binary('fill', mass, 1.)
    valid = cx.select(fields['valid'], ones, 0.)
    cx.release(ones)
    first = conv.gather_static(cx, valid, left)
    second = conv.gather_static(cx, valid, right)
    cx.release(valid)
    cx.issue('mul', first, first, second)
    enabled = cx.select(fields['constraint_valid'], first, 0.)
    cx.release(first)
    cx.release(second)
    step = fields['timestep'].cols(0)
    step_sq = cx.binary('mul', step, step)
    rest = cx.select(enabled, fields['rest_length'], 0.)
    equilibrium = cx.select(enabled, fields['equilibrium_stiffness'], 0.)
    history = _masked(cx, fields['initial_history'], enabled)
    stiffness, effective, decay, fraction = _coefficients(cx, enabled, step)
    _project(cx, model, mass, dynamic, equilibrium, effective, history, rest, step_sq)
    for tile in (mass, dynamic, step_sq):
        cx.release(tile)
    delta = conv.gather_static(cx, fields['position'], left)
    other = conv.gather_static(cx, fields['position'], right)
    cx.issue('sub', delta, delta, other)
    cx.release(other)
    length = _normalize(cx, delta)
    cx.release(delta)
    extension = cx.select(enabled, length, 0.)
    cx.release(length)
    cx.issue('sub', extension, extension, rest)
    cx.release(rest)
    trial, total = _trial(cx, extension, history, effective, equilibrium, fields['branch_force'])
    cx.issue('copy', fields['tension'], total)
    cx.release(total)
    cx.release(effective)
    updated = fields['history']
    cx.issue('copy', updated, fields['initial_history'])
    increment = cx.binary('mul', fraction, trial)
    cx.issue('add', increment, history, increment)
    for col in range(model.branches):
        cx.issue('copy_if', updated.cols(col), increment.cols(col), enabled)
    for tile in (increment, enabled, history):
        cx.release(tile)
    cx.issue('mul', trial, trial, trial)
    cx.issue('scale', stiffness, stiffness, .5)
    cx.issue('mul', trial, trial, stiffness)
    cx.release(stiffness)
    remaining = cx.binary('offset', decay, 1.)
    cx.issue('mul', fraction, fraction, remaining)
    cx.release(remaining)
    cx.issue('mul', fraction, fraction, trial)
    cx.issue('sum_cols', fields['dissipation'], fraction)
    cx.release(fraction)
    cx.issue('mul', decay, decay, decay)
    cx.issue('mul', trial, trial, decay)
    cx.release(decay)
    energy = fields['stored_energy']
    cx.issue('sum_cols', energy, trial)
    cx.release(trial)
    cx.issue('mul', extension, extension, extension)
    cx.issue('scale', equilibrium, equilibrium, .5)
    cx.issue('mul', extension, extension, equilibrium)
    cx.issue('add', energy, energy, extension)
    cx.release(extension)
    cx.release(equilibrium)
    cx.fields = dict(fields, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, model.particles, ())
    cx.fields = fields


def build(m, G=1):
    cx = conv.Context(G)
    edges = len(m.endpoints)
    for name in (*BINDING.reads, *BINDING.writes):
        if name == 'timestep':
            shape = (1, 3)
        elif name in ('original_position', 'initial_velocity', 'acceleration', *BINDING.writes[:3]):
            shape = (m.particles, 3)
        elif name in ('inv_mass', 'valid'):
            shape = (m.particles, 1)
        elif name in ('branch_stiffness', 'relaxation_time', 'initial_history', 'history', 'branch_force'):
            shape = (edges, m.branches)
        else:
            shape = (edges, 1)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'constraint_valid') else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def axial_kernel(step, position, velocity, acceleration, mass, rest, equilibrium, stiffness, tau, history,
                     valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((step, position, velocity, acceleration, mass, rest, equilibrium, stiffness,
                                       tau, history, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       axial_kernel, shapes[:inputs], (np.float32,) * 10 + (np.int32,) * 2)


def prepare(timestep, position, velocity, acceleration, inv_mass, rest_length, equilibrium_stiffness,
            branch_stiffness, relaxation_time, history, endpoints, valid, constraint_valid, iterations):
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[-1] != 3 or not position.shape == velocity.shape == acceleration.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if not valid.shape == inv_mass.shape == position.shape[:2]:
        raise ValueError('expected (E,P) mass and validity')
    nenv, particles = valid.shape
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if (endpoints < 0).any() or (endpoints >= particles).any():
        raise ValueError('particle index out of range')
    edges = len(endpoints)
    if not rest_length.shape == equilibrium_stiffness.shape == constraint_valid.shape == (nenv, edges):
        raise ValueError('expected (E,C) edge fields')
    if (history.ndim != 3 or history.shape[:2] != (nenv, edges)
            or not history.shape == branch_stiffness.shape == relaxation_time.shape):
        raise ValueError('expected (E,C,B) branch fields')
    material = rest_length, equilibrium_stiffness, branch_stiffness, relaxation_time, history
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, *material)):
        raise TypeError('kernel requires float32 arrays')
    if valid.dtype != bool or constraint_valid.dtype != bool:
        raise TypeError('expected boolean validity')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse masses')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    if (any(not np.isfinite(array[active]).all() for array in material)
            or any((array[active] < 0).any() for array in material[:3]) or (relaxation_time[active] <= 0).any()):
        raise ValueError('invalid active material')
    branches = history.shape[-1]
    model = Model(max(1, particles), tuple(map(tuple, endpoints.tolist())) or ((0, 0),),
                  max(1, branches), int(iterations))

    def pad(array, fill=0):
        if 0 not in array.shape[1:]:
            return array
        return np.full((nenv, *(max(1, size) for size in array.shape[1:])), fill, array.dtype)

    packed = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), original_position=pad(position),
                             initial_velocity=pad(velocity), acceleration=pad(acceleration), inv_mass=pad(inv_mass),
                             rest_length=pad(rest_length), equilibrium_stiffness=pad(equilibrium_stiffness),
                             branch_stiffness=pad(branch_stiffness), relaxation_time=pad(relaxation_time, 1),
                             initial_history=pad(history), valid=pad(valid), constraint_valid=pad(constraint_valid))
    return model, packed


def unpack(batches, position, history):
    nenv, edges, branches = history.shape
    arrays = []
    for index, parts in enumerate(zip(*batches, strict=True)):
        tile = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
        if index < 3:
            arrays.append(tile[:, :position.shape[1]])
        elif index in (4, 5):
            arrays.append(tile[:, :edges, :branches])
        else:
            arrays.append(tile[:, :edges, 0])
    return AxialRelaxationStep(*arrays)


def pbd_axial_relaxation(timestep, position, velocity, acceleration, inv_mass, rest_length, equilibrium_stiffness,
                         branch_stiffness, relaxation_time, history, endpoints, valid, constraint_valid, iterations):
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, rest_length, equilibrium_stiffness,
                          branch_stiffness, relaxation_time, history, endpoints, valid, constraint_valid, iterations)
    if not data.nenv:
        return AxialRelaxationStep(*(np.empty_like(field) for field in (
            position, position, velocity, rest_length, history, history, rest_length, rest_length, rest_length)))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return unpack(batches, position, history)
