"""Fixed-budget transmission sweeps on standalone float32 ports."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('tgs_transmission_limit',
                  ('actuator_length', 'actuator_moment', 'qvel', 'inv_mass', 'lower', 'upper', 'max_impulse'),
                  ('actuator_length', 'actuator_velocity', 'qvel', 'response', 'impulse', 'delta'))
TransmissionLimitTrace = namedtuple('TransmissionLimitTrace', BINDING.writes)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _clip(cx, value, low, high):
    below = cx.binary('greater', low, value)
    cx.issue('copy_if', value, low, below)
    cx.release(below)
    above = cx.binary('greater', value, high)
    cx.issue('copy_if', value, high, above)
    cx.release(above)


def _dot(cx, moment, velocity, dest):
    products = cx.binary('mul_rows' if moment.shape[0] > 1 else 'mul', moment, velocity)
    cx.issue('sum_cols', dest, products)
    cx.release(products)


def _sweep_row(cx, row, moment, velocity, direction, response, effective, minimum, maximum, neg_cap, cap,
               total, change):
    previous = total.rows(row, 1)
    free = cx.temp(1, 1)
    _dot(cx, moment.rows(row, 1), velocity, free)
    trial = cx.binary('mul', response.rows(row, 1), previous)
    cx.issue('sub', free, free, trial)
    cx.issue('copy', trial, free)
    _clip(cx, trial, minimum.rows(row, 1), maximum.rows(row, 1))
    cx.issue('sub', trial, trial, free)
    cx.release(free)
    cx.issue('mul', trial, trial, effective.rows(row, 1))
    _clip(cx, trial, neg_cap.rows(row, 1), cap.rows(row, 1))
    cx.issue('sub', change, trial, previous)
    cx.issue('copy', previous, trial)
    cx.release(trial)
    updated = _math.emit_scale_add(cx, velocity, change, direction.rows(row, 1))
    cx.release(velocity)
    return updated


def emit(cx, length, moment, qvel, inv_mass, lower, upper, cap, *, duration, substeps, iterations):
    """Borrow all input tiles; return six owned histories, flattening step/sweep in delta."""
    rows, nv = moment.shape
    lengths, speeds, impulses = (cx.temp(rows, substeps) for _ in range(3))
    velocities = cx.temp(nv, substeps)
    delta = cx.temp(rows, substeps * iterations)
    direction = cx.binary('mul_rows' if rows > 1 else 'mul', moment, inv_mass)
    products = cx.binary('mul', moment, direction)
    response = cx.temp(rows, 1)
    cx.issue('sum_cols', response, products)
    cx.release(products)
    zero = cx.binary('fill', response, 0.)
    active = cx.binary('greater', response, zero)
    cx.release(zero)
    effective = prim_recip.emit_recip_or(cx, response, active, 0., seed=_exact, steps=0)
    cx.release(active)
    neg_cap = cx.binary('neg', cap)
    interval = cx.binary('fill', length, duration)
    inverse = prim_recip.emit_recip(cx, interval, seed=_exact, steps=0)
    cx.release(interval)
    velocity = cx.binary('copy', qvel)
    for step in range(substeps):
        current = lengths.cols(step - 1) if step else length
        minimum = cx.binary('sub', lower, current)
        maximum = cx.binary('sub', upper, current)
        cx.issue('mul', minimum, minimum, inverse)
        cx.issue('mul', maximum, maximum, inverse)
        total = impulses.cols(step)
        cx.issue('fill', total, total, 0.)
        for sweep in range(iterations):
            changes = delta.cols(step * iterations + sweep)
            for row in range(rows):
                velocity = _sweep_row(cx, row, moment, velocity, direction, response, effective, minimum, maximum,
                                      neg_cap, cap, total, changes.rows(row, 1))
        cx.release(minimum)
        cx.release(maximum)
        for dof in range(nv):
            cx.issue('copy', velocities.rows(dof, 1).cols(step), velocity.cols(dof))
        _dot(cx, moment, velocity, speeds.cols(step))
        advance = cx.binary('scale', speeds.cols(step), duration)
        cx.issue('add', lengths.cols(step), current, advance)
        cx.release(advance)
    for tile in (direction, effective, neg_cap, inverse, velocity):
        cx.release(tile)
    return lengths, speeds, velocities, response, impulses, delta


def build(m=None, G=1, *, nrow=1, nv=1, timestep=1., substeps=1, iterations=1):
    for count in (nrow, nv, substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError('expected positive integer dimensions and budgets')
    if np.ndim(timestep):
        raise ValueError('expected scalar timestep')
    duration = float(np.float32(timestep) / np.float32(substeps))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected positive finite substep duration')
    if m is not None:
        return m.cache((__name__, G, nrow, nv, duration, substeps, iterations),
                       lambda: build(G=G, nrow=nrow, nv=nv, timestep=timestep,
                                     substeps=substeps, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(nrow, 1), cx.temp(nrow, nv), cx.temp(1, nv), cx.temp(1, nv),
              cx.temp(nrow, 1), cx.temp(nrow, 1), cx.temp(nrow, 1))
    trace = emit(cx, *inputs, duration=duration, substeps=substeps, iterations=iterations)
    outputs = tuple(tile.slot for tile in trace)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(actuator_length, actuator_moment, qvel, inv_mass, lower, upper, max_impulse):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        sources = (actuator_length, actuator_moment, qvel, inv_mass, lower, upper, max_impulse)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])


def tgs_transmission_limit(actuator_length, actuator_moment, qvel, inv_mass, lower, upper,
                           timestep, substeps, iterations, max_impulse=np.inf):
    """Simulate one frame, keeping all substeps inside each physical launch."""
    if any(value.dtype != np.float32 for value in (actuator_length, actuator_moment, qvel)):
        raise TypeError('expected float32 states and moments')
    nenv, rows = actuator_length.shape
    nv = qvel.shape[1]
    if qvel.shape != (nenv, nv) or actuator_moment.shape != (nenv, rows, nv):
        raise ValueError('incompatible length, moment and velocity shapes')
    kernel = build(nrow=max(rows, 1), nv=max(nv, 1), timestep=timestep, substeps=substeps, iterations=iterations)
    weights = np.broadcast_to(np.asarray(inv_mass, np.float32), qvel.shape)
    bounds = [np.broadcast_to(np.asarray(value, np.float32), actuator_length.shape)
              for value in (lower, upper, max_impulse)]
    if not (np.isfinite(weights).all() and (weights >= 0).all() and (bounds[0] <= bounds[1]).all()
            and (bounds[2] >= 0).all()):
        raise ValueError('invalid inverse masses, limits or caps')
    values = (actuator_length, actuator_moment, qvel, weights, *bounds)
    data = SimpleNamespace(nenv=nenv)
    for name, value in zip(kernel.reads, values, strict=True):
        if 0 in value.shape[1:]:
            value = np.pad(value, [(0, int(size == 0)) for size in value.shape])
        setattr(data, name, value)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    fields = []
    for index, width in enumerate((rows, rows, nv, rows, rows, rows)):
        tail = () if index == 3 else (substeps, iterations) if index == 5 else (substeps,)
        if batches:
            field = np.concatenate([batch[index] for batch in batches]).reshape(-1, max(width, 1), *tail)
            fields.append(field[:nenv, :width])
        else:
            fields.append(np.empty((0, width, *tail), np.float32))
    return TransmissionLimitTrace(*fields)
