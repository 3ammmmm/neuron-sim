"""Coupled electrical and thermal winding step on resident environment tiles."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


@dataclass(frozen=True)
class Spec:
    drives: int
    windings: int
    nv: int
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


BINDING = Binding('actuator_winding_heat', (
    'actuator_moment', 'qvel', 'current', 'temperature', 'voltage', 'base_resistance', 'inductance',
    'timestep', 'emf_constant', 'torque_constant', 'nominal_limit', 'reference_temperature',
    'temperature_coeff', 'capacity', 'ambient', 'conductance', 'coupling', 'onset', 'cutoff', 'enabled'),
    ('resistance', 'current_limit', 'current', 'copper_loss', 'temperature', 'actuator_force', 'torque',
     'qfrc_actuator', 'bad_env'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
WindingHeatResult = namedtuple('WindingHeatResult', BINDING.writes)


def bind(actuator_moment, qvel, current, temperature, voltage, resistance, inductance, timestep,
         emf_constant, torque_constant, current_limit, *, reference_temperature, temperature_coeff,
         capacity, ambient, conductance, coupling, onset, cutoff, enabled=True):
    """Broadcast runtime parameters without specializing the graph on their values."""
    shape = current.shape
    nenv, drives, width = shape
    nv = qvel.shape[-1]
    if any(value.dtype != np.float32 for value in (actuator_moment, qvel, current, temperature)):
        raise TypeError('expected float32 states, moment and velocity')
    if temperature.shape != shape or qvel.shape != (nenv, nv) or actuator_moment.shape != (*shape, nv):
        raise ValueError('inconsistent winding or velocity axes')
    if np.ndim(timestep) or not np.isfinite(timestep) or timestep < 0:
        raise ValueError('expected a finite nonnegative scalar timestep')

    def block(value):
        if np.shape(value)[-2:] != (width, width):
            raise ValueError('expected square winding blocks')
        return np.broadcast_to(np.asarray(value, np.float32), (*shape, width))

    def parameter(value):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    links = block(coupling)
    if (not np.isfinite(links).all() or (links < 0).any() or links.diagonal(axis1=-2, axis2=-1).any()
            or not np.array_equal(links, links.swapaxes(-1, -2))):
        raise ValueError('expected symmetric nonnegative coupling with zero diagonal')
    base, limit, reference, alpha, capacity, ambient, cooling, onset, cutoff = thermal = tuple(map(parameter, (
        resistance, current_limit, reference_temperature, temperature_coeff, capacity, ambient, conductance,
        onset, cutoff)))
    if (not all(np.isfinite(value).all() for value in (*thermal, temperature)) or (capacity <= 0).any()
            or (cooling < 0).any() or (base < 0).any() or (limit < 0).any() or (onset >= cutoff).any()):
        raise ValueError('invalid thermal parameters')
    data = _Data(nenv, np.float32, actuator_moment, qvel, current, temperature, parameter(voltage), base,
                 block(inductance), parameter(timestep), parameter(emf_constant), parameter(torque_constant),
                 limit, reference, alpha, capacity, ambient, cooling, links, onset, cutoff,
                 np.broadcast_to(np.asarray(enabled, bool), shape), *(np.empty(shape, np.float32) for _ in range(4)),
                 np.empty((nenv, drives), np.float32), np.empty_like(qvel), np.empty(nenv, bool))
    return Spec(drives, width, nv), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.is_finite)
        elif kind in ('min', 'max', 'ne'):
            operation = nl.minimum if kind == 'min' else (nl.maximum if kind == 'max' else nl.not_equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=operation, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, (instruction,))


def _op(cx, kind, left, right=None):
    result = cx.temp(*left.shape)
    cx.ops.append((kind, result.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
    return result


def _outer(cx, dest, column, row):
    height, width = dest.shape

    def access(tile, across, down):
        return _chol._pattern(cx, tile, height, width, cx.shapes[tile.slot][-1] if down else 0, int(across))

    _chol._binary(cx, 'broadcast_mul', access(dest, True, True), access(column, False, True),
                  access(row, True, False))


def _product(cx, left, right):
    result = cx.temp(left.shape[0], right.shape[1])
    scratch = cx.temp(*result.shape)
    for index in range(left.shape[1]):
        _outer(cx, scratch if index else result, left.cols(index), right.rows(index, 1))
        if index:
            cx.issue('add', result, result, scratch)
    cx.release(scratch)
    return result


def _reduce(cx, op, source):
    result = cx.temp(source.shape[0], 1)
    cx.issue(op, result, source)
    return result


def _inverse(cx, source):
    return emit_recip(cx, source, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _check_pivots(cx, matrix, flag):
    """Test L before masking or adding hR, without rounding a square root at a zero Schur pivot."""
    width = matrix.shape[0]
    for index in range(width):
        pivot = matrix.rows(index, 1).cols(index)
        valid = cx.binary('mul', _op(cx, 'finite', pivot), cx.binary('greater', pivot, cx.binary('fill', pivot, 0.)))
        flag(cx.binary('le', valid, 0.))
        tail = width - index - 1
        if tail:
            inverse = _inverse(cx, cx.select(valid, pivot, 1.))
            below = matrix.rows(index + 1, tail)
            multiplier = cx.binary('mul_rows', below.cols(index), inverse)
            update = cx.temp(tail, tail)
            _outer(cx, update, multiplier, matrix.rows(index, 1).cols(index + 1, tail))
            block = below.cols(index + 1, tail)
            cx.issue('sub', block, block, update)


def _advance(cx, start, loss, step, capacity, ambient, cooling, links):
    """Exponentiate the augmented generator for the increment, retaining exp(A)-I at each doubling."""
    width = start.shape[0]
    binary = cx.binary
    net = binary('sub', loss, binary('mul', cooling, binary('sub', start, ambient)))
    for index in range(width):
        delta = binary('sub', binary('mul_rows', binary('fill', start, 1.), start.rows(index, 1)), start)
        cx.issue('add', net, net, binary('mul', links.cols(index), delta))
    diagonal = binary('neg', binary('add', cooling, _reduce(cx, 'sum_cols', links)))
    generator = cx.temp(width, width + 1)
    cx.issue('copy', generator.cols(0, width), links)
    for index in range(width):
        cx.issue('copy', generator.rows(index, 1).cols(index), diagonal.rows(index, 1))
    cx.issue('copy', generator.cols(width), net)
    halvings = 10
    scale = binary('scale', binary('mul', step, emit_recip(cx, capacity)), 2.**-halvings)
    for index in range(width + 1):
        cx.issue('mul', generator.cols(index), generator.cols(index), scale)
    delta = generator
    for order in range(8, 1, -1):
        term = _product(cx, generator.cols(0, width), delta)
        if delta is not generator:
            cx.release(delta)
        cx.issue('scale', term, term, 1. / order)
        cx.issue('add', term, term, generator)
        delta = term
    for _ in range(halvings):
        square = _product(cx, delta.cols(0, width), delta)
        cx.issue('add', delta, delta, delta)
        cx.issue('add', delta, delta, square)
        cx.release(square)
    return binary('add', start, delta.cols(width))


def emit(cx, model, outputs):
    drives, width, nv = model.drives, model.windings, model.nv
    binary = cx.binary
    fields = cx.fields
    bad = outputs['bad_env']
    generalized = outputs['qfrc_actuator']
    cx.issue('fill', bad, bad, 0.)
    cx.issue('fill', generalized, generalized, 0.)

    def flag(mask):
        cx.issue('copy_if', bad, mask, mask)

    for drive in range(drives):
        live = set(range(len(cx.shapes))) - cx.free

        def part(tile, offset=drive * width):
            return tile.rows(offset, width)

        def read(name):
            return part(fields[name])

        def write(name, value):
            cx.issue('copy', part(outputs[name]), value)

        start, step = read('temperature'), read('timestep')
        enabled = binary('copy', read('enabled'))
        zero = binary('fill', start, 0.)
        one = binary('fill', start, 1.)
        change = binary('mul', read('temperature_coeff'), binary('sub', start, read('reference_temperature')))
        resistance = binary('mul', read('base_resistance'), binary('offset', change, 1.))
        span = binary('sub', read('cutoff'), read('onset'))
        inverse_span = _inverse(cx, span)
        fraction = binary('mul', binary('sub', read('cutoff'), start), inverse_span)
        fraction = _op(cx, 'min', one, _op(cx, 'max', zero, fraction))
        limit = cx.select(enabled, binary('mul', read('nominal_limit'), fraction), 0.)
        write('resistance', resistance)
        write('current_limit', limit)

        matrix = read('inductance')
        finite = _op(cx, 'finite', matrix)
        valid = _reduce(cx, 'min_cols', finite)
        checked = cx.select(finite, matrix, 0.)
        system = cx.temp(width, width)
        for index in range(width):
            flag(binary('le', valid.rows(index, 1), 0.))
            for other in range(index):
                flag(_op(cx, 'ne', checked.rows(index, 1).cols(other), checked.rows(other, 1).cols(index)))
            both = binary('mul_rows', enabled, enabled.rows(index, 1))
            cx.issue('copy', system.cols(index), cx.select(both, checked.cols(index), 0.))
        _check_pivots(cx, checked, flag)
        moment = read('actuator_moment')
        active = cx.temp(width, nv)
        _outer(cx, active, enabled, binary('fill', fields['qvel'], 1.))
        moment = cx.select(active, moment, 0.)
        velocity = _reduce(cx, 'sum_cols', binary('mul_rows', moment, fields['qvel']))
        drive_voltage = binary('sub', read('voltage'), binary('mul', read('emf_constant'), velocity))
        rhs = _product(cx, system, cx.select(enabled, read('current'), 0.))
        cx.issue('add', rhs, rhs, binary('mul', step, cx.select(enabled, drive_voltage, 0.)))
        diagonal = cx.select(enabled, binary('mul', step, resistance), 1.)
        for index in range(width):
            pivot = system.rows(index, 1).cols(index)
            cx.issue('add', pivot, pivot, diagonal.rows(index, 1))
        inverse, failed = _chol.emit_factor(cx, system)
        flag(failed)
        raw = _chol.emit_solve(cx, system, inverse, rhs)
        invalid = binary('le', _op(cx, 'finite', raw), 0.)
        for index in range(width):
            flag(invalid.rows(index, 1))
        raw = cx.select(binary('le', step, 0.), read('current'), raw)
        amps = cx.select(enabled, _op(cx, 'min', limit, _op(cx, 'max', binary('neg', limit), raw)), 0.)
        loss = binary('mul', resistance, binary('mul', amps, amps))
        force = binary('mul', amps, cx.select(enabled, read('torque_constant'), 0.))
        write('current', amps)
        write('copper_loss', loss)
        write('actuator_force', force)
        total = outputs['torque'].rows(drive, 1)
        cx.issue('fill', total, total, 0.)
        for index in range(width):
            value = force.rows(index, 1)
            cx.issue('add', total, total, value)
            contribution = cx.temp(1, nv)
            _outer(cx, contribution, value, moment.rows(index, 1))
            cx.issue('add', generalized, generalized, contribution)
        write('temperature', _advance(cx, start, loss, step, read('capacity'), read('ambient'),
                                      read('conductance'), read('coupling')))
        for slot in set(range(len(cx.shapes))) - cx.free - live:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))

    for name in BINDING.writes[:-1]:
        tile = outputs[name]
        mask = cx.temp(*tile.shape)
        _outer(cx, mask, binary('mul_rows', binary('fill', tile.cols(0), 1.), bad),
               binary('fill', tile.rows(0, 1), 1.))
        cx.issue('copy_if', tile, binary('fill', tile, 0.), mask)


def build(m: Spec, G=1):
    if min(m.drives, m.windings, m.nv) < 1:
        raise ValueError('expected positive drive, winding and velocity counts')
    cx = _conv.Context(G)
    count = m.drives * m.windings
    sizes = {'actuator_moment': (count, m.nv), 'qvel': (1, m.nv), 'inductance': (count, m.windings),
             'coupling': (count, m.windings), 'torque': (m.drives, 1), 'qfrc_actuator': (1, m.nv), 'bad_env': (1, 1)}
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), nl.int32 if name == 'enabled' else nl.float32)
    outputs = {name: cx.temp(*sizes.get(name, (count, 1))) for name in BINDING.writes}
    emit(cx, m, outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] = len(BINDING.reads) + len(indices)

    @nki.jit
    def kernel(actuator_moment, qvel, current, temperature, voltage, base_resistance, inductance, timestep,
               emf_constant, torque_constant, nominal_limit, reference_temperature, temperature_coeff,
               capacity, ambient, conductance, coupling, onset, cutoff, enabled):
        inputs = (actuator_moment, qvel, current, temperature, voltage, base_resistance, inductance, timestep,
                  emf_constant, torque_constant, nominal_limit, reference_temperature, temperature_coeff,
                  capacity, ambient, conductance, coupling, onset, cutoff, enabled)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in indices:
            dtype = nl.int32 if index == indices[-1] else nl.float32
            dest = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 19 + (np.int32,))


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return WindingHeatResult(*(getattr(result, name) for name in BINDING.writes))
