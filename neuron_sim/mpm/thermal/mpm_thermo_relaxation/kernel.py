"""Temperature-shifted Maxwell branches with particle-local clocks and node-owned forces."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.material.mpm_viscoelastic_history.kernel import (
    _equal,
    _finite,
    _HistoryKernel,
    _masked,
    _op,
    _product,
    _require,
    _scatter,
    execute_ops,
)
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class ThermoRelaxation(NamedTuple):
    shift_factor: np.ndarray
    reduced_dt: np.ndarray
    reduced_time: np.ndarray
    strain: np.ndarray
    internal_strain: np.ndarray
    second_piola: np.ndarray
    kirchhoff: np.ndarray
    dissipation: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


TABLES = ('lame_lambda', 'shear_modulus', 'branch_modulus', 'relaxation_time', 'temperature_knots', 'shift_factors')
BINDING = Binding('mpm_thermo_relaxation', (
    'deformation_gradient', 'internal_strain', 'reference_volume', 'material', *TABLES, 'temperature', 'dt',
    'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid', 'reduced_time',
), ThermoRelaxation._fields)
ParticleData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nmaterial: int
    nbranch: int
    nknot: int
    nslot: int
    nnode: int


def _lookup(cx, model, valid):
    tables = [cx.fields[name] for name in TABLES]
    selected = [cx.temp(model.nparticle, table.shape[1]) for table in tables]
    for tile in selected:
        cx.issue('fill', tile, tile, 0.)
    grouped = cx.binary('fill', valid, 0.)
    for index in range(model.nmaterial):
        match = _equal(cx, cx.fields['material'], index)
        cx.issue('add', grouped, grouped, match)
        for dst, table in zip(selected, tables, strict=True):
            _op(cx, 'choose', dst, table.rows(index, 1), match)
        cx.release(match)
    _require(cx, valid, grouped)
    return selected


def _curve(cx, valid, knots, factors, zero):
    temperature = cx.fields['temperature']
    for value in (temperature, knots, factors):
        _finite(cx, valid, value)
    shift = cx.binary('copy', factors.cols(0))
    _require(cx, valid, cx.binary('greater', shift, zero))
    for index in range(1, knots.shape[1]):
        left, right = knots.cols(index - 1), knots.cols(index)
        low, high = factors.cols(index - 1), factors.cols(index)
        _require(cx, valid, cx.binary('greater', high, zero))
        _require(cx, valid, cx.binary('greater', right, left))
        above = cx.binary('greater', temperature, left)
        below = cx.binary('greater', right, temperature)
        inside = cx.binary('mul', above, below)
        cx.issue('mul', inside, inside, valid)
        span = cx.binary('sub', right, left)
        offset = cx.binary('sub', temperature, left)
        numerator = cx.select(inside, offset, 0.)
        denominator = cx.select(inside, span, 1.)
        fraction = emit_div(cx, numerator, denominator)
        _math._release(cx, numerator, denominator, span, offset, above)
        blend = cx.binary('neg', fraction)
        cx.issue('offset', blend, blend, 1.)
        cx.issue('mul', blend, blend, low)
        cx.issue('mul', fraction, fraction, high)
        cx.issue('add', blend, blend, fraction)
        cx.issue('copy_if', shift, blend, inside)
        cx.issue('lt', below, below, 1.)
        cx.issue('copy_if', shift, high, below)
        _math._release(cx, fraction, inside, below, blend)
    _finite(cx, valid, shift)
    _require(cx, valid, cx.binary('greater', shift, zero))
    return shift


def _decay(cx, duration, period):
    exponent = emit_div(cx, duration, period)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    gain = cx.binary('neg', decay)
    cx.issue('offset', gain, gain, 1.)
    small = cx.binary('ge', exponent, -0.03125)
    series = cx.binary('fill', exponent, -1 / 24)
    for coefficient in (-1 / 6, -0.5, -1.):
        cx.issue('mul', series, series, exponent)
        cx.issue('offset', series, series, coefficient)
    cx.issue('mul', series, series, exponent)
    cx.issue('copy_if', gain, series, small)
    _math._release(cx, exponent, series, small)
    return decay, gain


def _branch(cx, valid, zero, duration, strain, stress, loss, modulus, time, old, updated):
    _finite(cx, valid, modulus)
    _require(cx, valid, cx.binary('ge', modulus, 0.))
    enabled = cx.binary('greater', modulus, zero)
    usable = cx.binary('greater', time, zero)
    _finite(cx, usable, time)
    _finite(cx, usable, old)
    _require(cx, valid, cx.select(enabled, usable, 1.))
    cx.release(usable)
    cx.issue('mul', enabled, enabled, valid)
    moving = cx.binary('greater', duration, zero)
    cx.issue('mul', moving, moving, enabled)
    step = cx.select(moving, duration, 0.)
    period = cx.select(moving, time, 1.)
    decay, gain = _decay(cx, step, period)
    _math._release(cx, step, period)
    previous = cx.temp(*old.shape)
    _masked(cx, previous, old, enabled)
    gap = cx.binary('sub', strain, previous)
    cx.issue('mul', gap, gap, gap)
    norm = cx.temp(*valid.shape)
    cx.issue('sum_cols', norm, gap)
    cx.release(gap)
    decrease = cx.binary('offset', decay, 1.)
    for factor in (gain, modulus, norm):
        cx.issue('mul', decrease, decrease, factor)
    contribution = cx.select(moving, decrease, 0.)
    cx.issue('add', loss, loss, contribution)
    _math._release(cx, norm, decrease, contribution)
    memory = _product(cx, previous, decay)
    increment = _product(cx, strain, gain)
    cx.issue('add', memory, memory, increment)
    cx.issue('copy', updated, old)
    _op(cx, 'choose', updated, memory, moving)
    _math._release(cx, previous, memory, increment, moving, decay, gain)
    delta = cx.binary('sub', strain, updated)
    twice = cx.binary('scale', modulus, 2.)
    viscous = _product(cx, delta, twice)
    cx.issue('add', viscous, viscous, stress)
    _op(cx, 'choose', stress, viscous, enabled)
    _math._release(cx, delta, twice, viscous, enabled)


def emit(cx, model, constants=()):
    fields = cx.fields
    valid, clock, old = (fields[name] for name in ('valid', 'reduced_time', 'internal_strain'))
    volume, step = fields['reference_volume'], fields['dt']
    cx.issue('copy', valid, fields['particle_valid'])
    lame, shear, moduli, times, knots, factors = _lookup(cx, model, valid)
    zero = cx.binary('fill', valid, 0.)
    for value in (lame, shear, step, clock):
        _finite(cx, valid, value)
        _require(cx, valid, cx.binary('ge', value, 0.))
    shift = _curve(cx, valid, knots, factors, zero)
    _math._release(cx, knots, factors)
    source = fields['deformation_gradient']
    _finite(cx, valid, source)
    gradient = cx.temp(*source.shape)
    _masked(cx, gradient, source, valid)
    cross = _math.emit_cross(cx, gradient.cols(3, 3), gradient.cols(6, 3))
    determinant = _math.emit_dot3(cx, gradient.cols(0, 3), cross)
    cx.release(cross)
    for value in (determinant, volume):
        _finite(cx, valid, value)
        _require(cx, valid, cx.binary('greater', value, zero))
    cx.release(determinant)
    divisor = cx.select(valid, shift, 1.)
    duration = emit_div(cx, step, divisor)
    cx.release(divisor)
    advanced = cx.binary('add', clock, duration)
    _finite(cx, valid, advanced)
    transpose = _math.emit_mat_t(cx, gradient)
    strain = _math.emit_mat_mat(cx, transpose, gradient)
    for axis in (0, 4, 8):
        cx.issue('offset', strain.cols(axis), strain.cols(axis), -1.)
    cx.issue('scale', strain, strain, 0.5)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('mul', trace, trace, lame)
    cx.issue('scale', shear, shear, 2.)
    stress = _product(cx, strain, shear)
    for axis in (0, 4, 8):
        cx.issue('add', stress.cols(axis), stress.cols(axis), trace)
    _math._release(cx, trace, lame, shear)
    history = cx.temp(*old.shape)
    loss = cx.binary('fill', valid, 0.)
    for index in range(model.nbranch):
        _branch(cx, valid, zero, duration, strain, stress, loss, moduli.cols(index), times.cols(index),
                old.cols(9 * index, 9), history.cols(9 * index, 9))
    _math._release(cx, moduli, times, zero)
    cx.issue('mul', loss, loss, volume)
    first = _math.emit_mat_mat(cx, gradient, stress)
    spatial = _math.emit_mat_mat(cx, first, transpose)
    _math._release(cx, gradient, first, transpose)
    for value in (loss, stress, spatial):
        _finite(cx, valid, value)
    cx.issue('copy_if', clock, advanced, valid)
    _op(cx, 'choose', old, history, valid)
    _math._release(cx, advanced, history)
    for name, value in (('shift_factor', shift), ('reduced_dt', duration), ('strain', strain),
                        ('second_piola', stress), ('kirchhoff', spatial), ('dissipation', loss)):
        _masked(cx, fields[name], value, valid)
        cx.release(value)
    _scatter(cx, model, valid)


def build(m, G=1):
    cx = _conv.Context(G)
    if min(m.nparticle, m.nmaterial, m.nbranch, m.nknot, m.nnode, m.nslot) < 1:
        raise ValueError('positive grid and material dimensions required')
    widths = dict(deformation_gradient=9, internal_strain=9 * m.nbranch, strain=9, second_piola=9, kirchhoff=9,
                  branch_modulus=m.nbranch, relaxation_time=m.nbranch, temperature_knots=m.nknot,
                  shift_factors=m.nknot, node_index=m.nslot, neighbor_valid=m.nslot, weight_gradient=3 * m.nslot,
                  slot_force=3 * m.nslot, grid_force=3)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = m.nmaterial if name in TABLES else m.nnode if name == 'grid_force' else m.nparticle
        dtype = nl.int32 if name in ('material', 'node_index', 'particle_valid', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, widths.get(name, 1), dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
               branch_modulus, relaxation_time, temperature_knots, shift_factors, temperature, dt, node_index,
               weight_gradient, particle_valid, neighbor_valid, reduced_time):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((deformation_gradient, internal_strain, reference_volume, material, lame_lambda,
                                        shear_modulus, branch_modulus, relaxation_time, temperature_knots,
                                        shift_factors, temperature, dt, node_index, weight_gradient, particle_valid,
                                        neighbor_valid, reduced_time)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _HistoryKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                          kernel, shapes[:count], inputs)


def prepare(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
            branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
            weight_gradient, particle_valid, neighbor_valid, nnode, *, reduced_time=0):
    """Pack raw tables and state; only dimensions enter the build."""
    if deformation_gradient.dtype != np.float32:
        raise TypeError('expected float32 deformation gradients')
    nenv, particles = material.shape
    old = np.asarray(internal_strain, np.float32)
    if old.ndim != 5 or old.shape != (*material.shape, old.shape[2], 3, 3):
        raise ValueError('expected (env, particle, branch, 3, 3) history')
    scalars = [np.array(value, np.float32, ndmin=1) for value in (lame_lambda, shear_modulus)]
    tables = [np.array(value, np.float32, ndmin=2) for value in
              (branch_modulus, relaxation_time, temperature_knots, shift_factors)]
    count = max(map(len, scalars + tables))
    if not count or not tables[2].shape[1] or tables[2].shape[1] != tables[3].shape[1]:
        raise ValueError('expected nonempty material tables and matching curve lengths')
    model = Grid(particles, count, old.shape[2], tables[2].shape[1], node_index.shape[2], nnode)
    widths = (model.nbranch, model.nbranch, model.nknot, model.nknot)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))[:, None]
    volume, temp, step, clock = (np.broadcast_to(np.asarray(value, np.float32), material.shape)
                                 for value in (reference_volume, temperature, step, reduced_time))
    data = ParticleData(nenv, np.float32, deformation_gradient, old, volume, material,
                        *(np.broadcast_to(value, (nenv, count)) for value in scalars),
                        *(np.broadcast_to(value, (nenv, count, width))
                          for value, width in zip(tables, widths, strict=True)),
                        temp, step, node_index, np.asarray(weight_gradient, np.float32), particle_valid, neighbor_valid,
                        clock, np.empty_like(temp), np.empty_like(temp), *(np.empty_like(deformation_gradient)
                        for _ in range(3)), np.empty_like(temp), np.empty(weight_gradient.shape, np.float32),
                        np.empty((nenv, nnode, 3), np.float32), np.empty(material.shape, bool))
    return model, data


def run(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    result = build(model).simulate(data)
    return ThermoRelaxation(*(getattr(result, name) for name in BINDING.writes))
