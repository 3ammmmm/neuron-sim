"""Resident directional thermal split, StVK stress and node-owned MPM forces."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_aniso_expansion', (
    'deformation_gradient', 'temperature', 'reference_temperature', 'expansion_coefficient', 'reference_axes',
    'reference_volume', 'lame_lambda', 'shear_modulus', 'node_index', 'weight_gradient', 'particle_valid',
    'neighbor_valid'), ('thermal_gradient', 'elastic_gradient', 'piola', 'tau', 'slot_force', 'grid_force',
                        'valid', 'nonpositive_stretch', 'invalid_frame'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes)
AnisoExpansionResult = namedtuple('AnisoExpansionResult', BINDING.writes)
_INTEGER = {'node_index', 'particle_valid', 'neighbor_valid', *BINDING.writes[-3:]}
_DIAGONAL = (0, 4, 8)


def _reduce(cx, op, value):
    result = cx.temp(value.shape[0], 1)
    cx.issue(op, result, value)
    return result


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _require(cx, mask, condition):
    cx.issue('mul', mask, mask, condition)
    cx.release(condition)


def _positive(cx, valid, value):
    zero = cx.binary('fill', value, 0.)
    _require(cx, valid, _finite(cx, value))
    _require(cx, valid, cx.binary('greater', value, zero))
    cx.release(zero)


def _geometry(cx, valid, matrix, volume=None):
    area = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    ratio = _math.emit_dot3(cx, matrix.cols(0, 3), area)
    cx.release(area)
    _positive(cx, valid, ratio)
    if volume is not None:
        cx.issue('mul', ratio, ratio, volume)
        _positive(cx, valid, ratio)
    cx.release(ratio)


def _tensor(cx, axes, transpose, values):
    base = _reduce(cx, 'min_cols', values)
    weighted = cx.temp(*axes.shape)
    for axis in range(3):
        difference = cx.binary('sub', values.cols(axis), base)
        for col in range(3 * axis, 3 * axis + 3):
            cx.issue('mul', weighted.cols(col), axes.cols(col), difference)
        cx.release(difference)
    result = _math.emit_mat_mat(cx, transpose, weighted)
    for col in _DIAGONAL:
        cx.issue('add', result.cols(col), result.cols(col), base)
    _math._release(cx, base, weighted)
    return result


def _split(cx, valid):
    fields = cx.fields
    axes = fields['reference_axes']
    transpose = _math.emit_mat_t(cx, axes)
    metric = _math.emit_mat_mat(cx, axes, transpose)
    for col in _DIAGONAL:
        cx.issue('offset', metric.cols(col), metric.cols(col), -1.)
    magnitude = cx.binary('mask_bits', metric, 0x7fffffff)
    cx.issue('le', metric, magnitude, 2.**-19)
    frame = _reduce(cx, 'min_cols', metric)
    _require(cx, valid, frame)
    cx.issue('sub', fields['invalid_frame'], fields['particle_valid'], valid)
    _math._release(cx, magnitude, metric)

    delta = cx.binary('sub', fields['temperature'], fields['reference_temperature'])
    stretch = _math._scale(cx, delta, fields['expansion_coefficient'])
    cx.release(delta)
    cx.issue('offset', stretch, stretch, 1.)
    failed = cx.binary('le', stretch, 0.)
    count = _reduce(cx, 'sum_cols', failed)
    cx.issue('ge', count, count, 1.)
    cx.issue('mul', fields['nonpositive_stretch'], count, fields['particle_valid'])
    _require(cx, valid, cx.binary('lt', count, 1.))
    finite = _finite(cx, stretch)
    _require(cx, valid, _reduce(cx, 'min_cols', finite))
    _math._release(cx, failed, count, finite)
    for axis in range(3):
        safe = cx.select(valid, stretch.cols(axis), 1.)
        cx.issue('copy', stretch.cols(axis), safe)
        cx.release(safe)
    reciprocal = emit_recip(cx, stretch, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    thermal = _tensor(cx, axes, transpose, stretch)
    inverse = _tensor(cx, axes, transpose, reciprocal)
    _math._release(cx, transpose, stretch, reciprocal)
    residual = cx.binary('sub', fields['deformation_gradient'], thermal)
    elastic = _math.emit_mat_mat(cx, residual, inverse)
    cx.release(residual)
    for col in _DIAGONAL:
        cx.issue('offset', elastic.cols(col), elastic.cols(col), 1.)
    return thermal, elastic, inverse


def _stress(cx, valid, elastic, inverse):
    transpose = _math.emit_mat_t(cx, elastic)
    strain = _math.emit_mat_mat(cx, transpose, elastic)
    for col in _DIAGONAL:
        cx.issue('offset', strain.cols(col), strain.cols(col), -1.)
    cx.issue('scale', strain, strain, .5)
    pressure = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', pressure, pressure, strain.cols(8))
    lame = cx.select(valid, cx.fields['lame_lambda'], 0.)
    cx.issue('mul', pressure, pressure, lame)
    cx.release(lame)
    twice_mu = cx.select(valid, cx.fields['shear_modulus'], 0.)
    cx.issue('scale', twice_mu, twice_mu, 2.)
    second = _math._scale(cx, twice_mu, strain)
    for col in _DIAGONAL:
        cx.issue('add', second.cols(col), second.cols(col), pressure)
    _math._release(cx, strain, pressure, twice_mu)
    first = _math.emit_mat_mat(cx, elastic, second)
    cx.release(second)
    tau = _math.emit_mat_mat(cx, first, transpose)
    cx.release(transpose)
    inverse_t = _math.emit_mat_t(cx, inverse)
    piola = _math.emit_mat_mat(cx, first, inverse_t)
    _math._release(cx, first, inverse_t)
    return piola, tau


def _masked_write(cx, target, source, mask):
    cx.issue('fill', target, target, 0.)
    for col in range(source.shape[1]):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)
    cx.release(source)


def _scatter(cx, valid):
    fields = cx.fields
    indices, grid = fields['node_index'], fields['grid_force']
    components = [cx.temp(*indices.shape) for _ in range(3)]
    volume = cx.select(valid, fields['reference_volume'], 0.)
    cx.issue('neg', volume, volume)
    for slot in range(indices.shape[1]):
        gradient = fields['weight_gradient'].cols(3 * slot, 3)
        active = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        magnitude = cx.binary('mask_bits', gradient, 0x7fffffff)
        zeros = cx.binary('le', magnitude, 0.)
        all_zero = _reduce(cx, 'min_cols', zeros)
        _require(cx, active, cx.binary('lt', all_zero, 1.))
        _math._release(cx, magnitude, zeros, all_zero)
        direction = _math.emit_mat_vec(cx, fields['tau'], gradient)
        force = _math._scale(cx, volume, direction)
        cx.release(direction)
        target = fields['slot_force'].cols(3 * slot, 3)
        _masked_write(cx, target, force, active)
        cx.release(active)
        for axis, component in enumerate(components):
            cx.issue('copy', component.cols(slot), target.cols(axis))
    cx.release(volume)
    owner = cx.temp(*indices.shape)
    for node in range(grid.shape[0]):
        cx.ops.append(('owner', owner.ref(), indices.ref(), node))
        cx.instructions['Vector'] += 1
        for axis, component in enumerate(components):
            terms = cx.select(owner, component, 0.)
            cx.ops.append(('reduce', grid.rows(node, 1).cols(axis).ref(), terms.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(terms)
    _math._release(cx, owner, *components)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    valid = cx.binary('copy', fields['particle_valid'])
    thermal, elastic, inverse = _split(cx, valid)
    for name in ('lame_lambda', 'shear_modulus'):
        _require(cx, valid, _finite(cx, fields[name]))
    _geometry(cx, valid, fields['deformation_gradient'], fields['reference_volume'])
    _geometry(cx, valid, elastic)
    cx.issue('copy', fields['valid'], valid)
    piola, tau = _stress(cx, valid, elastic, inverse)
    cx.release(inverse)
    for name, value in zip(BINDING.writes[:4], (thermal, elastic, piola, tau), strict=True):
        _masked_write(cx, fields[name], value, valid)
    _scatter(cx, valid)
    cx.release(valid)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, operand = instruction
        if op == 'owner':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
        elif op == 'reduce':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nslot, nnode):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot, nnode)):
        raise ValueError('expected positive particle, slot and node counts')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot, nnode),
                       lambda: build(G=G, nparticle=nparticle, nslot=nslot, nnode=nnode))
    cx = _conv.Context(G)
    widths = (9, 1, 1, 3, 9, 1, 1, 1, nslot, 3 * nslot, 1, nslot, 9, 9, 9, 9, 3 * nslot, 3, 1, 1, 1)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        rows = nnode if name == 'grid_force' else nparticle
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count, total = len(BINDING.reads), len(widths)
    cx.instructions['DMA'] += total

    @nki.jit
    def kernel(deformation_gradient, temperature, reference_temperature, expansion_coefficient, reference_axes,
               reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid,
               neighbor_valid):
        inputs = (deformation_gradient, temperature, reference_temperature, expansion_coefficient, reference_axes,
                  reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid,
                  neighbor_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        outputs = []
        for index in range(count, total):
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], dtypes)


def pack(deformation_gradient, temperature, reference_temperature, expansion_coefficient, reference_axes,
         reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid, neighbor_valid,
         nnode):
    if deformation_gradient.dtype != np.float32:
        raise TypeError('expected float32 deformation gradients')
    shape = particle_valid.shape
    matrix = (*shape, 3, 3)

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*shape, *tail))

    return ParticleData(shape[0], np.float32, deformation_gradient, field(temperature), field(reference_temperature),
                        field(expansion_coefficient, 3), field(reference_axes, 3, 3), field(reference_volume),
                        field(lame_lambda), field(shear_modulus), node_index, weight_gradient, particle_valid,
                        neighbor_valid, *(np.empty(matrix, np.float32) for _ in range(4)),
                        np.empty(weight_gradient.shape, np.float32), np.empty((shape[0], nnode, 3), np.float32),
                        *(np.empty(shape, bool) for _ in range(3)))


def run(*args, **kwargs):
    data = pack(*args, **kwargs)
    _, nparticle, nslot = data.node_index.shape
    nnode = data.grid_force.shape[1]
    result = build(nparticle=nparticle, nslot=nslot, nnode=nnode).simulate(data)
    outside = (data.node_index < 0) | (data.node_index >= nnode)
    if (outside & result.valid[..., None] & data.neighbor_valid & (data.weight_gradient != 0).any(axis=-1)).any():
        raise IndexError('active node index outside grid')
    return AnisoExpansionResult(*(getattr(result, name) for name in BINDING.writes))
