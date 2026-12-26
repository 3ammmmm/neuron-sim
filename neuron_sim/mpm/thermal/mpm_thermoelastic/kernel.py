"""Runtime thermal split, StVK response and node-owned MPM force reduction."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core import mpm_particle_to_grid
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_thermoelastic',
    ('deformation_gradient', 'temperature', 'reference_temperature', 'expansion_coefficient', 'reference_volume',
     'lame_lambda', 'shear_modulus', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
    ('thermal_gradient', 'elastic_gradient', 'thermal_ratio', 'elastic_ratio', 'volume_ratio', 'volume',
     'piola', 'tau', 'slot_force', 'grid_force', 'valid'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes)
ThermoelasticResult = namedtuple('ThermoelasticResult', BINDING.writes)


def _det(cx, matrix):
    area = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    result = _math.emit_dot3(cx, matrix.cols(0, 3), area)
    cx.release(area)
    return result


def _require(cx, mask, value, positive=True):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.issue('mul', mask, mask, finite)
    cx.release(magnitude)
    cx.release(finite)
    if positive:
        zero = cx.binary('fill', value, 0.)
        above = cx.binary('greater', value, zero)
        cx.issue('mul', mask, mask, above)
        cx.release(above)
        cx.release(zero)


def _masked_copy(cx, target, source, mask):
    cx.issue('fill', target, target, 0.)
    for col in range(source.shape[1]):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)


def _stress(cx, valid, inverse):
    fields = cx.fields
    elastic = fields['elastic_gradient']
    transpose = _math.emit_mat_t(cx, elastic)
    strain = _math.emit_mat_mat(cx, transpose, elastic)
    for diag in (0, 4, 8):
        cx.issue('offset', strain.cols(diag), strain.cols(diag), -1.)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('scale', trace, trace, .5)
    lame = cx.select(valid, fields['lame_lambda'], 0.)
    shear = cx.select(valid, fields['shear_modulus'], 0.)
    cx.issue('mul', trace, trace, lame)
    cx.release(lame)
    for col in range(9):
        component = strain.cols(col)
        cx.issue('mul', component, component, shear)
        if col % 4 == 0:
            cx.issue('add', component, component, trace)
    cx.release(shear)
    cx.release(trace)
    first = _math.emit_mat_mat(cx, elastic, strain)
    cx.release(strain)
    tau = _math.emit_mat_mat(cx, first, transpose)
    cx.issue('copy', fields['tau'], tau)
    cx.release(tau)
    cx.release(transpose)
    for col in range(9):
        cx.issue('mul', fields['piola'].cols(col), first.cols(col), inverse)
    cx.release(first)


def _scatter(cx, valid):
    fields = cx.fields
    indices = fields['node_index']
    grid = fields['grid_force']
    components = [cx.temp(*indices.shape) for axis in range(3)]
    volume = cx.select(valid, fields['reference_volume'], 0.)
    cx.issue('neg', volume, volume)
    for slot in range(indices.shape[1]):
        active = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        gradient = cx.temp(indices.shape[0], 3)
        _masked_copy(cx, gradient, fields['weight_gradient'].cols(3 * slot, 3), active)
        cx.release(active)
        force = _math.emit_mat_vec(cx, fields['tau'], gradient)
        cx.release(gradient)
        for axis, component in enumerate(components):
            cx.issue('mul', component.cols(slot), force.cols(axis), volume)
            cx.issue('copy', fields['slot_force'].cols(3 * slot + axis), component.cols(slot))
        cx.release(force)
    cx.release(volume)
    for node in range(grid.shape[0]):
        match = cx.binary('ge', indices, node)
        upper = cx.binary('le', indices, node)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        for axis, component in enumerate(components):
            terms = cx.select(match, component, 0.)
            mpm_particle_to_grid._sum_particles(cx, grid.rows(node, 1).cols(axis), terms)
            cx.release(terms)
        cx.release(match)
    for component in components:
        cx.release(component)


def _reciprocal_seed(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    stretch = cx.binary('sub', fields['temperature'], fields['reference_temperature'])
    cx.issue('mul', stretch, stretch, fields['expansion_coefficient'])
    cx.issue('offset', stretch, stretch, 1.)
    thermal = cx.binary('mul', stretch, stretch)
    cx.issue('mul', thermal, thermal, stretch)
    total = _det(cx, fields['deformation_gradient'])
    volume = cx.binary('mul', total, fields['reference_volume'])
    valid = cx.binary('copy', fields['particle_valid'])
    for value in (thermal, total, volume):
        _require(cx, valid, value)
    for name in ('lame_lambda', 'shear_modulus'):
        _require(cx, valid, fields[name], positive=False)
    inverse = emit_recip_or(cx, stretch, valid, 0., seed=_reciprocal_seed, steps=0)
    elastic = cx.temp(*fields['deformation_gradient'].shape)
    _masked_copy(cx, elastic, fields['deformation_gradient'], valid)
    for col in range(9):
        cx.issue('mul', elastic.cols(col), elastic.cols(col), inverse)
    ratio = _det(cx, elastic)
    _require(cx, valid, ratio)
    cx.issue('copy', fields['valid'], valid)
    for name, source in (('thermal_ratio', thermal), ('volume_ratio', total), ('volume', volume),
                         ('elastic_ratio', ratio), ('elastic_gradient', elastic)):
        _masked_copy(cx, fields[name], source, valid)
        cx.release(source)
    target = fields['thermal_gradient']
    cx.issue('fill', target, target, 0.)
    for diag in (0, 4, 8):
        cx.issue('copy_if', target.cols(diag), stretch, valid)
    cx.release(stretch)
    _stress(cx, valid, inverse)
    cx.release(inverse)
    _scatter(cx, valid)
    cx.release(valid)


def build(m=None, G=1, *, nparticle, nneighbor, nnode):
    sizes = nparticle, nneighbor, nnode
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('positive particle, neighbor and node capacities required')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, nnode=nnode))
    cx = _conv.Context(G)
    widths = (9, 1, 1, 1, 1, 1, 1, nneighbor, 3 * nneighbor, 1, nneighbor,
              9, 9, 1, 1, 1, 1, 9, 9, 3 * nneighbor, 3, 1)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        integer = name in ('node_index', 'particle_valid', 'neighbor_valid', 'valid')
        cx.fields[name] = cx.temp(nnode if name == 'grid_force' else nparticle, width,
                                  nl.int32 if integer else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(cx.fields)

    @nki.jit
    def kernel(deformation_gradient, temperature, reference_temperature, expansion_coefficient, reference_volume,
               lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((deformation_gradient, temperature, reference_temperature, expansion_coefficient,
                                        reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient,
                                        particle_valid, neighbor_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        mpm_particle_to_grid.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs]
        for position, index in enumerate(outputs):
            nisa.dma_copy(dst=result[position], src=slots[index])
        return tuple(result)

    dtypes = (np.float32,) * 7 + (np.int32, np.float32, np.int32, np.int32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], dtypes)


def run(deformation_gradient, temperature, reference_temperature, expansion_coefficient, reference_volume,
        lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    """Simulate the thermoelastic step with float32 deformation and broadcast particle properties."""
    if deformation_gradient.dtype != np.float32 or particle_valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected float32 deformation and boolean masks')
    shape = particle_valid.shape
    nenv, count = shape
    if (deformation_gradient.shape != (*shape, 3, 3) or node_index.ndim != 3 or node_index.shape[:2] != shape
            or neighbor_valid.shape != node_index.shape or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent particle or neighbor shapes')
    program = build(nparticle=count, nneighbor=node_index.shape[2], nnode=nnode)
    scalars = (temperature, reference_temperature, expansion_coefficient, reference_volume, lame_lambda, shear_modulus)
    values = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in scalars]
    matrix = np.empty_like(deformation_gradient)
    scalar = np.empty(shape, np.float32)
    data = ParticleData(nenv, np.float32, deformation_gradient, *values, node_index, weight_gradient,
                        particle_valid, neighbor_valid, matrix, matrix, scalar, scalar, scalar, scalar, matrix, matrix,
                        np.empty(weight_gradient.shape, np.float32), np.empty((nenv, nnode, 3), np.float32),
                        np.empty_like(particle_valid))
    result = program.simulate(data)
    outside = (node_index < 0) | (node_index >= nnode)
    bad_slots = np.nonzero(outside & result.valid[..., None] & neighbor_valid)
    if np.nonzero(weight_gradient[bad_slots])[0].size:
        raise IndexError('active node index outside grid')
    return ThermoelasticResult(*(getattr(result, name) for name in BINDING.writes))
