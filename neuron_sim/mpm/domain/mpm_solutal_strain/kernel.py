"""Dynamic material lookup, free swelling and elastic MPM response."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core import mpm_particle_to_grid
from neuron_sim.mpm.thermal.mpm_thermoelastic import kernel as mpm_thermoelastic
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_solutal_strain',
    ('deformation_gradient', 'concentration', 'reference_concentration', 'material', 'expansion_coefficient',
     'reference_volume', 'lame_lambda', 'shear_modulus', 'node_index', 'weight_gradient', 'particle_valid',
     'neighbor_valid', 'species_present'),
    ('free_gradient', 'elastic_gradient', 'free_ratio', 'elastic_ratio', 'volume_ratio', 'volume',
     'piola', 'tau', 'cauchy', 'energy', 'slot_force', 'grid_force', 'valid'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes)
SolutalStrainResult = namedtuple('SolutalStrainResult', BINDING.writes)


def _coupling(cx):
    fields = cx.fields
    table = fields['expansion_coefficient']
    material = fields['material']
    present = fields['species_present']
    current = cx.select(present, fields['concentration'], 0.)
    reference = cx.select(present, fields['reference_concentration'], 0.)
    enabled = cx.binary('ge', material, 0)
    for source, op, bound in ((material, 'lt', table.shape[1]), (current, 'ge', 0.), (current, 'le', 1.),
                              (reference, 'ge', 0.), (reference, 'le', 1.)):
        passed = cx.binary(op, source, bound)
        cx.issue('mul', enabled, enabled, passed)
        cx.release(passed)
    valid = cx.select(present, enabled, 1.)
    cx.issue('mul', valid, valid, fields['particle_valid'])
    cx.release(enabled)
    beta = cx.binary('fill', current, 0.)
    ones = cx.binary('fill', current, 1.)
    for index in range(table.shape[1]):
        match = cx.binary('ge', material, index)
        upper = cx.binary('le', material, index)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        cx.issue('mul', match, match, present)
        value = cx.binary('mul_rows', ones, table.cols(index))
        cx.issue('copy_if', beta, value, match)
        cx.release(value)
        cx.release(match)
    cx.release(ones)
    return current, reference, beta, valid


def _energy(cx):
    fields = cx.fields
    elastic = fields['elastic_gradient']
    transpose = _math.emit_mat_t(cx, elastic)
    strain = _math.emit_mat_mat(cx, transpose, elastic)
    cx.release(transpose)
    for diag in (0, 4, 8):
        cx.issue('offset', strain.cols(diag), strain.cols(diag), -1.)
    cx.issue('scale', strain, strain, .5)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('mul', trace, trace, trace)
    cx.issue('scale', trace, trace, .5)
    cx.issue('mul', strain, strain, strain)
    energy = fields['energy']
    cx.issue('sum_cols', energy, strain)
    cx.release(strain)
    for target, name in ((trace, 'lame_lambda'), (energy, 'shear_modulus')):
        modulus = cx.select(fields['valid'], fields[name], 0.)
        cx.issue('mul', target, target, modulus)
        cx.release(modulus)
    cx.issue('add', energy, energy, trace)
    cx.release(trace)
    volume = cx.select(fields['valid'], fields['reference_volume'], 0.)
    cx.issue('mul', energy, energy, volume)
    cx.release(volume)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    current, reference, beta, enabled = _coupling(cx)
    cx.fields = dict(fields, temperature=current, reference_temperature=reference, expansion_coefficient=beta,
                     particle_valid=enabled, thermal_gradient=fields['free_gradient'],
                     thermal_ratio=fields['free_ratio'])
    try:
        mpm_thermoelastic.emit(cx)
    finally:
        cx.fields = fields
    for tile in (current, reference, beta, enabled):
        cx.release(tile)
    inverse = emit_recip_or(cx, fields['volume_ratio'], fields['valid'], 0.,
                            seed=mpm_thermoelastic._reciprocal_seed, steps=0)
    for col in range(9):
        cx.issue('mul', fields['cauchy'].cols(col), fields['tau'].cols(col), inverse)
    cx.release(inverse)
    _energy(cx)


def build(m=None, G=1, *, nparticle, nneighbor, nnode, nmaterial):
    sizes = dict(nparticle=nparticle, nneighbor=nneighbor, nnode=nnode, nmaterial=nmaterial)
    if any(type(size) is not int or size < 1 for size in sizes.values()):
        raise ValueError('positive particle, neighbor, node and material capacities required')
    if m is not None:
        return m.cache((__name__, G, *sizes.values()), lambda: build(G=G, **sizes))
    cx = _conv.Context(G)
    widths = (9, 1, 1, 1, nmaterial, 1, 1, 1, nneighbor, 3 * nneighbor, 1, nneighbor, 1,
              9, 9, 1, 1, 1, 1, 9, 9, 9, 1, 3 * nneighbor, 3, 1)
    integers = ('material', 'node_index', 'particle_valid', 'neighbor_valid', 'species_present', 'valid')
    rows = {'expansion_coefficient': 1, 'grid_force': nnode}
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        cx.fields[name] = cx.temp(rows.get(name, nparticle), width, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(cx.fields)

    @nki.jit
    def kernel(deformation_gradient, concentration, reference_concentration, material, expansion_coefficient,
               reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid,
               neighbor_valid, species_present):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((deformation_gradient, concentration, reference_concentration, material,
                                        expansion_coefficient, reference_volume, lame_lambda, shear_modulus,
                                        node_index, weight_gradient, particle_valid, neighbor_valid, species_present)):
            nisa.dma_copy(dst=slots[index], src=source)
        mpm_particle_to_grid.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs]
        for position, index in enumerate(outputs):
            nisa.dma_copy(dst=result[position], src=slots[index])
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], dtypes)


def run(deformation_gradient, concentration, reference_concentration, material, expansion_coefficient,
        reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient, particle_valid,
        neighbor_valid, nnode, *, species_present=True):
    """Launch the float32 kernel with a shared one-dimensional material table."""
    if deformation_gradient.dtype != np.float32 or material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected float32 deformation and integer indices')
    if particle_valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected boolean masks')
    shape = particle_valid.shape
    nenv, count = shape
    table = np.asarray(expansion_coefficient, np.float32)
    if (table.ndim != 1 or material.shape != shape or deformation_gradient.shape != (*shape, 3, 3)
            or node_index.ndim != 3 or node_index.shape[:2] != shape or neighbor_valid.shape != node_index.shape
            or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent particle, table or neighbor shapes')
    if not table.size:
        table = np.array([np.nan], np.float32)
    if material.dtype.itemsize >= 4 and material.dtype != np.int32:
        packed = material.astype(np.int32)
        packed[packed != material] = -1
        material = packed
    program = build(nparticle=count, nneighbor=node_index.shape[2], nnode=nnode, nmaterial=table.size)

    def field(value, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), shape)

    matrix = np.empty_like(deformation_gradient)
    scalar = np.empty(shape, np.float32)
    data = ParticleData(nenv, np.float32, deformation_gradient, field(concentration), field(reference_concentration),
                        material, np.broadcast_to(table, (nenv, table.size)), field(reference_volume),
                        field(lame_lambda), field(shear_modulus), node_index, weight_gradient, particle_valid,
                        neighbor_valid, field(species_present, bool), matrix, matrix, scalar, scalar, scalar, scalar,
                        matrix, matrix, matrix, scalar, np.empty(weight_gradient.shape, np.float32),
                        np.empty((nenv, nnode, 3), np.float32), np.empty_like(particle_valid))
    result = program.simulate(data)
    outside = (node_index < 0) | (node_index >= nnode)
    if np.nonzero(weight_gradient[outside & result.valid[..., None] & neighbor_valid])[0].size:
        raise IndexError('active node index outside grid')
    return SolutalStrainResult(*(getattr(result, name) for name in BINDING.writes))
