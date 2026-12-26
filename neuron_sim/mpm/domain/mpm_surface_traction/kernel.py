"""Oriented surface loads and environment-local MPM scatter on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.domain.mpm_spatial_load.kernel import _issue, _positive, execute_ops
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('mpm_surface_traction', (
    'position', 'reference_area', 'deformation_gradient', 'pressure', 'traction', 'material',
    'particle_valid', 'node_index', 'weight', 'neighbor_valid',
), (
    'area_vector', 'pressure_force', 'tangent_force', 'particle_force', 'particle_torque',
    'grid_force', 'grid_torque', 'material_load', 'material_deposit', 'total_load', 'total_deposit',
))
_INTEGER = {'material', 'particle_valid', 'node_index', 'neighbor_valid'}


def _masked(cx, source, mask):
    result = cx.binary('fill', source, 0.)
    _issue(cx, 'choose', result, source, mask)
    return result


def _area(cx):
    fields = cx.fields
    valid = _positive(cx, fields['weight'])
    cx.issue('mul', valid, valid, fields['neighbor_valid'])
    _issue(cx, 'product', valid, valid, fields['particle_valid'])
    weights = cx.select(valid, fields['weight'], 0.)
    supported = cx.temp(valid.shape[0], 1)
    cx.issue('sum_cols', supported, valid)
    cx.release(valid)
    gradient = _masked(cx, fields['deformation_gradient'], supported)
    reference = _masked(cx, fields['reference_area'], supported)
    cx.release(supported)
    rows = [gradient.cols(3 * axis, 3) for axis in range(3)]
    area = fields['area_vector']
    for axis in range(3):
        cofactor = _math.emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3])
        component = _math.emit_dot3(cx, cofactor, reference)
        cx.issue('copy', area.cols(axis), component)
        cx.release(component)
        cx.release(cofactor)
    cx.release(reference)
    cx.release(gradient)
    return weights


def _normal(cx, area):
    magnitude = cx.binary('abs', area)
    cx.issue('neg', magnitude, magnitude)
    minimum = cx.temp(area.shape[0], 1)
    cx.issue('min_cols', minimum, magnitude)
    cx.release(magnitude)
    small = cx.binary('ge', minimum, -(2.**-45))
    large = cx.binary('lt', minimum, -(2.**60))
    cx.release(minimum)
    scaled = cx.temp(*area.shape)
    factors = []
    for exponent in (90, -90):
        factor = cx.binary('fill', small, 1.)
        for mask, power in ((small, exponent), (large, -exponent)):
            value = cx.binary('fill', mask, 2.**power)
            cx.issue('copy_if', factor, value, mask)
            cx.release(value)
        factors.append(factor)
    cx.release(small)
    cx.release(large)
    _issue(cx, 'product', scaled, area, factors[0])
    unit, length = emit_normalize3(cx, scaled)
    cx.issue('mul', length, length, factors[1])
    for tile in (scaled, *factors):
        cx.release(tile)
    return unit, length


def _loads(cx):
    fields = cx.fields
    area = fields['area_vector']
    normal, length = _normal(cx, area)
    traction = _masked(cx, fields['traction'], length)
    projection = _math.emit_dot3(cx, traction, normal)
    _issue(cx, 'product', normal, normal, projection)
    cx.issue('sub', traction, traction, normal)
    _issue(cx, 'product', fields['tangent_force'], traction, length)
    for tile in (normal, projection, traction):
        cx.release(tile)
    pressure = _masked(cx, fields['pressure'], length)
    cx.issue('neg', pressure, pressure)
    candidate = cx.temp(*area.shape)
    _issue(cx, 'product', candidate, area, pressure)
    cx.issue('fill', fields['pressure_force'], fields['pressure_force'], 0.)
    _issue(cx, 'choose', fields['pressure_force'], candidate, length)
    cx.release(candidate)
    cx.release(pressure)
    force = fields['particle_force']
    cx.issue('add', force, fields['pressure_force'], fields['tangent_force'])
    position = _masked(cx, fields['position'], length)
    torque = _math.emit_cross(cx, position, force)
    cx.issue('copy', fields['particle_torque'], torque)
    for tile in (position, torque, length):
        cx.release(tile)


def _select_id(cx, ids, index, values):
    different = cx.temp(*ids.shape, nl.int32)
    _issue(cx, 'xor_value', different, ids, index)
    zero = cx.binary('fill', values, 0.)
    selected = cx.select(different, zero, values)
    cx.release(zero)
    cx.release(different)
    return selected


def emit(cx):
    fields = cx.fields
    weights = _area(cx)
    _loads(cx)
    term = cx.temp(*weights.shape)
    components = [(fields['particle_' + name].cols(axis), fields['grid_' + name].cols(axis))
                  for name in ('force', 'torque') for axis in range(3)]
    for node in range(fields['grid_force'].shape[0]):
        selected = _select_id(cx, fields['node_index'], node, weights)
        for load, grid in components:
            _issue(cx, 'product', term, selected, load)
            _issue(cx, 'total', grid.rows(node, 1), term)
        cx.release(selected)
    for axis, (load, grid) in enumerate(components):
        _issue(cx, 'total', fields['total_load'].cols(axis), load)
        _issue(cx, 'total', fields['total_deposit'].cols(axis), grid)
    ones = cx.binary('fill', components[0][0], 1.)
    for material in range(fields['material_load'].shape[0]):
        selected = _select_id(cx, fields['material'], material, ones)
        for axis, (load, _) in enumerate(components):
            applied = cx.binary('mul', load, selected)
            _issue(cx, 'total', fields['material_load'].rows(material, 1).cols(axis), applied)
            _issue(cx, 'product', term, weights, applied)
            _issue(cx, 'total', fields['material_deposit'].rows(material, 1).cols(axis), term)
            cx.release(applied)
        cx.release(selected)
    for tile in (ones, term, weights):
        cx.release(tile)


def build(m=None, G=1, *, nparticle, nneighbor, nnode, nmaterial):
    """Specialize sizes only. Active node and material IDs must be in range."""
    sizes = nparticle, nneighbor, nnode, nmaterial
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, neighbor, node and material counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor,
                                                            nnode=nnode, nmaterial=nmaterial))
    cx = _conv.Context(G)
    scalar, vector, stencil = (nparticle, 1), (nparticle, 3), (nparticle, nneighbor)
    inputs = (vector, vector, (nparticle, 9), scalar, vector, scalar, scalar, stencil, stencil, stencil)
    outputs = (vector,) * 5 + ((nnode, 3),) * 2 + ((nmaterial, 6),) * 2 + ((1, 6),) * 2
    names = BINDING.reads + BINDING.writes
    for name, shape in zip(names, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    start, end = len(inputs), len(names)
    cx.instructions['DMA'] += end

    @nki.jit
    def kernel(position, reference_area, deformation_gradient, pressure, traction, material,
               particle_valid, node_index, weight, neighbor_valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, reference_area, deformation_gradient, pressure, traction,
                                        material, particle_valid, node_index, weight, neighbor_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in range(start, end):
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:start], dtypes)
