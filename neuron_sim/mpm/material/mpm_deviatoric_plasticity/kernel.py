"""Resident small-strain J2 return and node-owned MPM force reduction."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'mpm_deviatoric_plasticity',
    ('strain', 'plastic_strain', 'equivalent_plastic_strain', 'volume', 'shear_modulus', 'yield_stress',
     'hardening_modulus', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
    ('trial', 'trial_equivalent', 'increment', 'plastic_strain', 'equivalent_plastic_strain', 'stress',
     'slot_force', 'grid_force', 'valid'))


def _valid(cx):
    fields = cx.fields
    valid = cx.binary('copy', fields['particle_valid'])
    for name in ('strain', 'plastic_strain'):
        magnitude = cx.binary('mask_bits', fields[name], 0x7fffffff)
        cx.issue('lt', magnitude, magnitude, float('inf'))
        finite = cx.temp(*valid.shape)
        cx.issue('min_cols', finite, magnitude)
        cx.release(magnitude)
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
    for name in ('volume', 'equivalent_plastic_strain', 'shear_modulus', 'yield_stress', 'hardening_modulus'):
        value = fields[name]
        for op, bound in (('ge', 2.**-149 if name == 'volume' else 0.), ('lt', float('inf'))):
            check = cx.binary(op, value, bound)
            cx.issue('mul', valid, valid, check)
            cx.release(check)
    return valid


def _trial(cx, shear, valid):
    fields = cx.fields
    elastic = cx.temp(*fields['strain'].shape)
    for col in range(9):
        total = cx.select(valid, fields['strain'].cols(col), 0.)
        old = cx.select(valid, fields['plastic_strain'].cols(col), 0.)
        cx.issue('sub', elastic.cols(col), total, old)
        cx.release(total)
        cx.release(old)
    trial = fields['trial']
    twice = cx.binary('scale', shear, 2.)
    for col in range(9):
        component = trial.cols(col)
        if col % 4 == 0:
            normal = elastic.cols(col)
            others = [index for index in (0, 4, 8) if index != col]
            cx.issue('sub', component, normal, elastic.cols(others[0]))
            delta = cx.binary('sub', normal, elastic.cols(others[1]))
            cx.issue('add', component, component, delta)
            cx.release(delta)
            cx.issue('scale', component, component, 1. / 3.)
            cx.issue('mul', component, component, twice)
        else:
            cx.issue('mul', component, elastic.cols(col), twice)
    cx.release(elastic)
    cx.release(twice)

    normal_sum = cx.temp(*shear.shape)
    shear_sum = cx.temp(*shear.shape)
    for total in (normal_sum, shear_sum):
        cx.issue('fill', total, total, 0.)
    for axis, tangent in enumerate((1, 5, 6)):
        diff = cx.binary('sub', trial.cols(4 * axis), trial.cols(4 * ((axis - 1) % 3)))
        cx.issue('mul', diff, diff, diff)
        cx.issue('add', normal_sum, normal_sum, diff)
        cx.issue('mul', diff, trial.cols(tangent), trial.cols(tangent))
        cx.issue('add', shear_sum, shear_sum, diff)
        cx.release(diff)
    cx.issue('scale', normal_sum, normal_sum, .5)
    cx.issue('scale', shear_sum, shear_sum, 3.)
    cx.issue('add', normal_sum, normal_sum, shear_sum)
    cx.release(shear_sum)
    positive = cx.binary('ge', normal_sum, 2.**-149)
    safe = cx.select(positive, normal_sum, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', fields['trial_equivalent'], normal_sum, inverse)
    for tile in (inverse, safe, positive, normal_sum):
        cx.release(tile)


def _material(cx, valid):
    fields = cx.fields
    shear, initial, hardening, alpha = [cx.select(valid, fields[name], 0.) for name in
                                        ('shear_modulus', 'yield_stress', 'hardening_modulus',
                                         'equivalent_plastic_strain')]
    _trial(cx, shear, valid)
    equivalent = fields['trial_equivalent']
    strength = cx.binary('mul', hardening, alpha)
    cx.issue('add', strength, strength, initial)
    flow = cx.binary('greater', equivalent, strength)
    denominator = cx.binary('scale', shear, 3.)
    cx.issue('add', denominator, denominator, hardening)
    cx.release(shear)
    inverse = emit_recip_or(cx, denominator, flow, 0.)
    cx.release(denominator)
    increment = fields['increment']
    cx.issue('sub', increment, equivalent, strength)
    cx.issue('mul', increment, increment, inverse)
    cx.release(inverse)
    cx.issue('add', alpha, alpha, increment)
    cx.issue('copy_if', fields['equivalent_plastic_strain'], alpha, flow)
    cx.issue('mul', strength, hardening, alpha)
    cx.issue('add', strength, strength, initial)
    for tile in (alpha, initial, hardening):
        cx.release(tile)
    inverse = emit_recip_or(cx, equivalent, flow, 0.)
    cx.issue('mul', strength, strength, inverse)
    ratio = cx.binary('scale', increment, 1.5)
    cx.issue('mul', ratio, ratio, inverse)
    cx.release(inverse)
    for col in range(9):
        history = fields['plastic_strain'].cols(col)
        trial = fields['trial'].cols(col)
        stress = fields['stress'].cols(col)
        change = cx.binary('mul', ratio, trial)
        cx.issue('add', change, history, change)
        cx.issue('copy_if', history, change, flow)
        cx.issue('mul', change, trial, strength)
        cx.issue('copy', stress, trial)
        cx.issue('copy_if', stress, change, flow)
        cx.release(change)
    for tile in (strength, ratio, flow):
        cx.release(tile)


def _scatter(cx, valid):
    fields = cx.fields
    index = fields['node_index']
    grid = fields['grid_force']
    stress = fields['stress']
    forces = fields['slot_force']
    volume = cx.select(valid, fields['volume'], 0.)
    cx.issue('neg', volume, volume)
    inside = cx.binary('ge', index, 0)
    upper = cx.binary('lt', index, grid.shape[0])
    cx.issue('mul', inside, inside, upper)
    cx.release(upper)
    status = cx.binary('copy', valid)
    error = cx.binary('fill', valid, -1.)
    for slot in range(index.shape[1]):
        enabled = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        gradient = [cx.select(enabled, fields['weight_gradient'].cols(3 * slot + axis), 0.) for axis in range(3)]
        cx.release(enabled)
        for row in range(3):
            force = forces.cols(3 * slot + row)
            cx.issue('mul', force, stress.cols(3 * row), gradient[0])
            for col in (1, 2):
                term = cx.binary('mul', stress.cols(3 * row + col), gradient[col])
                cx.issue('add', force, force, term)
                cx.release(term)
            cx.issue('mul', force, force, volume)
        for component in gradient:
            magnitude = cx.binary('mask_bits', component, 0x7fffffff)
            cx.issue('ge', magnitude, magnitude, 2.**-149)
            cx.issue('greater', magnitude, magnitude, inside.cols(slot))
            cx.issue('copy_if', status, error, magnitude)
            cx.release(magnitude)
            cx.release(component)
    cx.issue('copy', fields['valid'], status)
    cx.release(status)
    cx.release(error)
    cx.release(inside)
    cx.release(volume)
    for node in range(grid.shape[0]):
        match = cx.temp(*index.shape)
        cx.ops.append(('equal', match.ref(), index.ref(), node))
        cx.instructions['Vector'] += 1
        for axis in range(3):
            contributions = cx.temp(*index.shape)
            for slot in range(index.shape[1]):
                cx.issue('mul', contributions.cols(slot), match.cols(slot), forces.cols(3 * slot + axis))
            target = grid.rows(node, 1).cols(axis)
            cx.ops.append(('sum_slots', target.ref(), contributions.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(contributions)
        cx.release(match)


def emit(cx, model=None, constants=()):
    valid = _valid(cx)
    _material(cx, valid)
    _scatter(cx, valid)
    cx.release(valid)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind == 'equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
        elif kind == 'sum_slots':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


class PlasticityKernel(_conv.Kernel):
    def batches(self, data):
        inputs = {name: getattr(data, name) for name in self.reads}
        for name in ('equivalent_plastic_strain', 'volume', 'shear_modulus', 'yield_stress', 'hardening_modulus'):
            inputs[name] = np.broadcast_to(inputs[name], data.particle_valid.shape)
        return super().batches(SimpleNamespace(nenv=data.nenv, **inputs))

    def simulate_batch(self, *args):
        outputs = super().simulate_batch(*args)
        if (outputs[-1] < 0).any():
            raise IndexError('active node index outside grid')
        return outputs


def build(m=None, G=1, *, nparticle, nneighbor, nnode):
    """Specialize dimensions only. A physical valid code of -1 signals an active bad index."""
    sizes = (nparticle, nneighbor, nnode)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('positive particle, neighbor and grid capacities required')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, nnode=nnode))
    cx = _conv.Context(G)
    widths = (9, 9, 1, 1, 1, 1, 1, nneighbor, 3 * nneighbor, 1, nneighbor)
    types = tuple(np.int32 if name in ('node_index', 'particle_valid', 'neighbor_valid') else np.float32
                  for name in BINDING.reads)
    for name, width, dtype in zip(BINDING.reads, widths, types, strict=True):
        cx.fields[name] = cx.temp(nparticle, width, nl.int32 if dtype == np.int32 else nl.float32)
    for name, width in zip(BINDING.writes, (9, 1, 1, 9, 1, 9, 3 * nneighbor, 3, 1), strict=True):
        if name not in cx.fields:
            cx.fields[name] = cx.temp(nnode if name == 'grid_force' else nparticle, width,
                                      nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    ops, shapes, dtypes = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] += len(widths) + len(results)

    @nki.jit
    def kernel(strain, plastic_strain, equivalent_plastic_strain, volume, shear_modulus, yield_stress,
               hardening_modulus, node_index, weight_gradient, particle_valid, neighbor_valid):
        inputs = (strain, plastic_strain, equivalent_plastic_strain, volume, shear_modulus, yield_stress,
                  hardening_modulus, node_index, weight_gradient, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            output = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            outputs.append(output)
        return tuple(outputs)

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return PlasticityKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(widths)], types)
