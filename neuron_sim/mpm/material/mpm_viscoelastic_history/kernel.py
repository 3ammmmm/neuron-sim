"""Material-frame Maxwell update and node-owned MPM force reduction."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class ViscoelasticResult(NamedTuple):
    strain: np.ndarray
    internal_strain: np.ndarray
    second_piola: np.ndarray
    kirchhoff: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('mpm_viscoelastic_history', (
    'deformation_gradient', 'internal_strain', 'reference_volume', 'material', 'lame_lambda', 'shear_modulus',
    'branch_modulus', 'relaxation_time', 'dt', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid',
), ViscoelasticResult._fields)
ParticleData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nmaterial: int
    nslot: int
    nnode: int


def _op(cx, op, dst, source, operand=None):
    right = operand.ref() if isinstance(operand, _conv.Tile) else operand
    cx.ops.append((op, dst.ref(), source.ref(), right))
    cx.instructions['Vector'] += 1
    return dst


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'eq':
            nisa.tensor_scalar(dst=dst, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'choose':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=source.broadcast(2, dst.shape[2])
                                        if source.shape[2] != dst.shape[2] else source,
                                        predicate=mask.broadcast(3, dst.shape[3]) if dst.shape[3] != 1 else mask)
        elif op == 'product':
            factor = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=source, data2=factor, op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'component':
            nisa.tensor_copy(dst=dst, src=source[:, :, :, right::3], engine=nisa.vector_engine)
        elif op == 'reduce':
            nisa.tensor_reduce(dst=dst, data=source, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _equal(cx, source, value):
    return _op(cx, 'eq', cx.temp(*source.shape), source, value)


def _require(cx, mask, condition):
    cx.issue('mul', mask, mask, condition)
    cx.release(condition)


def _finite(cx, mask, value):
    bits = cx.binary('mask_bits', value, 0x7fffffff)
    cx.issue('le', bits, bits, float(np.finfo(np.float32).max))
    if value.shape[1] == 1:
        _require(cx, mask, bits)
    else:
        reduced = cx.temp(value.shape[0], 1)
        cx.issue('min_cols', reduced, bits)
        cx.release(bits)
        _require(cx, mask, reduced)


def _product(cx, matrix, scalar):
    return _op(cx, 'product', cx.temp(*matrix.shape), matrix, scalar)


def _masked(cx, dst, source, mask):
    cx.issue('fill', dst, dst, 0.)
    _op(cx, 'choose', dst, source, mask)


def _parameters(cx, model, valid):
    fields = cx.fields
    material = fields['material']
    tables = [fields[name] for name in BINDING.reads[4:8]]
    values = [cx.binary('fill', valid, 0.) for table in tables]
    grouped = cx.binary('fill', valid, 0.)
    for group in range(model.nmaterial):
        match = _equal(cx, material, group)
        cx.issue('add', grouped, grouped, match)
        for value, table in zip(values, tables, strict=True):
            _op(cx, 'choose', value, table.rows(group, 1), match)
        cx.release(match)
    _require(cx, valid, grouped)
    for value in (*values[:3], fields['dt']):
        _finite(cx, valid, value)
        _require(cx, valid, cx.binary('ge', value, 0.))
    return values


def _relax(cx, valid, old, strain, branch, time):
    step = cx.fields['dt']
    zero = cx.binary('fill', step, 0.)
    enabled = cx.binary('greater', branch, zero)
    usable = cx.binary('greater', time, zero)
    _finite(cx, usable, time)
    _finite(cx, usable, old)
    _require(cx, valid, cx.select(enabled, usable, 1.))
    cx.release(usable)
    cx.issue('mul', enabled, enabled, valid)
    moving = cx.binary('greater', step, zero)
    cx.release(zero)
    cx.issue('mul', moving, moving, enabled)
    duration = cx.select(moving, step, 0.)
    period = cx.select(moving, time, 1.)
    exponent = emit_div(cx, duration, period)
    _math._release(cx, period, duration)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    gain = cx.binary('scale', decay, -1.)
    cx.issue('offset', gain, gain, 1.)
    small = cx.binary('ge', exponent, -0.03125)
    series = cx.binary('fill', exponent, -1 / 24)
    for coefficient in (-1 / 6, -0.5, -1.):
        cx.issue('mul', series, series, exponent)
        cx.issue('offset', series, series, coefficient)
    cx.issue('mul', series, series, exponent)
    cx.issue('copy_if', gain, series, small)
    _math._release(cx, exponent, series, small)
    previous = cx.temp(*old.shape)
    _masked(cx, previous, old, enabled)
    history = _product(cx, previous, decay)
    increment = _product(cx, strain, gain)
    cx.issue('add', history, history, increment)
    _math._release(cx, decay, gain, increment, previous)
    return history, enabled, moving


def _scatter(cx, model, valid):
    fields = cx.fields
    nodes = fields['node_index']
    forces = fields['slot_force']
    volume = cx.select(valid, fields['reference_volume'], 0.)
    cx.issue('neg', volume, volume)
    active = cx.temp(*nodes.shape)
    for slot in range(model.nslot):
        gradient = fields['weight_gradient'].cols(3 * slot, 3)
        zeros = _equal(cx, gradient, 0.)
        mask = active.cols(slot)
        cx.issue('min_cols', mask, zeros)
        cx.release(zeros)
        cx.issue('lt', mask, mask, 1.)
        cx.issue('mul', mask, mask, valid)
        cx.issue('mul', mask, mask, fields['neighbor_valid'].cols(slot))
        direction = cx.temp(*gradient.shape)
        _masked(cx, direction, gradient, mask)
        traction = _math.emit_mat_vec(cx, fields['kirchhoff'], direction)
        cx.release(direction)
        force = _product(cx, traction, volume)
        _masked(cx, forces.cols(3 * slot, 3), force, mask)
        _math._release(cx, traction, force)
    cx.release(volume)
    components = [_op(cx, 'component', cx.temp(*nodes.shape), forces, axis) for axis in range(3)]
    for node in range(model.nnode):
        match = _equal(cx, nodes, node)
        target = fields['grid_force'].rows(node, 1)
        for axis, component in enumerate(components):
            contribution = cx.select(match, component, 0.)
            _op(cx, 'reduce', target.cols(axis), contribution)
            cx.release(contribution)
        cx.issue('lt', match, match, 1.)
        _require(cx, active, match)
    missing = cx.temp(model.nparticle, 1)
    cx.issue('sum_cols', missing, active)
    cx.issue('scale', missing, missing, 2.)
    cx.issue('sub', valid, valid, missing)
    _math._release(cx, missing, active, *components)


def emit(cx, model, constants=()):
    fields = cx.fields
    source = fields['deformation_gradient']
    old = fields['internal_strain']
    valid = fields['valid']
    cx.issue('copy', valid, fields['particle_valid'])
    lame, shear, branch, time = _parameters(cx, model, valid)
    _finite(cx, valid, source)
    gradient = cx.temp(*source.shape)
    _masked(cx, gradient, source, valid)
    cross = _math.emit_cross(cx, gradient.cols(3, 3), gradient.cols(6, 3))
    determinant = _math.emit_dot3(cx, gradient.cols(0, 3), cross)
    cx.release(cross)
    zero = cx.binary('fill', valid, 0.)
    for value in (determinant, fields['reference_volume']):
        _finite(cx, valid, value)
        _require(cx, valid, cx.binary('greater', value, zero))
    _math._release(cx, determinant, zero)
    for coefficient in (lame, shear, branch):
        safe = cx.select(valid, coefficient, 0.)
        cx.issue('copy', coefficient, safe)
        cx.release(safe)
    transpose = _math.emit_mat_t(cx, gradient)
    strain = _math.emit_mat_mat(cx, transpose, gradient)
    for axis in (0, 4, 8):
        cx.issue('offset', strain.cols(axis), strain.cols(axis), -1.)
    cx.issue('scale', strain, strain, 0.5)
    history, enabled, moving = _relax(cx, valid, old, strain, branch, time)
    cx.release(time)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('mul', trace, trace, lame)
    cx.issue('scale', shear, shear, 2.)
    stress = _product(cx, strain, shear)
    for axis in (0, 4, 8):
        cx.issue('add', stress.cols(axis), stress.cols(axis), trace)
    _math._release(cx, trace, lame, shear)
    delta = cx.binary('sub', strain, history)
    cx.issue('scale', branch, branch, 2.)
    viscous = _product(cx, delta, branch)
    cx.issue('add', viscous, viscous, stress)
    _op(cx, 'choose', stress, viscous, enabled)
    _math._release(cx, delta, viscous, branch, enabled)
    first = _math.emit_mat_mat(cx, gradient, stress)
    spatial = _math.emit_mat_mat(cx, first, transpose)
    _math._release(cx, first, transpose, gradient)
    _finite(cx, valid, stress)
    _finite(cx, valid, spatial)
    cx.issue('mul', moving, moving, valid)
    _op(cx, 'choose', old, history, moving)
    _math._release(cx, history, moving)
    for name, value in zip(('strain', 'second_piola', 'kirchhoff'), (strain, stress, spatial), strict=True):
        _masked(cx, fields[name], value, valid)
        cx.release(value)
    _scatter(cx, model, valid)


class _HistoryKernel(_conv.Kernel):
    def simulate_batch(self, *args):
        outputs = super().simulate_batch(*args)
        if (outputs[-1] < 0).any():
            raise IndexError('active node index outside grid')
        return outputs


def build(m, G=1):
    cx = _conv.Context(G)
    particles, slots_per_particle = m.nparticle, m.nslot
    if min(particles, slots_per_particle, m.nnode, m.nmaterial) < 1:
        raise ValueError('positive grid and table dimensions required')
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows, width = particles, 1
        if name in BINDING.reads[4:8]:
            rows = m.nmaterial
        elif name in ('deformation_gradient', 'internal_strain', 'strain', 'second_piola', 'kirchhoff'):
            width = 9
        elif name in ('node_index', 'neighbor_valid'):
            width = slots_per_particle
        elif name in ('slot_force', 'weight_gradient'):
            width = 3 * slots_per_particle
        elif name == 'grid_force':
            rows, width = m.nnode, 3
        dtype = nl.int32 if name in ('material', 'node_index', 'particle_valid', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
               branch_modulus, relaxation_time, dt, node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((deformation_gradient, internal_strain, reference_volume, material, lame_lambda,
                                        shear_modulus, branch_modulus, relaxation_time, dt, node_index, weight_gradient,
                                        particle_valid, neighbor_valid)):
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
            branch_modulus, relaxation_time, dt, node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    """Pack the standalone viscoelastic-history arguments without resolving any dynamic indices."""
    if deformation_gradient.dtype != np.float32:
        raise TypeError('expected float32 deformation gradients')
    nenv, particles = material.shape
    tables = [np.asarray(value, np.float32).reshape(-1)
              for value in (lame_lambda, shear_modulus, branch_modulus, relaxation_time)]
    model = Grid(particles, max(map(len, tables)), node_index.shape[2], nnode)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))[:, None]
    data = ParticleData(nenv, np.float32, deformation_gradient, np.asarray(internal_strain, np.float32),
                        np.broadcast_to(np.asarray(reference_volume, np.float32), material.shape), material,
                        *(np.broadcast_to(table, (nenv, model.nmaterial)) for table in tables),
                        np.broadcast_to(step, material.shape), node_index, np.asarray(weight_gradient, np.float32),
                        particle_valid,
                        neighbor_valid, *(np.empty_like(deformation_gradient) for _ in range(3)),
                        np.empty(weight_gradient.shape, np.float32), np.empty((nenv, nnode, 3), np.float32),
                        np.empty(material.shape, bool))
    return model, data


def run(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
        branch_modulus, relaxation_time, dt, node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    model, data = prepare(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
                          branch_modulus, relaxation_time, dt, node_index, weight_gradient, particle_valid,
                          neighbor_valid, nnode)
    result = build(model).simulate(data)
    return ViscoelasticResult(*(getattr(result, name) for name in BINDING.writes))
