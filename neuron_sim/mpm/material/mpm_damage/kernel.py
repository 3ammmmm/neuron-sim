"""Runtime StVK tensile damage and node-owned internal force reduction."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_damage', ('deformation_gradient', 'history', 'reference_volume', 'lame_lambda',
                                 'shear_modulus', 'onset', 'failure', 'node_index', 'weight_gradient',
                                 'particle_valid', 'neighbor_valid'),
                  ('drive', 'history', 'damage', 'dissipation', 'piola', 'tau', 'slot_force', 'grid_force', 'valid'))
_Data = make_data_class(BINDING.reads + tuple(name for name in BINDING.writes if name != 'history'))


class DamageResult(NamedTuple):
    drive: np.ndarray
    history: np.ndarray
    damage: np.ndarray
    dissipation: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


class _Scratch:
    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def keep(self, tile):
        self.tiles.append(tile)
        return tile

    def release(self):
        for tile in self.tiles:
            self.cx.release(tile)
        self.tiles.clear()

    def op(self, kind, left, right=None):
        return self.keep(self.cx.binary(kind, left, right))

    def select(self, mask, yes, no):
        return self.keep(self.cx.select(mask, yes, no))

    def finite(self, value):
        bits = self.op('mask_bits', value, 0x7f800000)
        mask = self.op('lt', bits, float('inf'))
        if value.shape[1] == 1:
            return mask
        result = self.keep(self.cx.temp(value.shape[0], 1))
        self.cx.issue('min_cols', result, mask)
        return result

    def inverse(self, value):
        return self.keep(emit_recip(self.cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0))

    def rsqrt(self, value):
        return self.keep(emit_rsqrt(self.cx, value, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0))

    def positive(self, value):
        return self.select(self.op('ge', value, 0.), value, 0.)


def _rotate(cx, strain, axes, first, second, other):
    """Annihilate one off-diagonal; use the root with |tan| <= 1."""
    work = _Scratch(cx)
    op = work.op

    def entry(row, col):
        return strain.cols(3 * min(row, col) + max(row, col))

    left, right, cross = entry(first, first), entry(second, second), entry(first, second)
    half = op('scale', op('sub', right, left), 0.5)
    square = op('add', op('mul', half), op('mul', cross))
    nonzero = op('ge', square, 2.**-126)
    safe = work.select(nonzero, square, 1.)
    radius = op('mul', safe, work.rsqrt(safe))
    signed = work.select(op('lt', half, 0.), op('neg', radius), radius)
    tangent = op('mul', cross, work.inverse(op('add', half, signed)))
    cosine = work.rsqrt(op('offset', op('mul', tangent), 1.))
    sine = op('mul', tangent, cosine)
    shift = op('mul', tangent, cross)
    cx.issue('sub', left, left, shift)
    cx.issue('add', right, right, shift)
    cx.issue('fill', cross, cross, 0.)

    def turn(lhs, rhs):
        new_left = op('sub', op('mul', cosine, lhs), op('mul', sine, rhs))
        new_right = op('add', op('mul', sine, lhs), op('mul', cosine, rhs))
        cx.issue('copy', lhs, new_left)
        cx.issue('copy', rhs, new_right)

    turn(entry(other, first), entry(other, second))
    for row in range(3):
        turn(axes.cols(3 * row + first), axes.cols(3 * row + second))
    work.release()


def _material(cx, work, valid, outputs):
    deformation, peak, volume, lam, mu, lower, upper = (cx.fields[name] for name in BINDING.reads[:7])
    op = work.op
    zero = op('fill', peak, 0.)
    for value in (peak, volume, lam, mu, lower, upper, deformation):
        cx.issue('mul', valid, valid, work.finite(value))
    for value in (peak, lam, mu, lower):
        cx.issue('mul', valid, valid, op('ge', value, 0.))
    for larger, smaller in ((volume, zero), (upper, lower)):
        cx.issue('mul', valid, valid, op('greater', larger, smaller))
    volume, lam, mu, lower, upper = (work.select(valid, value, 0.) for value in (volume, lam, mu, lower, upper))
    clean = work.keep(cx.temp(*deformation.shape))
    for col in range(9):
        cx.issue('copy', clean.cols(col), work.select(valid, deformation.cols(col), 0.))
    cross = work.keep(_math.emit_cross(cx, clean.cols(3, 3), clean.cols(6, 3)))
    ratio = work.keep(_math.emit_dot3(cx, clean.cols(0, 3), cross))
    cx.issue('mul', valid, valid, work.finite(ratio))
    cx.issue('mul', valid, valid, op('greater', ratio, zero))
    transpose = work.keep(_math.emit_mat_t(cx, clean))
    strain = work.keep(_math.emit_mat_mat(cx, transpose, clean))
    cx.issue('mul', valid, valid, work.finite(strain))
    for col in (0, 4, 8):
        cx.issue('offset', strain.cols(col), strain.cols(col), -1.)
    cx.issue('scale', strain, strain, 0.5)
    axes = op('fill', strain, 0.)
    for col in (0, 4, 8):
        cx.issue('fill', axes.cols(col), axes.cols(col), 1.)
    for _ in range(4):
        for pair in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            _rotate(cx, strain, axes, *pair)
    principal = [strain.cols(col) for col in (0, 4, 8)]
    positive = [work.positive(value) for value in principal]
    trace = op('add', op('add', principal[0], principal[1]), principal[2])
    tension = work.positive(trace)
    squares = [op('mul', value) for value in positive]
    shear = op('mul', mu, op('add', op('add', squares[0], squares[1]), squares[2]))
    drive = op('add', op('mul', op('scale', lam, 0.5), op('mul', tension)), shear)
    previous = work.select(valid, peak, 0.)
    updated = work.select(op('greater', drive, previous), drive, previous)
    inverse = work.inverse(work.select(valid, op('sub', upper, lower), 1.))

    def soften(energy):
        ramp = op('mul', work.positive(op('sub', energy, lower)), inverse)
        return work.select(op('greater', upper, energy), ramp, 1.)

    fraction = soften(updated)
    loss = op('mul', op('mul', volume, drive), op('sub', fraction, soften(previous)))
    bulk = op('mul', lam, op('sub', trace, op('mul', fraction, tension)))
    weighted = work.keep(cx.temp(*axes.shape))
    twice_mu = op('scale', mu, 2.)
    for col in range(3):
        effective = op('sub', principal[col], op('mul', fraction, positive[col]))
        stress = op('add', bulk, op('mul', twice_mu, effective))
        for row in range(3):
            index = 3 * row + col
            cx.issue('mul', weighted.cols(index), axes.cols(index), stress)
    second = work.keep(_math.emit_mat_mat(cx, weighted, work.keep(_math.emit_mat_t(cx, axes))))
    first = work.keep(_math.emit_mat_mat(cx, clean, second))
    spatial = work.keep(_math.emit_mat_mat(cx, first, transpose))
    for value in (drive, loss, first, spatial):
        cx.issue('mul', valid, valid, work.finite(value))
    for dest, value in zip(outputs[:6], (drive, updated, fraction, loss, first, spatial), strict=True):
        if dest == outputs[1]:
            cx.issue('copy', dest, peak)
        else:
            cx.issue('fill', dest, dest, 0.)
        for col in range(value.shape[1]):
            cx.issue('copy_if', dest.cols(col), value.cols(col), valid)


def emit(cx, outputs):
    """Update resident particle tiles, then reduce slots for each local node."""
    nodes, gradient, enabled, neighbors = (cx.fields[name] for name in BINDING.reads[7:])
    spatial, forces, grid, status = outputs[5:]
    valid = cx.binary('copy', enabled)
    work = _Scratch(cx)
    for slot in range(nodes.shape[1]):
        finite = work.finite(gradient.cols(3 * slot, 3))
        cx.issue('mul', valid, valid, work.select(neighbors.cols(slot), finite, 1.))
    work.release()
    _material(cx, work, valid, outputs)
    work.release()
    cx.issue('copy', status, valid)
    cx.issue('fill', grid, grid, 0.)
    volume = cx.select(valid, cx.fields['reference_volume'], 0.)
    cx.issue('neg', volume, volume)
    for slot in range(nodes.shape[1]):
        active = work.op('mul', valid, neighbors.cols(slot))
        grad = work.keep(cx.temp(valid.shape[0], 3))
        cx.issue('fill', grad, grad, 0.)
        for axis in range(3):
            cx.issue('copy_if', grad.cols(axis), gradient.cols(3 * slot + axis), active)
        force = work.keep(_math.emit_mat_vec(cx, spatial, grad))
        dest = forces.cols(3 * slot, 3)
        cx.issue('fill', dest, dest, 0.)
        for axis in range(3):
            cx.issue('copy_if', dest.cols(axis), work.op('mul', volume, force.cols(axis)), active)
        matched = work.op('fill', valid, 0.)
        for node in range(grid.shape[0]):
            local = _Scratch(cx)
            mask = local.keep(cx.temp(*valid.shape))
            cx.ops.append(('node', mask.ref(), nodes.cols(slot).ref(), node))
            cx.instructions['Vector'] += 1
            cx.issue('add', matched, matched, mask)
            total = local.keep(cx.temp(1, 1))
            for axis in range(3):
                selected = local.select(mask, dest.cols(axis), 0.)
                cx.ops.append(('reduce', total.ref(), selected.ref(), None))
                cx.instructions['Vector'] += 1
                target = grid.rows(node, 1).cols(axis)
                cx.issue('add', target, target, total)
            local.release()
        missing = work.op('mul', active, work.op('lt', matched, 1.))
        error = work.keep(cx.temp(*valid.shape, nl.int32))
        cx.issue('fill', error, error, -1.)
        for axis in range(3):
            nonzero = work.op('greater', work.op('abs', grad.cols(axis)), work.op('fill', valid, 0.))
            cx.issue('copy_if', status, error, work.op('mul', missing, nonzero))
        work.release()
    cx.release(volume)
    cx.release(valid)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == 'node':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'reduce':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nslot, nnode):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot, nnode)):
        raise ValueError('expected positive particle, slot and node counts')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot, nnode),
                       lambda: build(G=G, nparticle=nparticle, nslot=nslot, nnode=nnode))
    cx = _conv.Context(G)
    widths = (9, 1, 1, 1, 1, 1, 1, nslot, 3 * nslot, 1, nslot)
    integer = ('node_index', 'particle_valid', 'neighbor_valid')
    for name, width in zip(BINDING.reads, widths, strict=True):
        cx.fields[name] = cx.temp(nparticle, width, nl.int32 if name in integer else nl.float32)
    outputs = [cx.temp(nnode if name == 'grid_force' else nparticle, width,
                       nl.int32 if name == 'valid' else nl.float32)
               for name, width in zip(BINDING.writes, (1, 1, 1, 1, 9, 9, 3 * nslot, 3, 1), strict=True)]
    emit(cx, outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs)
    cx.instructions['DMA'] += len(widths) + len(outputs)

    @nki.jit
    def kernel(deformation_gradient, history, reference_volume, lame_lambda, shear_modulus, onset, failure,
               node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (deformation_gradient, history, reference_volume, lame_lambda, shear_modulus, onset, failure,
                  node_index, weight_gradient, particle_valid, neighbor_valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        result = []
        for index in indices:
            target = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integer else np.float32 for name in BINDING.reads)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(widths)], dtypes)


def bind(deformation_gradient, history, reference_volume, lame_lambda, shear_modulus, onset, failure,
         node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    shape = particle_valid.shape
    if deformation_gradient.dtype != np.float32 or particle_valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected float32 deformation and boolean masks')
    if (deformation_gradient.shape != (*shape, 3, 3) or node_index.shape != neighbor_valid.shape
            or node_index.shape[:2] != shape or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent particle or neighbor shape')
    fields = [np.broadcast_to(np.asarray(value, np.float32), shape)
              for value in (history, reference_volume, lame_lambda, shear_modulus, onset, failure)]
    return _Data(len(particle_valid), np.float32, deformation_gradient, *fields, node_index,
                 np.asarray(weight_gradient, np.float32), particle_valid, neighbor_valid,
                 *(np.empty(shape, np.float32) for _ in range(3)), np.empty_like(deformation_gradient),
                 np.empty_like(deformation_gradient), np.empty(weight_gradient.shape, np.float32),
                 np.empty((shape[0], nnode, 3), np.float32), np.empty(shape, np.int32))


def unpack(data):
    if -1 in data.valid:
        raise IndexError('active node index outside grid')
    return DamageResult(*(getattr(data, name) for name in BINDING.writes[:-1]), data.valid.astype(bool))


def mpm_damage(deformation_gradient, history, reference_volume, lame_lambda, shear_modulus, onset, failure,
               node_index, weight_gradient, particle_valid, neighbor_valid, nnode, *, G=1):
    data = bind(deformation_gradient, history, reference_volume, lame_lambda, shear_modulus, onset, failure,
                node_index, weight_gradient, particle_valid, neighbor_valid, nnode)
    program = build(G=G, nparticle=particle_valid.shape[1], nslot=node_index.shape[2], nnode=nnode)
    return unpack(program.simulate(data))
