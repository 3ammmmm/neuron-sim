"""Synchronous directional damping on resident PBD particle and edge tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_directional_damping',
                  ('position', 'velocity', 'inv_mass', 'valid', 'constraint_valid', 'damping'),
                  ('stretch_rate', 'impulse', 'velocity', 'reaction_impulse', 'dissipation'))


class DirectionalDamping(NamedTuple):
    stretch_rate: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    reaction_impulse: np.ndarray
    dissipation: np.ndarray


def _difference(cx, source, ends):
    start, delta = [conv.gather_static(cx, source, indices) for indices in ends]
    cx.issue('sub', delta, delta, start)
    cx.release(start)
    return delta


def _masked_vector(cx, source, mask):
    result = cx.binary('fill', source, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), source.cols(axis), mask)
    return result


def _geometry(cx, ends, weight):
    fields = cx.fields
    points = _masked_vector(cx, fields['position'], fields['valid'])
    edge = _difference(cx, points, ends)
    cx.release(points)
    unit = cx.binary('copy', edge)
    length = _normalize(cx, unit)
    total, other = [conv.gather_static(cx, weight, indices) for indices in ends]
    cx.issue('add', total, total, other)
    cx.release(other)
    zero = cx.binary('fill', total, 0.)
    usable = cx.binary('greater', total, zero)
    separated = cx.binary('greater', length, zero)
    cx.release(zero)
    cx.issue('mul', usable, usable, separated)
    cx.release(separated)
    for indices in ends:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', usable, usable, valid)
        cx.release(valid)
    active = cx.select(fields['constraint_valid'], usable, 0.)
    cx.release(usable)
    inverse = emit_recip_or(cx, length, active, 0.)
    cx.release(length)
    for vector in (unit, edge):
        clean = _masked_vector(cx, vector, active)
        cx.issue('copy', vector, clean)
        cx.release(clean)
    return edge, unit, inverse, total, active


def _coefficient(cx, ends, moving, active, total):
    fraction = cx.select(active, cx.fields['damping'], 0.)
    zero = cx.binary('fill', fraction, 0.)
    participating = cx.binary('greater', fraction, zero)
    cx.release(zero)
    degree = cx.binary('fill', moving, 0.)
    for indices in ends:
        conv.scatter_add_static(cx, degree, indices, participating)
    cx.release(participating)
    cx.issue('mul', degree, degree, moving)
    left, right = [conv.gather_static(cx, degree, indices) for indices in ends]
    cx.release(degree)
    larger = cx.binary('greater', left, right)
    divisor = cx.select(larger, left, right)
    for tile in (larger, left, right):
        cx.release(tile)
    scale = emit_recip_or(cx, divisor, fraction, 0.)
    cx.release(divisor)
    cx.issue('mul', fraction, fraction, scale)
    cx.release(scale)
    return fraction, emit_recip_or(cx, total, active, 0.)


def _rate(cx, ends, edge, inverse, result):
    relative = _difference(cx, cx.fields['velocity'], ends)
    cx.issue('mul', relative, relative, edge)
    cx.issue('add', result, relative.cols(0), relative.cols(1))
    cx.issue('add', result, result, relative.cols(2))
    cx.issue('offset', result, result, 0.)
    cx.issue('mul', result, result, inverse)
    cx.release(relative)


def _commit(cx, net, weight, moving, mass):
    speed, reaction, loss = (cx.fields[name] for name in BINDING.writes[2:])
    support = cx.binary('le', moving, 0.)
    received = _masked_vector(cx, net, support)
    cx.release(support)
    cx.issue('add', reaction, reaction, received)
    cx.release(received)
    for axis in range(3):
        cx.issue('mul', net.cols(axis), net.cols(axis), weight)
    updated = cx.binary('add', speed, net)
    unchanged = cx.binary('abs', net)
    cx.issue('le', unchanged, unchanged, 0.)
    cx.issue('copy_if', updated, speed, unchanged)
    cx.release(unchanged)
    cx.issue('sub', net, speed, updated)
    cx.issue('add', speed, speed, updated)
    cx.issue('mul', net, net, speed)
    cx.issue('copy', speed, updated)
    cx.release(updated)
    energy = cx.temp(weight.shape[0], 1)
    cx.issue('sum_cols', energy, net)
    cx.issue('mul', energy, energy, mass)
    cx.issue('scale', energy, energy, 0.5)
    for particle in range(weight.shape[0]):
        cx.issue('add', loss, loss, energy.rows(particle, 1))
    cx.release(energy)


def emit(cx, model, constants):
    """Emit a fixed number of Jacobi rounds, retaining the initial edge rates."""
    _, pairs, iterations = model
    fields = cx.fields
    weight = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', weight, 0.)
    moving = cx.binary('greater', weight, zero)
    cx.release(zero)
    speed = _masked_vector(cx, fields['velocity'], moving)
    cx.issue('copy', fields['velocity'], speed)
    cx.release(speed)
    for name in ('reaction_impulse', 'dissipation'):
        cx.issue('fill', fields[name], fields[name], 0.)
    if len(pairs):
        ends = pairs.T
        edge, unit, inverse, total, active = _geometry(cx, ends, weight)
        initial, impulse = fields['stretch_rate'], fields['impulse']
        _rate(cx, ends, edge, inverse, initial)
        cx.issue('fill', impulse, impulse, 0.)
        if iterations:
            fraction, reduced = _coefficient(cx, ends, moving, active, total)
            mass = emit_recip_or(cx, weight, moving, 0.)
            amount = cx.temp(len(pairs), 1)
            pair = cx.temp(len(pairs), 3)
            net = cx.temp(*fields['velocity'].shape)
            for step in range(iterations):
                if step:
                    _rate(cx, ends, edge, inverse, amount)
                cx.issue('mul', amount, amount if step else initial, fraction)
                cx.issue('mul', amount, amount, reduced)
                cx.issue('add', impulse, impulse, amount)
                for axis in range(3):
                    cx.issue('mul', pair.cols(axis), amount, unit.cols(axis))
                cx.issue('fill', net, net, 0.)
                conv.scatter_add_static(cx, net, ends[0], pair)
                cx.issue('neg', pair, pair)
                conv.scatter_add_static(cx, net, ends[1], pair)
                _commit(cx, net, weight, moving, mass)
            for tile in (fraction, reduced, mass, amount, pair, net):
                cx.release(tile)
        for tile in (edge, unit, inverse, total, active):
            cx.release(tile)
    cx.release(weight)
    cx.release(moving)


def build(m, G=1):
    """Specialize only (particle count, integer endpoint pairs, iteration count)."""
    particles, pairs, iterations = m
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if (pairs < 0).any() or (pairs >= particles).any():
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    reads = BINDING.reads if len(pairs) else BINDING.reads[:4]
    writes = BINDING.writes if len(pairs) else BINDING.writes[2:]
    for name in dict.fromkeys((*reads, *writes)):
        rows = len(pairs) if name in ('constraint_valid', 'damping', 'stretch_rate', 'impulse') else particles
        width = 3 if name in ('position', 'velocity', 'reaction_impulse') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'dissipation' else rows, width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def damping_kernel(position, velocity, inv_mass, valid, constraint_valid=None, damping=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (position, velocity, inv_mass, valid, constraint_valid, damping)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if inputs == 4:
            return result[0], result[1], result[2]
        return result[0], result[1], result[2], result[3], result[4]

    host_types = (np.float32, np.float32, np.float32, np.int32, np.int32, np.float32)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       damping_kernel, shapes[:inputs], host_types[:inputs], reads, writes)


def pbd_directional_damping(position, velocity, inv_mass, endpoints, valid, constraint_valid, damping, iterations):
    """Pack float32 frames and launch the NKI simulator."""
    if position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if any(array.dtype != np.float32 for array in (position, velocity, inv_mass)):
        raise TypeError('expected float32 particle arrays')
    nenv, particles = position.shape[:2]
    if inv_mass.shape != (nenv, particles) or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected particle weights and validity')
    if not (np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)).all():
        raise ValueError('expected finite nonnegative inverse masses')
    kernel = build((particles, endpoints, iterations))
    shape = (nenv, len(endpoints))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-edge validity')
    damping = np.asarray(damping)
    if damping.ndim and (damping.shape != shape or damping.dtype != np.float32):
        raise ValueError('expected scalar or per-edge float32 damping')
    values = damping
    if damping.ndim:
        first, second = endpoints.T
        values = damping[constraint_valid & valid[:, first] & valid[:, second]]
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError('expected damping in [0,1]')
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, inv_mass=inv_mass, valid=valid,
                           constraint_valid=constraint_valid, damping=np.broadcast_to(damping, shape))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)] if particles else []
    fields = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True)) if batches else {}
    sizes = (shape, shape, velocity.shape, velocity.shape, (nenv,))
    outputs = (np.concatenate(fields[name])[:nenv].reshape(size) if name in fields else np.zeros(size, np.float32)
               for name, size in zip(BINDING.writes, sizes, strict=True))
    return DirectionalDamping(*outputs)
