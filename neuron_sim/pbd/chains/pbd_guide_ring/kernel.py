"""Resident open-chain crossings and moving guide ring projections."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.chains.pbd_rail_slider.kernel import _exact_seed, _Visit
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class GuideRing(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    segment: np.ndarray
    parameter: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    cursor: np.ndarray
    reaction: np.ndarray


BINDING = Binding('pbd_guide_ring', ('timestep', 'original_position', 'initial_velocity', 'acceleration',
                  'inv_mass', 'radius', 'normal', 'weights', 'initial_segment', 'particle_valid',
                  'constraint_valid'), GuideRing._fields)


def _root_seed(cx, value):
    return cx.binary('rsqrt_exact', value)


class _Ring(_Visit):
    def divide(self, numerator, denominator):
        return self.keep(emit_div(self.cx, numerator, denominator, seed=_exact_seed, steps=0))

    def inverse_length(self, squared):
        safe = self.select(self.op('le', squared, 0.), self.op('fill', squared, 1.), squared)
        return self.keep(emit_rsqrt(self.cx, safe, seed=_root_seed, steps=0))

    def axis(self, normal):
        op = self.op
        magnitude = op('abs', normal)
        largest = magnitude.cols(0)
        for component in (1, 2):
            other = magnitude.cols(component)
            largest = self.select(op('greater', other, largest), other, largest)
        safe = self.select(op('le', largest, 0.), op('fill', largest, 1.), largest)
        scale = op('fill', normal, 1.)
        scaled = self.divide(normal, self.scale(scale, safe))
        return self.scale(scaled, self.inverse_length(self.dot(scaled, scaled)))

    def crossing(self, chain, center, axis, active, cursor):
        """Propagate from the cursor in both directions, stopping at the first inclusive hit."""
        cx, op = self.cx, self.op
        count = len(chain) - 1
        points = self.keep(conv.gather_static(cx, cx.fields['position'], chain))
        ones = op('fill', points, 1.)
        relative = op('sub', points, op('mul_rows', ones, center))
        distance = self.dot(relative, op('mul_rows', ones, axis))
        left, right = distance.rows(0, count), distance.rows(1, count)
        slope = op('sub', right, left)
        tangent = op('sub', points.rows(1, count), points.rows(0, count))
        squared = self.dot(tangent, tangent)
        length = op('mul', squared, self.inverse_length(squared))
        starts = []
        orientation = op('fill', active, 1.)
        sign = self.select(op('lt', slope, 0.), op('fill', slope, -1.), 1.)
        seed = op('copy', cursor)
        for edge in range(count):
            start = op('mul', op('ge', seed, float(edge)), op('lt', seed, float(edge + 1)))
            starts.append(op('mul', start, active))
            cx.issue('copy_if', orientation, sign.rows(edge, 1), start)
        usable = op('greater', op('mul_rows', slope, orientation), op('scale', length, 2.**-19))
        before = op('le', op('mul_rows', left, orientation), 0.)
        after = op('ge', op('mul_rows', right, orientation), 0.)
        inside = op('mul', before, after)
        reachable = list(starts)
        for direction, stop in ((1, after), (-1, before)):
            order = range(count) if direction == 1 else reversed(range(count))
            carry = None
            for edge in order:
                if carry is not None:
                    reachable[edge] = op('add', reachable[edge], carry)
                if 0 <= edge + direction < count:
                    path = starts[edge] if carry is None else op('add', starts[edge], carry)
                    carry = op('mul', op('mul', path, usable.rows(edge, 1)), op('lt', stop.rows(edge, 1), 1.))
        hit = []
        index = op('fill', active, -1.)
        numerator, denominator = op('fill', active, 0.), op('fill', active, 1.)
        candidates = op('mul', usable, inside)
        for edge, path in enumerate(reachable):
            take = op('mul', path, candidates.rows(edge, 1))
            hit.append(take)
            cx.issue('copy_if', index, op('fill', active, float(edge)), take)
            cx.issue('copy_if', numerator, left.rows(edge, 1), take)
            cx.issue('copy_if', denominator, slope.rows(edge, 1), take)
        exists = op('ge', index, 0.)
        cx.issue('copy_if', cursor, self.integer(index), exists)
        fraction = self.select(exists, self.divide(op('neg', numerator), denominator))
        complement = op('offset', op('neg', fraction), 1.)
        anchor = op('fill', center, 0.)
        gradients = []
        for slot in range(len(chain)):
            coeff = self.select(hit[slot], complement) if slot < count else op('fill', active, 0.)
            if slot:
                cx.issue('copy_if', coeff, fraction, hit[slot - 1])
            gradients.append(op('neg', coeff))
            cx.issue('add', anchor, anchor, self.scale(points.rows(slot, 1), coeff))
        return index, exists, fraction, anchor, gradients

    def integer(self, value):
        result = self.keep(self.cx.temp(*value.shape, nl.int32))
        self.cx.issue('copy', result, value)
        return result

    def prepare(self, row, chain, guides):
        cx, op = self.cx, self.op
        fields = cx.fields
        active = op('copy', fields['constraint_valid'].rows(row, 1))
        for node in chain + guides:
            cx.issue('mul', active, active, fields['particle_valid'].rows(node, 1))
        normal = op('fill', fields['normal'].rows(row, 1), 0.)
        for component in range(3):
            cx.issue('copy_if', normal.cols(component), fields['normal'].rows(row, 1).cols(component), active)
        axis = self.axis(normal)
        for tile in self.scratch:
            if tile not in (axis, active):
                cx.release(tile)
        return active, axis

    def project(self, row, chain, guides, active, axis, readout):
        cx, op = self.cx, self.op
        fields = cx.fields
        nodes = chain + guides
        weights = [self.select(active, fields['weights'].rows(row, 1).cols(slot)) for slot in range(len(guides))]
        position = fields['position']
        center = op('fill', position.rows(0, 1), 0.)
        for node, weight in zip(guides, weights, strict=True):
            cx.issue('add', center, center, self.scale(position.rows(node, 1), weight))
        index, exists, fraction, anchor, gradients = self.crossing(
            chain, center, axis, active, fields['cursor'].rows(row, 1))
        if readout:
            for name, value in (('segment', index), ('parameter', fraction), ('anchor', anchor), ('valid', exists)):
                cx.issue('copy', fields[name].rows(row, 1), value)
            return

        offset = op('sub', anchor, center)
        radial = op('sub', offset, self.scale(axis, self.dot(offset, axis)))
        squared = self.dot(radial, radial)
        inverse = self.inverse_length(squared)
        distance = op('mul', squared, inverse)
        excess = op('sub', distance, self.select(active, fields['radius'].rows(row, 1)))
        response = op('fill', active, 0.)
        mobility = []
        for node, gradient in zip(nodes, gradients + weights, strict=True):
            speed = op('mul', gradient, self.select(exists, fields['inv_mass'].rows(node, 1)))
            mobility.append(speed)
            cx.issue('add', response, response, op('mul', speed, gradient))
        zero = op('fill', active, 0.)
        solve = op('mul', op('greater', excess, zero), op('greater', response, zero))
        magnitude = self.divide(self.select(solve, excess), self.select(solve, response, 1.))
        impulse = self.scale(self.scale(radial, inverse), magnitude)
        for slot, weight in enumerate(weights):
            force = fields['reaction'].rows(row * len(guides) + slot, 1)
            cx.issue('add', force, force, self.scale(impulse, weight))
        for node, speed in zip(nodes, mobility, strict=True):
            old = position.rows(node, 1)
            updated = op('add', old, self.scale(impulse, speed))
            moving = op('mul', solve, op('greater', op('abs', speed), zero))
            for component in range(3):
                cx.issue('copy_if', old.cols(component), updated.cols(component), moving)


def emit(cx, model, constants):
    chains, guides, iterations = model
    fields = cx.fields
    mass = fields['inv_mass']
    work = _Ring(cx)
    unit = work.op('greater', mass, work.op('fill', mass, 0.))
    cx.fields = dict(fields, valid=fields['particle_valid'], position=fields['original_position'],
                     velocity=fields['initial_velocity'], force=fields['acceleration'], inv_mass=unit,
                     gravity=work.op('fill', fields['timestep'], 0.),
                     original_position=cx.temp(*fields['position'].shape),
                     predicted_velocity=cx.temp(*fields['velocity'].shape), dynamic=cx.temp(*mass.shape, nl.int32),
                     fixed=cx.temp(*mass.shape, nl.int32))
    pbd_predict.emit(cx, None, ())
    for name in ('original_position', 'predicted_velocity', 'dynamic', 'fixed'):
        cx.release(cx.fields[name])
    for tile in work.scratch:
        cx.release(tile)
    cx.fields = fields
    cx.issue('copy', fields['position'], fields['predicted_position'])
    cx.issue('copy', fields['cursor'], fields['initial_segment'])
    reaction = fields['reaction']
    cx.issue('fill', reaction, reaction, 0.)
    rows = tuple(zip(chains, guides, strict=True))
    frames = [_Ring(cx).prepare(row, chain, guide) for row, (chain, guide) in enumerate(rows)]
    for sweep in range(iterations + 1):
        for row, (chain, guide) in enumerate(rows):
            visit = _Ring(cx)
            visit.project(row, chain, guide, *frames[row], sweep == iterations)
            for tile in visit.scratch:
                cx.release(tile)
    for active, axis in frames:
        cx.release(active)
        cx.release(axis)
    squared = cx.binary('mul', fields['timestep'], fields['timestep'])
    inverse = emit_recip(cx, squared, seed=_exact_seed, steps=0)
    cx.issue('mul_rows', reaction, reaction, inverse)
    cx.release(inverse)
    cx.release(squared)
    work = _Ring(cx)
    dynamic = work.select(fields['particle_valid'], work.op('greater', mass, work.op('fill', mass, 0.)))
    delta = work.op('sub', fields['position'], fields['original_position'])
    step = work.op('mul_rows', work.op('fill', delta, 1.), fields['timestep'])
    speed = work.divide(delta, step)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for component in range(3):
        cx.issue('copy_if', velocity.cols(component), speed.cols(component), dynamic)
    for tile in work.scratch:
        cx.release(tile)


def build(nparticle, chains, guides, iterations, G=1):
    chains, guides = np.asarray(chains), np.asarray(guides)
    for indices, minimum in ((chains, 2), (guides, 1)):
        if (indices.ndim != 2 or indices.shape[1] < minimum or indices.dtype.kind not in 'iu'
                or (indices < 0).any() or (indices >= nparticle).any()):
            raise ValueError('invalid particle indices')
    rows = len(chains)
    if not rows or rows != len(guides):
        raise ValueError('expected matching nonempty constraint rows')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    integers = ('particle_valid', 'constraint_valid', 'initial_segment', 'cursor', 'valid', 'segment')
    sizes = dict(timestep=(1, 3), particle_valid=(nparticle, 1), inv_mass=(nparticle, 1),
                 normal=(rows, 3), weights=guides.shape, anchor=(rows, 3), reaction=(guides.size, 3))
    for name in ('original_position', 'initial_velocity', 'acceleration', 'predicted_position', 'position', 'velocity'):
        sizes[name] = (nparticle, 3)
    for name in (*BINDING.reads, *BINDING.writes):
        cx.fields[name] = cx.temp(*sizes.get(name, (rows, 1)), nl.int32 if name in integers else nl.float32)
    emit(cx, (chains.tolist(), guides.tolist(), int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def ring_kernel(timestep, original_position, initial_velocity, acceleration, inv_mass, radius, normal,
                    weights, initial_segment, particle_valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       radius, normal, weights, initial_segment, particle_valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       ring_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 8 + (np.int32,) * 3)


def pbd_guide_ring(timestep, position, velocity, acceleration, inv_mass, radius, normal, weights,
                   chains, guides, initial_segment, valid, constraint_valid, iterations):
    floats = (position, velocity, acceleration, inv_mass, radius, normal, weights)
    if any(array.dtype != np.float32 for array in floats):
        raise TypeError('kernel simulation requires float32 inputs')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_ or initial_segment.dtype.kind not in 'iu':
        raise TypeError('expected boolean validity and integer segments')
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected finite positive scalar timestep')
    count, particles = valid.shape
    if any(array.shape != (count, particles, 3) for array in (position, velocity, acceleration)):
        raise ValueError('inconsistent particle vectors')
    if inv_mass.shape != valid.shape or not (np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)).all():
        raise ValueError('invalid inverse mass')
    kernel = build(particles, chains, guides, iterations)
    shape = (count, len(chains))
    if (normal.shape != (*shape, 3) or weights.shape != (count, *guides.shape)
            or any(array.shape != shape for array in (initial_segment, radius, constraint_valid))):
        raise ValueError('inconsistent ring shapes')
    active = constraint_valid & valid[:, chains].all(axis=2) & valid[:, guides].all(axis=2)
    for row in np.flatnonzero(active.any(axis=0)):
        if np.unique(guides[row]).size != guides.shape[1] or np.isin(guides[row], chains[row]).any():
            raise ValueError('guide nodes must be distinct and separate from the chain')
    if ((initial_segment[active] < 0) | (initial_segment[active] >= chains.shape[1] - 1)).any():
        raise ValueError('initial segment out of range')
    bary = weights[active]
    if (not np.isfinite(bary).all() or (bary < 0).any()
            or (abs(bary.sum(axis=1) - 1) > guides.shape[1] * np.finfo(np.float32).eps).any()):
        raise ValueError('expected normalized nonnegative guide weights')
    if not np.isfinite(normal[active]).all() or not np.isfinite(radius[active]).all() or (radius[active] < 0).any():
        raise ValueError('invalid guide geometry')
    if not count:
        return GuideRing(position.copy(), position.copy(), velocity.copy(), initial_segment.astype(np.int32),
                         radius.copy(), normal.copy(), constraint_valid.copy(), initial_segment.astype(np.int32),
                         np.empty((*weights.shape, 3), np.float32))
    data = SimpleNamespace(nenv=count, timestep=np.broadcast_to(timestep, (count, 3)), original_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, radius=radius,
                           normal=normal, weights=weights, initial_segment=initial_segment, particle_valid=valid,
                           constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    predicted, projected, speed, segment, fraction, anchor, hit, cursor, reaction = arrays
    return GuideRing(predicted, projected, speed, segment[..., 0], fraction[..., 0], anchor,
                     hit[..., 0].astype(bool), cursor[..., 0], reaction.reshape(*weights.shape, 3))
