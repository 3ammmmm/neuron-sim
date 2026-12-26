"""Resident float32 PBD projection onto moving particle polylines."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class RailSlider(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    segment: np.ndarray
    parameter: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_rail_slider', ('timestep', 'original_position', 'initial_velocity', 'acceleration',
                  'inv_mass', 'weights', 'compliance', 'valid', 'constraint_valid'), RailSlider._fields)


def _exact_seed(cx, value):
    return cx.binary('recip_exact', value)


class _Visit:
    """Scratch slots live for one ordered constraint visit, not the whole sweep."""

    def __init__(self, cx):
        self.cx = cx
        self.scratch = []

    def keep(self, tile):
        self.scratch.append(tile)
        return tile

    def op(self, name, left, right=None):
        return self.keep(self.cx.binary(name, left, right))

    def dot(self, left, right):
        return self.keep(emit_dot3(self.cx, left, right))

    def select(self, mask, value, default=0.):
        return self.keep(self.cx.select(mask, value, default))

    def scale(self, vector, scalar):
        product = self.keep(self.cx.temp(*vector.shape))
        for axis in range(3):
            self.cx.issue('mul', product.cols(axis), vector.cols(axis), scalar)
        return product

    def closest(self, point, rail, active, readout):
        """Rank projections in local edge coordinates, then read out by actual anchor distance."""
        cx, op = self.cx, self.op
        count = len(rail) - 1
        vertices = self.keep(conv.gather_static(cx, cx.fields['position'], rail))
        start, end = vertices.rows(0, count), vertices.rows(1, count)
        edges = op('sub', end, start)
        points = op('fill', edges, 1.)
        cx.issue('mul_rows', points, points, point)
        squared = self.dot(edges, edges)
        from_start = op('sub', points, start)
        numerator = self.dot(from_start, edges)
        usable = op('greater', squared, op('fill', squared, 0.))
        raw = self.keep(emit_div(cx, numerator, self.select(usable, squared, 1.), seed=_exact_seed, steps=0))
        below, above = op('lt', numerator, 0.), op('greater', numerator, squared)
        fraction = self.select(op('greater', squared, numerator), raw, 1.)
        fraction = self.select(op('ge', numerator, 0.), fraction)
        complement = op('offset', op('neg', fraction), 1.)
        anchors = op('add', self.scale(start, complement), self.scale(end, fraction))
        if readout:
            offsets = op('sub', points, anchors)
            distances = self.dot(offsets, offsets)
        else:
            from_end = op('sub', points, end)
            near_start = op('lt', fraction, .5)
            radius2 = self.select(near_start, self.dot(from_start, from_start), self.dot(from_end, from_end))
            along = self.select(near_start, fraction, complement)
            distances = op('sub', radius2, op('mul', squared, op('mul', along, along)))

        best = op('fill', active, float('inf'))
        index = op('fill', active, -1.)
        first, last = op('copy', index), op('copy', index)
        param = op('fill', active, 0.)
        outside = op('add', below, above)
        selected = [op('fill', active, 0.) for _ in range(3)]
        target, axis = op('fill', point, 0.), op('fill', point, 0.)
        for edge in range(count):
            valid = op('mul', active, usable.rows(edge, 1))
            number = op('fill', active, float(edge))
            cx.issue('copy_if', first, number, op('mul', valid, op('lt', first, 0.)))
            cx.issue('copy_if', last, number, valid)
            distance = distances.rows(edge, 1)
            take = op('mul', valid, op('lt', op('greater', distance, best), 1.))
            cx.issue('copy_if', best, distance, take)
            cx.issue('copy_if', index, number, take)
            cx.issue('copy_if', param, fraction.rows(edge, 1), take)
            for dest, source in zip(selected, (squared, outside, numerator), strict=True):
                cx.issue('copy_if', dest, source.rows(edge, 1), take)
            for dest, source in ((target, anchors), (axis, edges)):
                for component in range(3):
                    cx.issue('copy_if', dest.cols(component), source.rows(edge, 1).cols(component), take)
        length2, beyond, along = selected
        start_stop = op('mul', op('le', op('sub', index, first), 0.), op('le', along, 0.))
        end_stop = op('mul', op('ge', op('sub', index, last), 0.), op('ge', op('sub', along, length2), 0.))
        stop = op('add', start_stop, end_stop)
        bend = op('mul', beyond, op('lt', stop, 1.))
        return index, param, target, axis, length2, stop, bend

    def project(self, row, source, rail, dt2, readout):
        cx, op = self.cx, self.op
        fields = cx.fields
        nodes = (*source, *rail)
        active = op('copy', fields['constraint_valid'].rows(row, 1))
        for node in nodes:
            cx.issue('mul', active, active, fields['valid'].rows(node, 1))
        position = fields['position']
        point = op('fill', position.rows(0, 1), 0.)
        gradients = []
        for slot, node in enumerate(source):
            weight = self.select(active, fields['weights'].rows(row, 1).cols(slot))
            gradients.append(weight)
            cx.issue('add', point, point, self.scale(position.rows(node, 1), weight))
        index, param, target, axis, length2, stop, bend = self.closest(point, rail, active, readout)
        exists = op('ge', index, 0.)
        left, right = op('offset', param, -1.), op('neg', param)
        previous = op('fill', active, 0.)
        for slot in range(len(rail)):
            current = op('mul', op('ge', index, float(slot)), op('lt', index, float(slot + 1)))
            gradients.append(self.select(current, left, self.select(previous, right)))
            previous = current
        response = op('fill', active, 0.)
        mobility = []
        for node, gradient in zip(nodes, gradients, strict=True):
            mass = self.select(exists, fields['inv_mass'].rows(node, 1))
            mobility.append(op('mul', mass, gradient))
            cx.issue('add', response, response, op('mul', mobility[-1], gradient))
        solve = op('greater', response, op('fill', active, 0.))
        if readout:
            for name, value in (('segment', index), ('parameter', param), ('anchor', target),
                                ('no_response', op('lt', solve, 1.))):
                cx.issue('copy', fields[name].rows(row, 1), value)
            return

        inverse = self.keep(emit_rsqrt(cx, self.select(exists, length2, 1.)))
        tangent = self.scale(axis, self.select(op('lt', bend, 1.), inverse))
        offset = op('sub', point, target)
        multiplier = fields['multiplier'].rows(row, 1)
        compliance = self.select(solve, fields['compliance'].rows(row, 1))
        alpha = self.keep(emit_div(cx, compliance, dt2, seed=_exact_seed, steps=0))
        residual = op('add', offset, self.scale(multiplier, alpha))
        negative_normal = op('sub', self.scale(tangent, self.dot(residual, tangent)), residual)
        mass = self.select(solve, response, 1.)
        soft = self.keep(emit_recip(cx, op('add', mass, alpha), seed=_exact_seed, steps=0))
        change = self.scale(negative_normal, self.select(solve, soft))
        cx.issue('add', multiplier, multiplier, change)
        overshoot = self.select(stop, self.dot(offset, tangent))
        limit = self.keep(emit_div(cx, overshoot, mass, seed=_exact_seed, steps=0))
        cx.issue('sub', change, change, self.scale(tangent, self.select(solve, limit)))
        for slot, (node, speed) in enumerate(zip(nodes, mobility, strict=True)):
            if slot >= len(source):
                force = fields['reaction'].rows(row * len(rail) + slot - len(source), 1)
                cx.issue('add', force, force, self.scale(change, gradients[slot]))
            old = position.rows(node, 1)
            updated = op('add', old, self.scale(change, speed))
            moving = op('greater', op('abs', speed), op('fill', speed, 0.))
            for component in range(3):
                cx.issue('copy_if', old.cols(component), updated.cols(component), moving)


def emit(cx, model, constants):
    material, rails, iterations = model
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    unit = cx.binary('greater', mass, zero)
    cx.release(zero)
    gravity = cx.binary('fill', fields['timestep'], 0.)
    cx.fields = dict(fields, position=fields['original_position'], velocity=fields['initial_velocity'],
                     original_position=cx.temp(*fields['position'].shape), inv_mass=unit, gravity=gravity,
                     force=fields['acceleration'], predicted_velocity=cx.temp(*fields['velocity'].shape),
                     dynamic=cx.temp(*mass.shape, nl.int32), fixed=cx.temp(*mass.shape, nl.int32))
    pbd_predict.emit(cx, None, ())
    for name in ('original_position', 'inv_mass', 'gravity', 'predicted_velocity', 'dynamic', 'fixed'):
        cx.release(cx.fields[name])
    cx.fields = fields
    cx.issue('copy', fields['position'], fields['predicted_position'])
    for name in ('multiplier', 'reaction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    dt2 = cx.binary('mul', fields['timestep'], fields['timestep'])
    for sweep in range(iterations + 1):
        for row, (source, rail) in enumerate(zip(material, rails, strict=True)):
            visit = _Visit(cx)
            visit.project(row, source, rail, dt2.cols(0), sweep == iterations)
            for tile in visit.scratch:
                cx.release(tile)
    reaction = fields['reaction']
    inverse = emit_recip(cx, dt2, seed=_exact_seed, steps=0)
    cx.issue('mul_rows', reaction, reaction, inverse)
    cx.release(inverse)
    cx.release(dt2)
    cx.fields = dict(fields, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, None, ())
    cx.fields = fields


def build(nparticle, material, rails, iterations, G=1):
    material, rails = np.asarray(material), np.asarray(rails)
    for indices, minimum in ((material, 1), (rails, 2)):
        if (indices.ndim != 2 or indices.shape[1] < minimum or indices.dtype.kind not in 'iu'
                or (indices < 0).any() or (indices >= nparticle).any()):
            raise ValueError('invalid particle indices')
    if len(material) != len(rails) or not len(rails):
        raise ValueError('expected matching nonempty constraint rows')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    rows = len(rails)
    cx = conv.Context(G)
    shapes_by_name = dict(timestep=(1, 3), inv_mass=(nparticle, 1), valid=(nparticle, 1),
                          weights=material.shape, compliance=(rows, 1), constraint_valid=(rows, 1),
                          segment=(rows, 1), parameter=(rows, 1), anchor=(rows, 3), multiplier=(rows, 3),
                          reaction=(rails.size, 3), no_response=(rows, 1))
    for name in (*BINDING.reads, *BINDING.writes):
        integer = name in ('valid', 'constraint_valid', 'segment', 'no_response')
        cx.fields[name] = cx.temp(*shapes_by_name.get(name, (nparticle, 3)), nl.int32 if integer else nl.float32)
    emit(cx, (material.tolist(), rails.tolist(), int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def slider_kernel(timestep, original_position, initial_velocity, acceleration, inv_mass, weights,
                      compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       weights, compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       slider_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,) * 2)


def pbd_rail_slider(timestep, position, velocity, acceleration, inv_mass, weights, compliance,
                    material, rails, valid, constraint_valid, iterations):
    """Validate the standalone array ports and simulate one fused launch per physical batch."""
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, weights, compliance)):
        raise TypeError('kernel simulation requires float32 inputs')
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean validity masks')
    nenv, particles = valid.shape
    if inv_mass.shape != valid.shape or not (np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)).all():
        raise ValueError('expected finite nonnegative inverse masses for valid particles')
    if any(array.shape != (nenv, particles, 3) for array in (position, velocity, acceleration)):
        raise ValueError('expected matching particle vectors')
    kernel = build(particles, material, rails, iterations)
    shape = (nenv, len(rails))
    if weights.shape != (nenv, *material.shape) or compliance.shape != shape or constraint_valid.shape != shape:
        raise ValueError('inconsistent constraint shapes')
    if not nenv:
        return RailSlider(position.copy(), position.copy(), velocity.copy(), np.empty(shape, np.int32),
                          compliance.copy(), np.empty((*shape, 3), np.float32), np.empty((*shape, 3), np.float32),
                          np.empty((nenv, *rails.shape, 3), np.float32), constraint_valid.copy())
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(timestep, (nenv, 3)),
                           original_position=position, initial_velocity=velocity, acceleration=acceleration,
                           inv_mass=inv_mass, weights=weights, compliance=compliance, valid=valid,
                           constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True)]
    predicted, projected, speed, segment, param, anchor, multiplier, reaction, no_response = arrays
    return RailSlider(predicted, projected, speed, segment[..., 0], param[..., 0], anchor, multiplier,
                      reaction.reshape(nenv, *rails.shape, 3), no_response[..., 0].astype(bool))
