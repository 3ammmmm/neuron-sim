"""Resident material addressing and ordered particle/cable XPBD sweeps."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.coupling.deformable.cable_pbd_binding.kernel import Nodes, _xyz
from neuron_sim.pbd.core.pbd_compliant_step.kernel import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.coupling.deformable.pbd_cable_anchor.static import BINDING


class Side(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray


class History(NamedTuple):
    dt: np.floating
    particle: np.ndarray
    segment: np.ndarray
    interval: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class AnchorStep(NamedTuple):
    pbd: Side
    cable: Side
    segment: np.ndarray
    weights: np.ndarray
    effective_inv_mass: np.ndarray
    initial_multiplier: np.ndarray
    history: History


_INPUTS = (*Nodes._fields, 'material', 'particle', 'arc_length', 'compliance', 'constraint_valid', 'timestep',
           *('old_' + name for name in History._fields))
_OUTPUTS = ('predicted_position', 'projected_position', 'speed', 'reaction', 'segment', 'weights',
            'effective_inv_mass', 'initial_multiplier', 'timestep', 'particle', 'interval', 'compliance',
            'active', 'multiplier')


def _equal(cx, left, right):
    delta = cx.binary('sub', left, right) if isinstance(right, conv.Tile) else cx.binary('offset', left, -float(right))
    magnitude = cx.binary('abs', delta)
    cx.release(delta)
    cx.issue('le', magnitude, magnitude, 0.)
    return magnitude


def _locate(cx, offset, count, enabled):
    """The last closed, nonzero span wins, even when it crosses a hole."""
    fields = cx.fields
    arc, interval = fields['arc_length'], fields['interval']
    valid = fields['valid'].rows(offset, count)
    ones = cx.binary('fill', arc, 1.)
    previous = cx.binary('fill', arc, 0.)
    seen = cx.binary('fill', arc, 0.)
    segment = cx.binary('fill', arc, -1.)
    for index in range(count):
        current = cx.binary('mul_rows', ones, fields['material'].rows(index, 1))
        present = cx.binary('mul_rows', ones, valid.rows(index, 1))
        if index:
            left = cx.binary('sub', arc, previous)
            right = cx.binary('sub', current, arc)
            up = cx.binary('ge', left, 0.)
            down = cx.binary('le', left, 0.)
            cx.issue('ge', left, right, 0.)
            cx.issue('le', right, right, 0.)
            cx.issue('mul', up, up, left)
            cx.issue('mul', down, down, right)
            cx.issue('add', up, up, down)
            same = _equal(cx, current, previous)
            cx.issue('sub', same, ones, same)
            for mask in (present, seen, enabled, same):
                cx.issue('mul', up, up, mask)
            cx.issue('mul_rows', down, ones, valid.rows(index - 1, 1))
            cx.issue('scale', down, down, float(index))
            cx.issue('offset', down, down, -1.)
            cx.issue('copy_if', segment, down, up)
            cx.issue('copy_if', interval.cols(0), previous, up)
            cx.issue('copy_if', interval.cols(1), current, up)
            for tile in (left, right, up, down, same):
                cx.release(tile)
        cx.issue('copy_if', previous, current, present)
        cx.issue('copy_if', seen, ones, present)
        cx.release(current)
        cx.release(present)
    located = cx.binary('ge', segment, 0.)
    cx.issue('copy', fields['segment'], segment)
    missing = cx.binary('lt', segment, 0.)
    zero = cx.binary('fill', arc, 0.)
    for axis in range(2):
        cx.issue('copy_if', interval.cols(axis), zero, missing)
    span = cx.binary('sub', interval.cols(1), interval.cols(0))
    inverse = emit_recip_or(cx, span, located, 0., seed=_vector_recip, steps=0)
    weights = fields['weights']
    fraction = weights.cols(1)
    safe = cx.select(located, arc, 0.)
    cx.issue('sub', fraction, safe, interval.cols(0))
    cx.issue('mul', fraction, fraction, inverse)
    start = _equal(cx, safe, interval.cols(0))
    cx.issue('copy_if', fraction, zero, start)
    end = _equal(cx, safe, interval.cols(1))
    cx.issue('copy_if', fraction, located, end)
    cx.issue('sub', weights.cols(0), located, fraction)
    return segment, located


def _history(cx, segment, active):
    fields = cx.fields
    keep = cx.binary('mul', active, fields['old_valid'])
    for name, current in (('particle', fields['particle']), ('segment', segment), ('interval', fields['interval']),
                          ('compliance', fields['compliance'])):
        old = fields['old_' + name]
        match = _equal(cx, current, old)
        for axis in range(current.shape[1]):
            cx.issue('mul', keep, keep, match.cols(axis))
        cx.release(match)
    ratio = emit_recip(cx, fields['old_dt'], seed=_vector_recip, steps=0)
    cx.issue('mul', ratio, ratio, fields['timestep'])
    cx.issue('mul', ratio, ratio, ratio)
    initial = fields['initial_multiplier']
    for axis in range(3):
        cx.issue('copy_if', initial.cols(axis), fields['old_multiplier'].cols(axis), keep)
    cx.issue('mul_rows', initial, initial, ratio)
    cx.issue('copy', fields['multiplier'], initial)


def _project(cx, model, inv_square, load):
    particles, cable, anchors, iterations = model
    fields = cx.fields
    op = cx.binary
    enabled = op('fill', fields['arc_length'], 0.)
    particle = op('copy', fields['particle'])
    point_masks = []
    for node in range(particles):
        mask = _equal(cx, particle, node)
        cx.issue('mul_rows', mask, mask, fields['valid'].rows(node, 1))
        cx.issue('add', enabled, enabled, mask)
        point_masks.append(mask)
    cx.issue('mul', enabled, enabled, fields['constraint_valid'])
    segment, located = _locate(cx, particles, cable, enabled)
    weights = fields['weights']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    effective = fields['effective_inv_mass']
    gradients = []
    previous = op('fill', segment, 0.)
    for node in range(cable):
        left = _equal(cx, segment, node)
        coeff = op('mul', left, weights.cols(0))
        cx.issue('mul', previous, previous, weights.cols(1))
        cx.issue('add', coeff, coeff, previous)
        cx.release(previous)
        previous = left
        moving = op('mul_rows', coeff, mass.rows(particles + node, 1))
        cx.issue('mul', moving, moving, coeff)
        cx.issue('add', effective, effective, moving)
        cx.release(moving)
        cx.issue('neg', coeff, coeff)
        gradients.append(coeff)
    if not iterations:
        return
    response = op('copy', effective)
    for node, mask in enumerate(point_masks):
        moving = op('mul_rows', mask, mass.rows(node, 1))
        cx.issue('add', response, response, moving)
        cx.release(moving)
    active = op('greater', response, op('fill', response, 0.))
    cx.issue('mul', active, active, located)
    cx.issue('copy', fields['active'], active)
    _history(cx, segment, active)
    soft = cx.select(active, fields['compliance'], 0.)
    cx.issue('mul_rows', soft, soft, inv_square.cols(0))
    cx.issue('add', response, response, soft)
    inverse = emit_recip_or(cx, response, active, 0., seed=_vector_recip, steps=0)
    alpha, factor = _xyz(cx, soft), _xyz(cx, inverse)
    position = fields['projected_position']
    scratch = cx.temp(*position.shape)
    rows = []
    for row in range(anchors):
        column = cx.temp(particles + cable, 1)
        for index, coeff in enumerate((*point_masks, *gradients)):
            cx.issue('copy', column.rows(index, 1), coeff.rows(row, 1))
        gradient = _xyz(cx, column)
        cx.issue('mul', column, column, mass)
        mobility = _xyz(cx, column)
        cx.release(column)
        current = fields['multiplier'].rows(row, 1)
        rows.append((gradient, mobility, current))
        cx.issue('mul_rows', scratch, mobility, current)
        cx.issue('add', position, position, scratch)
    change = cx.temp(1, 3)
    for _ in range(iterations):
        for row, (gradient, mobility, current) in enumerate(rows):
            cx.issue('mul', scratch, gradient, position)
            cx.issue('copy', change, scratch.rows(particles, 1))
            for node in (*range(particles + 1, particles + cable), *range(particles)):
                cx.issue('add', change, change, scratch.rows(node, 1))
            cx.issue('mul', scratch.rows(0, 1), alpha.rows(row, 1), current)
            cx.issue('add', change, change, scratch.rows(0, 1))
            cx.issue('mul', change, change, factor.rows(row, 1))
            cx.issue('sub', current, current, change)
            cx.issue('mul_rows', scratch, mobility, change)
            cx.issue('sub', position, position, scratch)
    for gradient, _, current in rows:
        cx.issue('mul_rows', scratch, gradient, current)
        cx.issue('add', load, load, scratch)


def emit(cx, model, constants):
    fields = cx.fields
    count = fields['position'].shape[0]
    step = fields['timestep']
    dynamic, fixed = (cx.temp(count, 1, nl.int32) for _ in range(2))
    original, speed = (cx.temp(count, 3) for _ in range(2))
    gravity = cx.binary('fill', step, 0.)
    cx.fields = dict(fields, original_position=original, predicted_velocity=speed, gravity=gravity,
                     dynamic=dynamic, fixed=fixed)
    pbd_predict.emit(cx, count, ())
    cx.fields = fields
    cx.release(speed)
    cx.release(gravity)
    position = fields['projected_position']
    cx.issue('copy', position, fields['predicted_position'])
    load = cx.binary('fill', position, 0.)
    inv_square = emit_recip(cx, cx.binary('mul', step, step), seed=_vector_recip, steps=0)
    for name in ('interval', 'weights', 'effective_inv_mass', 'initial_multiplier', 'active', 'multiplier', 'segment'):
        cx.issue('fill', fields[name], fields[name], 0)
    if model[2]:
        _project(cx, model, inv_square, load)
    for axis in range(3):
        cx.issue('copy_if', position.cols(axis), original.cols(axis), fixed)
    velocity = cx.binary('sub', position, original)
    cx.issue('mul_rows', velocity, velocity, emit_recip(cx, step, seed=_vector_recip, steps=0))
    cx.issue('mul_rows', load, load, inv_square)
    reaction = cx.binary('neg', fields['force'])
    cx.issue('sub', reaction, reaction, load)
    for name, source, mask in (('speed', velocity, dynamic), ('reaction', reaction, fixed)):
        target = fields[name]
        cx.issue('fill', target, target, 0.)
        for axis in range(3):
            cx.issue('copy_if', target.cols(axis), source.cols(axis), mask)


def build(model, G=1):
    """Specialize (particle count, cable node count, anchor count, sweeps)."""
    particles, cable, anchors, iterations = model
    if any(type(value) is not int or value < 0 for value in model) or cable < 2 or not particles:
        raise ValueError('invalid anchor dimensions or sweep count')
    cx = conv.Context(G)
    for name in dict.fromkeys((*_INPUTS, *_OUTPUTS)):
        if name in (*Nodes._fields, *_OUTPUTS[:4]):
            rows = particles + cable
        elif name in ('timestep', 'old_dt'):
            rows = 1
        else:
            rows = cable if name == 'material' else max(1, anchors)
        vector = name in ('position', 'velocity', 'force', 'timestep', 'old_dt', *_OUTPUTS[:4])
        pair = name.endswith('interval') or name == 'weights'
        width = 3 if vector or name.endswith('multiplier') else 2 if pair else 1
        integer = name.endswith(('valid', 'particle', 'segment')) or name == 'active'
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, model, ())
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in _OUTPUTS)
    cx.instructions['DMA'] += len(_INPUTS) + len(outputs)

    @nki.jit
    def kernel(position, velocity, inv_mass, force, valid, material, particle, arc, compliance, enabled, dt,
               old_dt, old_particle, old_segment, old_interval, old_compliance, old_valid, old_multiplier):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, inv_mass, force, valid, material, particle, arc, compliance,
                                       enabled, dt, old_dt, old_particle, old_segment, old_interval, old_compliance,
                                       old_valid, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(_INPUTS)])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(_INPUTS)], types, _INPUTS, _OUTPUTS)


def prepare(pbd, cable, material, particle, arc_length, compliance, constraint_valid, dt, iterations, history=None):
    """Flatten nested ports, preserving every dynamic input across launches."""
    nenv, particles = pbd.inv_mass.shape
    anchors = len(particle)
    shape = (nenv, anchors)
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if particle.ndim != 1 or particle.dtype.kind not in 'iu' or (particle < 0).any() or (particle >= particles).any():
        raise ValueError('invalid particle indices')
    if material.shape != cable.inv_mass.shape or any(field.shape != shape for field in (
            arc_length, compliance, constraint_valid)):
        raise ValueError('invalid anchor dimensions')
    if constraint_valid.dtype != bool or any(value.dtype != np.float32 for value in (arc_length, compliance, material)):
        raise TypeError('expected float32 coordinates and compliance, boolean mask')
    for nodes in (pbd, cable):
        if nodes.valid.dtype != bool or any(value.dtype != np.float32 for value in nodes[:-1]):
            raise TypeError('expected float32 nodes and boolean validity')
        vectors = (nodes.position, nodes.velocity, nodes.force)
        if (nodes.valid.shape != nodes.inv_mass.shape or nodes.valid.shape[0] != nenv
                or any(value.shape != (*nodes.valid.shape, 3) for value in vectors)):
            raise ValueError('invalid node dimensions')
        masses = nodes.inv_mass[nodes.valid]
        if not np.isfinite(masses).all() or (masses < 0).any():
            raise ValueError('invalid inverse masses')
    for grid, valid in zip(material, cable.valid, strict=True):
        knots = grid[valid]
        if len(knots) >= 2 and (not np.isfinite(knots).all() or (
                (knots[1:] < knots[:-1]).any() and (knots[1:] > knots[:-1]).any())):
            raise ValueError('expected monotone finite material coordinates')
    values = compliance[constraint_valid & pbd.valid[:, particle]]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('expected finite nonnegative compliance')
    if history is None:
        history = History(dt, particle, np.zeros(shape, int), np.zeros((*shape, 2), np.float32),
                          compliance, np.zeros(shape, bool), np.zeros((*shape, 3), np.float32))
    if (history.valid.shape != shape or history.valid.dtype != bool or history.particle.shape != particle.shape
            or history.segment.shape != shape or history.interval.shape != (*shape, 2)
            or history.compliance.shape != shape or history.multiplier.shape != (*shape, 3)
            or history.multiplier.dtype != np.float32 or not np.isfinite(history.multiplier[history.valid]).all()):
        raise ValueError('incompatible history')

    def timestep(value, name):
        step = np.asarray(value, np.float32)
        if step.ndim or not np.isfinite(step) or step <= 0:
            raise ValueError(f'expected finite positive {name}')
        return np.broadcast_to(step, (nenv, 3))

    data = {name: np.concatenate((left, right), axis=1)
            for name, left, right in zip(Nodes._fields, pbd, cable, strict=True)}
    data.update(material=material, particle=np.broadcast_to(particle, shape), arc_length=arc_length,
                compliance=compliance, constraint_valid=constraint_valid, timestep=timestep(dt, 'step'),
                old_dt=timestep(history.dt, 'history step'), old_particle=np.broadcast_to(history.particle, shape),
                old_segment=history.segment, old_interval=history.interval, old_compliance=history.compliance,
                old_valid=history.valid, old_multiplier=history.multiplier)
    if not anchors:
        for name, value in data.items():
            if not value.shape[1]:
                data[name] = np.zeros((nenv, 1, *value.shape[2:]), value.dtype)
    return (particles, material.shape[1], anchors, int(iterations)), SimpleNamespace(nenv=nenv, **data)


def execute(kernel, model, data, launch=None):
    particles, _, anchors, _ = model
    launch = kernel.simulate_batch if launch is None else launch
    batches = [launch(*args) for args in kernel.batches(data)]
    arrays = {}
    for name, parts in zip(_OUTPUTS, zip(*batches, strict=True), strict=True):
        array = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
        if name not in _OUTPUTS[:4] and name != 'timestep':
            array = array[:, :anchors]
        arrays[name] = array[..., 0] if array.shape[-1] == 1 else array
    point, line = (Side(*(arrays[name][:, subset] for name in _OUTPUTS[:4]))
                   for subset in (slice(particles), slice(particles, None)))
    segment = arrays['segment'].astype(int)
    history = History(arrays['timestep'][0, 0, 0], arrays['particle'][0].astype(data.particle.dtype), segment.copy(),
                      arrays['interval'], arrays['compliance'], arrays['active'].astype(bool), arrays['multiplier'])
    return AnchorStep(point, line, segment, arrays['weights'], arrays['effective_inv_mass'],
                      arrays['initial_multiplier'], history)


def run(pbd, cable, material, particle, arc_length, compliance, constraint_valid, dt, iterations, history=None):
    model, data = prepare(pbd, cable, material, particle, arc_length, compliance, constraint_valid, dt, iterations,
                          history)
    return execute(build(model), model, data)
