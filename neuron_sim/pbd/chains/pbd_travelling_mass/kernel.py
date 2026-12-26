"""Resident arclength lookup, simultaneous mass transfer and ordered hard distances."""

from itertools import pairwise
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.scheduling.pbd_dynamic_topology.kernel import _equal, _put, _scratch
from neuron_sim.primitives.prim_recip import emit_div, emit_recip, emit_recip_or
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    slots: int
    path: tuple
    endpoints: tuple
    iterations: int


class LoadHistory(NamedTuple):
    nodes: np.ndarray
    shares: np.ndarray


class TravellingMassStep(NamedTuple):
    history: LoadHistory
    withdrawn_momentum: np.ndarray
    added_momentum: np.ndarray
    mass: np.ndarray
    inherited_velocity: np.ndarray
    transfer_impulse: np.ndarray
    projection_impulse: np.ndarray
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


BINDING = Binding('pbd_travelling_mass',
                  ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'fixed', 'valid', 'arc_length',
                   'load_mass', 'load_valid', 'load_velocity', 'prescribed', 'old_nodes', 'old_shares',
                   'rest_length', 'constraint_valid'), ('nodes', 'shares', *TravellingMassStep._fields[1:]))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _scale(cx, vector, factor):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), factor)


def _path_lengths(cx, path, points):
    lengths = cx.temp(len(path) - 1, 1)
    with _scratch(cx):
        delta = conv.gather_static(cx, points, path[1:])
        origin = conv.gather_static(cx, points, path[:-1])
        cx.issue('sub', delta, delta, origin)
        magnitude = cx.binary('abs', delta)
        count = cx.temp(*lengths.shape)
        cx.issue('sum_cols', count, _positive(cx, magnitude))
        cx.issue('sum_cols', lengths, magnitude)
        cx.issue('copy_if', lengths, _normalize(cx, delta), cx.binary('ge', count, 2.))
    return lengths


def _locate(cx, path, points, active):
    fields = cx.fields
    ones = cx.binary('fill', active, 1.)
    cx.issue('copy', active, fields['load_valid'])
    valid = cx.binary('copy', fields['valid'])
    for node in sorted(set(path)):
        cx.issue('mul_rows', active, active, valid.rows(node, 1))
    arc = cx.select(active, fields['arc_length'], 0.)
    load = cx.select(active, fields['load_mass'], 0.)
    lengths = _path_lengths(cx, path, points)
    total = cx.binary('fill', arc, 0.)
    start, length, end = (cx.temp(*arc.shape) for _ in range(3))
    nodes = fields['nodes']
    constant = cx.temp(*arc.shape, nl.int32)
    for index, pair in enumerate(pairwise(path)):
        with _scratch(cx):
            span = cx.binary('mul_rows', ones, lengths.rows(index, 1))
            boundary = cx.binary('add', total, span)
            if index:
                take = _positive(cx, boundary)
                past_start = cx.binary('greater', arc, total)
                if index == len(path) - 2:
                    before = cx.binary('greater', boundary, arc)
                    cx.issue('copy_if', take, past_start, before)
                else:
                    cx.issue('mul', take, take, past_start)
            for target, source in ((start, total), (length, span), (end, boundary)):
                if index:
                    cx.issue('copy_if', target, source, take)
                else:
                    cx.issue('copy', target, source)
            for side, node in enumerate(pair):
                if index:
                    cx.issue('fill', constant, constant, node)
                    cx.issue('copy_if', nodes.cols(side), constant, take)
                else:
                    cx.issue('fill', nodes.cols(side), nodes.cols(side), node)
            cx.issue('copy', total, boundary)
    offset = cx.binary('sub', arc, start)
    safe = cx.select(_positive(cx, length), length, 1.)
    fraction = emit_div(cx, offset, safe)
    zero = cx.binary('fill', arc, 0.)
    cx.issue('copy_if', fraction, zero, cx.binary('lt', fraction, 0.))
    cx.issue('copy_if', fraction, ones, cx.binary('ge', fraction, 1.))
    cx.issue('copy_if', ones, fraction, cx.binary('greater', end, arc))
    fraction = cx.select(_positive(cx, total), ones, 0.)
    cx.issue('copy_if', fraction, zero, cx.binary('le', arc, 0.))
    complement = cx.binary('fill', arc, 1.)
    cx.issue('sub', complement, complement, fraction)
    for side, weight in enumerate((complement, fraction)):
        cx.issue('mul', fields['shares'].cols(side), load, weight)


def _reduce_slots(cx, dest, values):
    for slot in range(values.shape[0]):
        for side in range(2):
            cx.issue('add', dest, dest, values.rows(slot, 1).cols(side))


def _withdraw(cx, base, speed, incoming, active):
    fields = cx.fields
    old = fields['old_shares']
    ids = cx.binary('copy', fields['old_nodes'])
    withdrawn = fields['withdrawn_momentum']
    cx.issue('fill', withdrawn, withdrawn, 0.)
    for node in range(base.shape[0]):
        with _scratch(cx):
            part = cx.select(_equal(cx, ids, node), old, 0.)
            current = base.rows(node, 1)
            removed = cx.binary('fill', current, 0.)
            _reduce_slots(cx, removed, part)
            cx.issue('sub', current, current, removed)
            for side in range(2):
                for axis in range(3):
                    term = cx.binary('mul_rows', part.cols(side), speed.rows(node, 1).cols(axis))
                    dest = withdrawn.cols(axis)
                    cx.issue('add', dest, dest, term)
                    cx.release(term)
    previous = cx.binary('add', old.cols(0), old.cols(1))
    inverse = emit_recip_or(cx, previous, _positive(cx, previous), 0.)
    cx.issue('copy', incoming, withdrawn)
    _scale(cx, incoming, inverse)
    prescribed = cx.binary('fill', incoming, 0.)
    _put(cx, prescribed, fields['load_velocity'], active)
    _put(cx, incoming, prescribed, fields['prescribed'])


def _commit(cx, base, speed, incoming, added):
    fields = cx.fields
    shares = fields['shares']
    ids = cx.binary('copy', fields['nodes'])
    momentum = fields['inherited_velocity']
    cx.issue('copy', momentum, speed)
    _scale(cx, momentum, base)
    carried = []
    for side in range(2):
        value = cx.binary('copy', incoming)
        _scale(cx, value, shares.cols(side))
        carried.append(value)
    cx.issue('add', fields['added_momentum'], *carried)
    for node in range(base.shape[0]):
        with _scratch(cx):
            match = _equal(cx, ids, node)
            _reduce_slots(cx, added.rows(node, 1), cx.select(match, shares, 0.))
            terms = []
            for side in range(2):
                term = cx.binary('fill', incoming, 0.)
                _put(cx, term, carried[side], match.cols(side))
                terms.append(term)
            dest = momentum.rows(node, 1)
            for slot in range(incoming.shape[0]):
                for term in terms:
                    cx.issue('add', dest, dest, term.rows(slot, 1))


def _transfer(cx, path, points, dynamic, inverse, occupied):
    fields = cx.fields
    mass = fields['mass']
    base = cx.select(fields['valid'], mass, 0.)
    zero = cx.binary('fill', mass, 0.)
    mobile = _positive(cx, base)
    cx.issue('copy_if', mobile, zero, fields['fixed'])
    speed = cx.binary('fill', points, 0.)
    _put(cx, speed, fields['velocity'], mobile)
    incoming = cx.temp(*fields['load_velocity'].shape)
    active = cx.temp(*fields['load_mass'].shape)
    with _scratch(cx):
        _locate(cx, path, points, active)
    with _scratch(cx):
        _withdraw(cx, base, speed, incoming, active)
    cx.issue('copy', base, cx.select(fields['valid'], base, 0.))
    negative = cx.binary('lt', base, 0.)
    for node in range(base.shape[0]):
        flag = negative.rows(node, 1)
        cx.issue('copy_if', fields['invalid'], flag, flag)
    added = cx.binary('fill', mass, 0.)
    with _scratch(cx):
        _commit(cx, base, speed, incoming, added)
    cx.issue('add', mass, base, added)
    cx.issue('greater', occupied, mass, zero)
    cx.issue('copy', dynamic, occupied)
    cx.issue('copy_if', dynamic, zero, fields['fixed'])
    cx.issue('copy', inverse, emit_recip_or(cx, mass, dynamic, 0.))
    mixed = fields['inherited_velocity']
    reaction = fields['transfer_impulse']
    cx.issue('fill', reaction, reaction, 0.)
    _put(cx, reaction, mixed, fields['fixed'])
    result = cx.binary('copy', mixed)
    _scale(cx, result, inverse)
    cx.issue('fill', mixed, mixed, 0.)
    _put(cx, mixed, speed, dynamic)
    changed = cx.binary('mul', dynamic, _positive(cx, added))
    _put(cx, mixed, result, changed)


def _edge(cx, points, inverse, occupied, edge, pair, inv_dt):
    fields = cx.fields
    left, right = pair
    delta = cx.binary('sub', points.rows(left, 1), points.rows(right, 1))
    length = _normalize(cx, delta)
    weight = cx.binary('add', inverse.rows(left, 1), inverse.rows(right, 1))
    usable = cx.select(fields['constraint_valid'].rows(edge, 1), _positive(cx, weight), 0.)
    for mask in (_positive(cx, length), occupied.rows(left, 1), occupied.rows(right, 1)):
        cx.issue('mul', usable, usable, mask)
    error = cx.binary('sub', fields['rest_length'].rows(edge, 1), length)
    change = emit_div(cx, cx.select(usable, error, 0.), cx.select(usable, weight, 1.))
    _scale(cx, delta, change)
    for node, operation in zip(pair, ('add', 'sub'), strict=True):
        point = points.rows(node, 1)
        move = cx.binary('copy', delta)
        _scale(cx, move, inverse.rows(node, 1))
        updated = cx.binary(operation, point, move)
        cx.issue('copy_if', point, updated, cx.binary('abs', move))
        support = fields['projection_impulse'].rows(node, 1)
        impulse = cx.binary('mul', delta, inv_dt)
        cx.issue(operation, impulse, support, impulse)
        _put(cx, support, impulse, fields['fixed'].rows(node, 1))


def emit(cx, model, constants):
    fields = cx.fields
    original = fields['position']
    invalid = fields['invalid']
    cx.issue('fill', invalid, invalid, 0.)
    points = cx.binary('fill', original, 0.)
    _put(cx, points, original, fields['valid'])
    dynamic, inverse, occupied = (cx.temp(model.particles, 1) for _ in range(3))
    with _scratch(cx):
        _transfer(cx, model.path, points, dynamic, inverse, occupied)
    for edge, (left, right) in enumerate(model.endpoints):
        with _scratch(cx):
            both = cx.binary('mul', occupied.rows(left, 1), occupied.rows(right, 1))
            enabled = cx.select(fields['constraint_valid'].rows(edge, 1), both, 0.)
            rest = cx.select(enabled, fields['rest_length'].rows(edge, 1), 0.)
            good = cx.binary('ge', rest, 0.)
            cx.issue('mul', good, good, cx.binary('lt', rest, float('inf')))
            bad = cx.binary('le', good, 0.)
            cx.issue('copy_if', invalid, bad, bad)
    dt = fields['timestep']
    with _scratch(cx):
        work = cx.binary('mul_rows', fields['acceleration'], dt)
        cx.issue('add', work, work, fields['inherited_velocity'])
        cx.issue('mul_rows', work, work, dt)
        cx.issue('add', work, work, original)
        _put(cx, points, work, dynamic)
        cx.issue('copy', fields['predicted_position'], points)
    inv_dt = emit_recip(cx, dt)
    impulse = fields['projection_impulse']
    cx.issue('fill', impulse, impulse, 0.)
    for _ in range(model.iterations):
        for edge, pair in enumerate(model.endpoints):
            with _scratch(cx):
                _edge(cx, points, inverse, occupied, edge, pair, inv_dt)
    delta = cx.binary('sub', points, original)
    cx.issue('mul_rows', delta, delta, inv_dt)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    _put(cx, velocity, delta, dynamic)
    cx.issue('copy', original, points)
    for tile in (delta, inv_dt, dynamic, inverse, occupied, points):
        cx.release(tile)


def build(m, G=1):
    cx = conv.Context(G)
    slots = max(1, m.slots)
    shapes_by_name = {'timestep': (1, 3), 'mass': (m.particles, 1), 'valid': (m.particles, 1),
                      'fixed': (m.particles, 1), 'load_velocity': (slots, 3), 'withdrawn_momentum': (slots, 3),
                      'added_momentum': (slots, 3), 'constraint_valid': (max(1, len(m.endpoints)), 1),
                      'rest_length': (max(1, len(m.endpoints)), 1)}
    for name in ('arc_length', 'load_mass', 'load_valid', 'prescribed'):
        shapes_by_name[name] = (slots, 1)
    for name in ('nodes', 'shares', 'old_nodes', 'old_shares'):
        shapes_by_name[name] = (slots, 2)
    integers = {'fixed', 'valid', 'load_valid', 'constraint_valid', 'prescribed', 'old_nodes', 'nodes'}
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        shape = shapes_by_name.get(name, (m.particles, 3))
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    cx.fields['invalid'] = cx.temp(1, 1)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = (*BINDING.writes, 'invalid')
    outputs = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def frame(timestep, position, velocity, acceleration, mass, fixed, valid, arc_length, load_mass, load_valid,
              load_velocity, prescribed, old_nodes, old_shares, rest_length, constraint_valid):
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, mass, fixed, valid, arc_length, load_mass, load_valid,
                load_velocity, prescribed, old_nodes, old_shares, rest_length, constraint_valid)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=tiles[index], src=arg)
        conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:len(dtypes)], dtypes, output_names=names)


def bind(timestep, position, velocity, acceleration, mass, fixed, valid, path, arc_length, load_mass, load_valid,
         endpoints, rest_length, constraint_valid, iterations, *, load_velocity=None, history=None):
    nenv, particles = mass.shape
    slots = load_mass.shape[1]
    path = np.asarray(path)
    if path.ndim != 1 or len(path) < 2 or endpoints.shape != (len(endpoints), 2):
        raise ValueError('expected a shared path and distance pairs')
    for indices in (path, endpoints):
        if indices.dtype.kind not in 'iu' or (indices < 0).any() or (indices >= particles).any():
            raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    loads = (nenv, slots)
    edges = (nenv, len(endpoints))
    for mask, shape in ((valid, mass.shape), (fixed, mass.shape), (load_valid, loads), (constraint_valid, edges)):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError('expected boolean masks')
    prescribed = np.full(loads, load_velocity is not None, bool)
    if load_velocity is None:
        load_velocity = np.zeros((*loads, 3), np.float32)
    if history is None:
        history = LoadHistory(np.zeros((*loads, 2), np.int32), np.zeros((*loads, 2), np.float32))
    old_nodes, old_shares = history
    if (old_nodes.shape != (*loads, 2) or old_nodes.dtype.kind not in 'iu' or (old_nodes < 0).any()
            or (old_nodes >= particles).any() or (old_shares < 0).any() or not np.isfinite(old_shares).all()):
        raise ValueError('invalid history')
    for array, shape in ((position, (*mass.shape, 3)), (velocity, position.shape), (acceleration, position.shape),
                         (mass, mass.shape), (arc_length, loads), (load_mass, loads), (load_velocity, (*loads, 3)),
                         (old_shares, old_nodes.shape), (rest_length, edges)):
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError('expected matching float32 arrays')
    if (mass[valid] < 0).any() or not np.isfinite(mass[valid]).all():
        raise ValueError('invalid node mass')
    bad = load_valid & ((load_mass < 0) | ~np.isfinite(load_mass) | ~np.isfinite(arc_length)
                        | ~np.isfinite(load_velocity).all(axis=2))
    if bad.any() and valid[bad.any(axis=1)][:, path].all(axis=1).any():
        raise ValueError('invalid active load')
    model = Model(particles, slots, tuple(path.tolist()), tuple(map(tuple, endpoints.tolist())), int(iterations))
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, mass=mass, fixed=fixed, valid=valid, arc_length=arc_length,
                           load_mass=load_mass, load_valid=load_valid, load_velocity=load_velocity,
                           prescribed=prescribed, old_nodes=old_nodes, old_shares=old_shares, rest_length=rest_length,
                           constraint_valid=constraint_valid)
    for name in BINDING.reads[7:]:
        array = getattr(data, name)
        if not array.shape[1]:
            setattr(data, name, np.zeros((nenv, 1, *array.shape[2:]), array.dtype))
    return model, data


def unpack(batches, nenv, slots, index_dtype):
    nodes, shares, withdrawn, added, mass, *vectors, invalid = (
        np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True))
    if invalid.any():
        raise ValueError('old shares exceed node mass or invalid active rest length')
    history = LoadHistory(nodes[:, :slots].astype(index_dtype), shares[:, :slots])
    return TravellingMassStep(history, withdrawn[:, :slots], added[:, :slots], mass[..., 0], *vectors)


def pbd_travelling_mass(timestep, position, velocity, acceleration, mass, fixed, valid, path, arc_length, load_mass,
                        load_valid, endpoints, rest_length, constraint_valid, iterations, *, load_velocity=None,
                        history=None):
    model, data = bind(timestep, position, velocity, acceleration, mass, fixed, valid, path, arc_length, load_mass,
                       load_valid, endpoints, rest_length, constraint_valid, iterations, load_velocity=load_velocity,
                       history=history)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return unpack(batches, data.nenv, model.slots, np.asarray(path).dtype)
