"""Fused moving-boundary SPH and sequential compliant distance projection."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'sph_pbd_exchange',
    ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'position', 'velocity', 'inv_mass', 'node_valid',
     'weights', 'boundary_mass', 'boundary_valid', 'pair', 'pair_valid', 'reference_density',
     'pressure_coefficient', 'rest_length', 'compliance', 'constraint_valid'),
    ('boundary_pos', 'boundary_vel', 'increment', 'density', 'pressure', 'pressure_force', 'viscous_force',
     'reaction', 'node_force', 'pos', 'vel', 'bad_mass', 'predicted_position', 'position', 'velocity', 'multiplier'),
)


def _row(tile, index):
    return tile.rows(int(index), 1)


def _sum(cx, terms):
    total, *others = terms
    for term in others:
        total = cx.binary('add', total, term)
    return total


def _norm(cx, delta):
    squared = _sum(cx, (cx.binary('mul', value) for value in delta))
    positive = cx.binary('greater', squared, cx.binary('fill', squared, 0.))
    inverse = emit_rsqrt(cx, cx.select(positive, squared, 1.))
    return squared, cx.binary('mul', squared, inverse), inverse, positive


def _routes(cx, indices, count):
    ids = cx.binary('copy', indices)
    return [cx.binary('mul', cx.binary('ge', ids, float(index)), cx.binary('le', ids, float(index)))
            for index in range(count)]


def _gather(cx, routes, values):
    count = routes[0].shape[0]
    result = cx.binary('fill', routes[0], 0.)
    expanded = cx.temp(count, 1)
    for index, route in enumerate(routes):
        for slot in range(count):
            cx.issue('copy', _row(expanded, slot), _row(values, index))
        cx.issue('copy_if', result, expanded, route)
    cx.release(expanded)
    return result


def _scatter(cx, routes, values, target):
    for index, route in enumerate(routes):
        terms = cx.select(route, values, 0.)
        dest = _row(target, index)
        cx.issue('fill', dest, dest, 0.)
        for slot in range(terms.shape[0]):
            cx.issue('add', dest, dest, _row(terms, slot))
        cx.release(terms)


def _surface(cx, model, out, moving):
    fields = cx.fields
    active = cx.binary('copy', fields['boundary_valid'])
    for sample, triangle in enumerate(model.bindings):
        enabled = _row(active, sample)
        for node in triangle:
            cx.issue('mul', enabled, enabled, _row(fields['node_valid'], node))
        for source, target in [('position', 'boundary_pos'), ('velocity', 'boundary_vel')]:
            for axis in range(3):
                terms = []
                for corner, node in enumerate(triangle):
                    value = _row(fields[source], node).cols(axis)
                    if source == 'velocity':
                        value = cx.select(_row(moving, node), value, 0.)
                    terms.append(cx.binary('mul', value, _row(fields['weights'], sample).cols(corner)))
                dest = _row(out[target], sample).cols(axis)
                cx.issue('fill', dest, dest, 0.)
                cx.issue('copy_if', dest, _sum(cx, terms), enabled)
    return active


def _exchange(cx, model, out, fluid, active):
    fields, op = cx.fields, cx.binary
    particles = _routes(cx, fields['pair'].cols(0), fluid.shape[0])
    samples = _routes(cx, fields['pair'].cols(1), active.shape[0])

    def particle(tile):
        return _gather(cx, particles, tile)

    def sample(tile):
        return _gather(cx, samples, tile)

    radius = np.float32(model.smoothing_length)
    radius2 = radius * radius
    scale = np.float32(315 / (64 * pi)) / (radius2 * radius)
    delta = [op('sub', particle(fields['pos'].cols(axis)), sample(out['boundary_pos'].cols(axis)))
             for axis in range(3)]
    squared, distance, _, _ = _norm(cx, delta)
    enabled = op('mul', particle(fluid), sample(active))
    enabled = cx.select(fields['pair_valid'], op('mul', enabled, op('lt', squared, float(radius2))), 0.)
    factor = op('offset', op('scale', squared, float(-1 / radius2)), 1.)
    weight = op('scale', op('mul', op('mul', factor), factor), float(scale))
    effective = sample(fields['boundary_mass'])
    _scatter(cx, particles, cx.select(enabled, op('mul', effective, weight), 0.), out['increment'])
    cx.issue('add', out['density'], cx.select(fluid, fields['fluid_density'], 0.), out['increment'])
    eos = op('mul', op('sub', out['density'], fields['reference_density']), fields['pressure_coefficient'])
    cx.issue('copy', out['pressure'], cx.select(fluid, eos, 0.))
    rho = cx.select(enabled, particle(out['density']), 1.)
    inverse = emit_recip(cx, rho)
    mass = cx.select(enabled, particle(fields['mass']), 0.)
    gradient = op('mul', op('scale', factor, float(-6 * scale / radius2)), factor)
    symmetric = op('mul', op('scale', particle(out['pressure']), 2.), emit_recip(cx, op('mul', rho)))
    strength = op('mul', op('mul', op('neg', mass), effective), symmetric)
    laplace = op('scale', op('offset', op('neg', distance), float(radius)), float(np.float32(45 / pi) / radius**6))
    volumes = op('mul', op('mul', mass, inverse), op('mul', effective, inverse))
    drag = op('mul', op('scale', volumes, float(model.viscosity)), laplace)
    for axis in range(3):
        slip = op('sub', sample(out['boundary_vel'].cols(axis)), particle(fields['vel'].cols(axis)))
        normal = cx.select(enabled, op('mul', strength, op('mul', gradient, delta[axis])), 0.)
        viscous = cx.select(enabled, op('mul', drag, slip), 0.)
        _scatter(cx, particles, normal, out['pressure_force'].cols(axis))
        _scatter(cx, particles, viscous, out['viscous_force'].cols(axis))
        _scatter(cx, samples, op('neg', op('add', normal, viscous)), out['reaction'].cols(axis))


def _nodes(cx, model, out, active, moving, step):
    fields, op = cx.fields, cx.binary
    force, projected = out['node_force'], out['position']
    cx.issue('fill', force, force, 0.)
    for sample, triangle in enumerate(model.bindings):
        for corner, node in enumerate(triangle):
            weight = cx.select(_row(active, sample), _row(fields['weights'], sample).cols(corner), 0.)
            for axis in range(3):
                dest = _row(force, node).cols(axis)
                cx.issue('add', dest, dest, op('mul', weight, _row(out['reaction'], sample).cols(axis)))
    for axis in range(3):
        acceleration = op('mul', force.cols(axis), fields['inv_mass'])
        speed = op('add', fields['velocity'].cols(axis), op('scale', acceleration, step))
        initial = fields['position'].cols(axis)
        predicted = cx.select(moving, op('add', initial, op('scale', speed, step)), initial)
        cx.issue('copy', out['predicted_position'].cols(axis), cx.select(fields['node_valid'], predicted, 0.))
    cx.issue('copy', projected, out['predicted_position'])
    multiplier = out['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    edges = []
    for edge, (left, right) in enumerate(model.endpoints):
        weights = [_row(fields['inv_mass'], node) for node in (left, right)]
        valid = op('mul', _row(fields['node_valid'], left), _row(fields['node_valid'], right))
        total = op('add', *weights)
        movable = op('greater', total, op('fill', total, 0.))
        enabled = cx.select(_row(fields['constraint_valid'], edge), op('mul', valid, movable), 0.)
        alpha = op('scale', _row(fields['compliance'], edge), float(1 / np.float32(step)**2))
        inverse = emit_recip(cx, cx.select(enabled, op('add', total, alpha), 1.))
        edges.append((left, right, weights, enabled, alpha, inverse))
    for _ in range(model.iterations):
        for edge, (left, right, weights, enabled, alpha, inverse) in enumerate(edges):
            delta = op('sub', _row(projected, left), _row(projected, right))
            _, length, unit, positive = _norm(cx, [delta.cols(axis) for axis in range(3)])
            solve = op('mul', enabled, positive)
            lagrange = _row(multiplier, edge)
            residual = op('add', op('sub', length, _row(fields['rest_length'], edge)), op('mul', alpha, lagrange))
            change = cx.select(solve, op('mul', op('neg', residual), inverse), 0.)
            cx.issue('add', lagrange, lagrange, change)
            for axis in range(3):
                correction = op('mul', change, op('mul', delta.cols(axis), unit))
                for node, weight, sign in zip((left, right), weights, ('add', 'sub'), strict=True):
                    dest = _row(projected, node).cols(axis)
                    update = op(sign, dest, op('mul', weight, correction))
                    cx.issue('copy_if', dest, update, op('mul', solve, _row(moving, node)))
    speed = op('scale', op('sub', projected, fields['position']), float(1 / np.float32(step)))
    for axis in range(3):
        cx.issue('copy', out['velocity'].cols(axis), cx.select(moving, speed.cols(axis), 0.))


def emit(cx, model, out):
    fields, op = cx.fields, cx.binary
    step = float(np.float32(model.timestep))
    for name in ('valid', 'node_valid'):
        fields[name] = op('copy', fields[name])
    mass = fields['mass']
    positive = op('greater', mass, op('fill', mass, 0.))
    finite = op('le', mass, float(np.finfo(np.float32).max))
    fluid = op('mul', fields['valid'], op('mul', positive, finite))
    cx.issue('copy', out['bad_mass'], op('sub', fields['valid'], fluid))
    mobility = fields['inv_mass']
    moving = op('mul', fields['node_valid'], op('greater', mobility, op('fill', mobility, 0.)))
    active = _surface(cx, model, out, moving)
    _exchange(cx, model, out, fluid, active)
    _nodes(cx, model, out, active, moving, step)
    inverse = emit_recip(cx, cx.select(fluid, mass, 1.))
    net = op('add', out['pressure_force'], out['viscous_force'])
    for axis in range(3):
        speed, initial = fields['vel'].cols(axis), fields['pos'].cols(axis)
        updated = op('add', speed, op('scale', op('mul', net.cols(axis), inverse), step))
        cx.issue('copy', out['vel'].cols(axis), cx.select(fluid, updated, speed))
        advanced = op('add', initial, op('scale', updated, step))
        cx.issue('copy', out['pos'].cols(axis), cx.select(fluid, advanced, initial))


def build(model, G=1):
    """Specialize topology, scalar material constants, time step and iteration count."""
    cx = conv.Context(G)
    particles, nodes = model.mass.shape[1], model.inv_mass.shape[1]
    samples, pairs, edges = len(model.bindings), max(1, model.pair.shape[1]), max(1, len(model.endpoints))
    groups = (
        (particles, 3, ('pos', 'vel', 'pressure_force', 'viscous_force')),
        (particles, 1, ('mass', 'fluid_density', 'valid', 'reference_density', 'pressure_coefficient',
                        'increment', 'density', 'pressure', 'bad_mass')),
        (nodes, 3, ('position', 'velocity', 'node_force', 'predicted_position')),
        (nodes, 1, ('inv_mass', 'node_valid')),
        (samples, 3, ('weights', 'boundary_pos', 'boundary_vel', 'reaction')),
        (samples, 1, ('boundary_mass', 'boundary_valid')),
        (pairs, 2, ('pair',)), (pairs, 1, ('pair_valid',)),
        (edges, 1, ('rest_length', 'compliance', 'constraint_valid', 'multiplier')),
    )
    layout = {name: (rows, width) for rows, width, names in groups for name in names}

    def allocate(name):
        integer = name.endswith('valid') or name in ('pair', 'bad_mass')
        return cx.temp(*layout[name], nl.int32 if integer else nl.float32)

    cx.fields.update({name: allocate(name) for name in BINDING.reads})
    out = {name: allocate(name) for name in BINDING.writes}
    emit(cx, model, out)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(tile.slot for tile in out.values())
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(out)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, position, velocity, inv_mass, node_valid, weights,
               boundary_mass, boundary_valid, pair, pair_valid, reference_density, pressure_coefficient,
               rest_length, compliance, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
                                        node_valid, weights, boundary_mass, boundary_valid, pair, pair_valid,
                                        reference_density, pressure_coefficient, rest_length, compliance,
                                        constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], tuple(np.int32 if kind == nl.int32 else np.float32
                                                     for kind in dtypes[:inputs]))


def advance(pos, vel, mass, fluid_density, valid, position, velocity, inv_mass, node_valid,
            bindings, weights, boundary_mass, boundary_valid, pair, pair_valid, smoothing_length,
            reference_density, pressure_coefficient, viscosity, timestep, endpoints, rest_length,
            compliance, constraint_valid, iterations, *, launch=None, G=1):
    """Pack one exchange frame, launching the same leaf for every physical batch."""
    data = SimpleNamespace(**locals(), nenv=len(pos))
    if pos.dtype != np.float32 or position.dtype != np.float32:
        raise TypeError('expected float32 state')
    for name in ('reference_density', 'pressure_coefficient'):
        setattr(data, name, np.broadcast_to(getattr(data, name), mass.shape))
    for name in ('pair', 'pair_valid', 'rest_length', 'compliance', 'constraint_valid'):
        value = getattr(data, name)
        if not value.shape[1]:
            setattr(data, name, np.zeros((len(pos), 1, *value.shape[2:]), value.dtype))
    leaf = build(data, G)
    chunks = {name: [] for name in leaf.writes}
    for args in leaf.batches(data):
        outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, args)
        for name, value in zip(leaf.writes, outputs, strict=True):
            chunks[name].append(value.reshape(128 * G, *value.shape[2:]))
    result = {}
    for name, parts in chunks.items():
        value = np.concatenate(parts)[:len(pos)]
        result[name] = value[..., 0] if value.shape[-1] == 1 else value
    result['multiplier'] = result['multiplier'][:, :len(endpoints)]
    result['bad_mass'] = result['bad_mass'].astype(bool)
    return result
