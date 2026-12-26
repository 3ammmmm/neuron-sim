"""Fused particle/surface exchange and cloth/cable advance on resident tiles."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_cloth_cable_step', (
    'pos', 'vel', 'mass', 'fluid_density', 'valid', 'node_pos', 'node_vel', 'node_mass', 'fixed',
    'barycentric', 'surface_density', 'smoothing_length', 'reference_density', 'pressure_coefficient',
    'viscosity', 'dt', 'cable_pos', 'cable_vel', 'cable_mass', 'weights', 'coordinate', 'stiffness',
    'damping', 'cable_fixed', 'active',
), (
    'sample_pos', 'sample_vel', 'sample_area', 'sample_reaction', 'density_increment', 'density',
    'pressure', 'pressure_force', 'viscosity_force', 'force', 'pos', 'vel', 'bad_mass', 'node_force',
    'fixed_reaction', 'node_pos', 'node_vel', 'face_force', 'predicted_vel', 'seam_force', 'seam_impulse',
    'cloth_point_vel', 'cable_point_vel', 'cable_force', 'cable_reaction', 'cable_pos', 'cable_vel',
    'momentum_change', 'support_impulse',
))
_MASKS = {'fixed', 'valid', 'active', 'cable_fixed', 'bad_mass'}


@dataclass(frozen=True)
class Topology:
    particles: int
    cloth: int
    cable: int
    triangles: tuple
    sample_face: tuple
    bindings: tuple

    def shapes(self):
        shapes = {}
        for count, scalars, vectors in (
            (self.particles, 'mass fluid_density valid reference_density pressure_coefficient density_increment '
             'density pressure bad_mass', 'pos vel pressure_force viscosity_force force'),
            (self.cloth, 'node_mass fixed', 'node_pos node_vel node_force fixed_reaction face_force '
             'predicted_vel seam_force'),
            (self.cable, 'cable_mass cable_fixed', 'cable_pos cable_vel cable_force cable_reaction'),
            (len(self.sample_face), 'sample_area', 'barycentric sample_pos sample_vel sample_reaction'),
            (len(self.bindings), 'coordinate stiffness damping active', 'weights seam_impulse '
             'cloth_point_vel cable_point_vel'),
        ):
            shapes.update(dict.fromkeys(scalars.split(), (count,)))
            shapes.update(dict.fromkeys(vectors.split(), (count, 3)))
        shapes.update(dict.fromkeys(('dt', 'surface_density', 'smoothing_length', 'viscosity'), ()))
        return dict(shapes, momentum_change=(3, 3), support_impulse=(3,))


def emit(cx, model, constants=()):
    fields = cx.fields
    binary = cx.binary
    step = fields['dt']
    zero = binary('fill', step, 0.)
    one = binary('fill', step, 1.)
    origin = cx.temp(1, 3)
    cx.issue('fill', origin, origin, 0.)

    def row(name, index):
        return fields[name].rows(index, 1)

    def put(name, index, value):
        cx.issue('copy', row(name, index), value)

    def mul(left, right):
        return binary('mul', left, right)

    def sub(left, right):
        return binary('sub', left, right)

    def add(left, right):
        return binary('add', left, right)

    def scale(vector, factor):
        result = cx.temp(1, 3)
        for axis in range(3):
            cx.issue('mul', result.cols(axis), vector.cols(axis), factor)
        return result

    def choose(mask, vector, fallback=origin):
        result = binary('copy', fallback)
        for axis in range(3):
            cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
        return result

    def norm2(vector):
        squares = mul(vector, vector)
        return add(add(squares.cols(0), squares.cols(1)), squares.cols(2))

    def root(square):
        safe = cx.select(binary('greater', square, zero), square, 1.)
        return mul(square, emit_rsqrt(cx, safe))

    def interpolate(name, indices, weights):
        terms = [scale(row(name, index), weight) for index, weight in zip(indices, weights, strict=True)]
        return add(add(*terms[:2]), terms[2]) if len(terms) == 3 else add(*terms)

    def scatter(name, indices, weights, load):
        for index, weight in zip(indices, weights, strict=True):
            target = row(name, index)
            cx.issue('add', target, target, scale(load, weight))

    def kick(speed, force, inverse):
        return add(speed, scale(scale(force, inverse), step))

    for name in ('face_force', 'seam_force', 'cable_force', 'sample_reaction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    for index in range(model.cloth):
        put('predicted_vel', index, choose(row('fixed', index), origin, row('node_vel', index)))

    areas = {}
    samples = []
    for sample, face in enumerate(model.sample_face):
        nodes = model.triangles[face]
        if face not in areas:
            first, second, third = (row('node_pos', node) for node in nodes)
            left, right = sub(second, first), sub(third, first)
            cross = cx.temp(1, 3)
            for axis in range(3):
                start, end = (axis + 1) % 3, (axis + 2) % 3
                cx.issue('sub', cross.cols(axis), mul(left.cols(start), right.cols(end)),
                         mul(left.cols(end), right.cols(start)))
            areas[face] = binary('scale', root(norm2(cross)), .5 / model.sample_face.count(face))
        weights = tuple(row('barycentric', sample).cols(axis) for axis in range(3))
        put('sample_area', sample, areas[face])
        put('sample_pos', sample, interpolate('node_pos', nodes, weights))
        put('sample_vel', sample, interpolate('predicted_vel', nodes, weights))
        samples.append((nodes, weights, mul(areas[face], fields['surface_density'])))

    radius = fields['smoothing_length']
    radius2 = mul(radius, radius)
    inverse2 = emit_recip(cx, radius2)
    radius3 = mul(radius2, radius)
    poly = binary('scale', emit_recip(cx, radius3), 315 / (64 * np.pi))
    gradient = mul(binary('scale', poly, -6.), inverse2)
    laplace = binary('scale', emit_recip(cx, mul(radius3, radius3)), 45 / np.pi)
    moving = binary('greater', binary('abs', step), zero)
    net = origin
    for particle in range(model.particles):
        mass = row('mass', particle)
        positive = mul(binary('greater', mass, zero), binary('lt', mass, float('inf')))
        valid = row('valid', particle)
        enabled = cx.select(valid, positive, 0.)
        put('bad_mass', particle, cx.select(valid, sub(one, positive), 0.))
        mass = cx.select(enabled, mass, 1.)
        position, speed = row('pos', particle), row('vel', particle)
        increment = zero
        pairs = []
        for sample, (_, _, wall_mass) in enumerate(samples):
            offset = sub(position, row('sample_pos', sample))
            square = norm2(offset)
            inside = mul(enabled, mul(binary('greater', radius2, square), binary('greater', wall_mass, zero)))
            factor = cx.select(inside, sub(one, mul(square, inverse2)), 0.)
            weight = mul(poly, mul(mul(factor, factor), factor))
            increment = add(increment, mul(wall_mass, weight))
            pairs.append((inside, offset, square, factor, wall_mass))
        density = add(cx.select(enabled, row('fluid_density', particle), 0.), increment)
        pressure = cx.select(enabled, mul(row('pressure_coefficient', particle),
                                         sub(density, row('reference_density', particle))), 0.)
        put('density_increment', particle, increment)
        put('density', particle, density)
        put('pressure', particle, pressure)
        safe = cx.select(binary('greater', density, zero), density, 1.)
        inverse = emit_recip(cx, safe)
        stress = mul(add(pressure, pressure), emit_recip(cx, mul(safe, safe)))
        normal, drag = origin, origin
        for sample, (inside, offset, square, factor, wall_mass) in enumerate(pairs):
            strength = mul(mul(binary('neg', mass), wall_mass), stress)
            grad = scale(offset, mul(mul(gradient, factor), factor))
            push = choose(inside, scale(grad, strength))
            volumes = mul(mul(mass, inverse), mul(wall_mass, inverse))
            visc = mul(mul(fields['viscosity'], volumes), mul(laplace, sub(radius, root(square))))
            pull = choose(inside, scale(sub(row('sample_vel', sample), speed), visc))
            normal, drag = add(normal, push), add(drag, pull)
            reaction = row('sample_reaction', sample)
            cx.issue('sub', reaction, reaction, add(push, pull))
        force = add(normal, drag)
        net = add(net, force)
        put('pressure_force', particle, normal)
        put('viscosity_force', particle, drag)
        put('force', particle, force)
        advance = mul(enabled, moving)
        updated = kick(speed, force, emit_recip(cx, mass))
        put('vel', particle, choose(advance, updated, speed))
        put('pos', particle, choose(advance, add(position, scale(updated, step)), position))
    put('momentum_change', 0, scale(net, step))

    for sample, (nodes, weights, _) in enumerate(samples):
        scatter('face_force', nodes, weights, row('sample_reaction', sample))
    inverses = []
    for index in range(model.cloth):
        fixed = row('fixed', index)
        inverse = emit_recip(cx, cx.select(fixed, one, row('node_mass', index)))
        inverses.append(inverse)
        prediction = kick(row('node_vel', index), row('face_force', index), inverse)
        put('predicted_vel', index, choose(fixed, origin, prediction))

    for link, binding in enumerate(model.bindings):
        active = row('active', link)
        nodes, ends = binding[:3], binding[3:]
        weights = tuple(cx.select(active, row('weights', link).cols(axis), 0.) for axis in range(3))
        fraction = cx.select(active, row('coordinate', link), 0.)
        basis = (sub(one, fraction), fraction)
        cloth_speed = choose(active, interpolate('predicted_vel', nodes, weights))
        cable_speed = choose(active, interpolate('cable_vel', ends, basis))
        gap = sub(interpolate('cable_pos', ends, basis), interpolate('node_pos', nodes, weights))
        load = choose(active, add(scale(gap, row('stiffness', link)),
                                  scale(sub(cable_speed, cloth_speed), row('damping', link))))
        put('cloth_point_vel', link, cloth_speed)
        put('cable_point_vel', link, cable_speed)
        put('seam_impulse', link, scale(load, step))
        scatter('seam_force', nodes, weights, load)
        scatter('cable_force', ends, basis, binary('neg', load))

    supports = []
    for side, count in enumerate((model.cloth, model.cable), 1):
        net, support = origin, origin
        for index in range(count):
            if side == 1:
                fixed, inverse = row('fixed', index), inverses[index]
                position, speed = row('node_pos', index), row('predicted_vel', index)
                force = row('seam_force', index)
                total = add(row('face_force', index), force)
                put('node_force', index, total)
                prefix, reaction_name = 'node_', 'fixed_reaction'
            else:
                fixed = row('cable_fixed', index)
                inverse = emit_recip(cx, cx.select(fixed, one, row('cable_mass', index)))
                position, speed = row('cable_pos', index), row('cable_vel', index)
                force = total = row('cable_force', index)
                prefix, reaction_name = 'cable_', 'cable_reaction'
            reaction = choose(fixed, binary('neg', total))
            put(reaction_name, index, reaction)
            support = add(support, reaction)
            net = add(net, add(total, reaction))
            advance = cx.select(fixed, zero, moving)
            updated = kick(speed, force, inverse)
            put(prefix + 'vel', index, choose(advance, updated, speed))
            put(prefix + 'pos', index, choose(advance, add(position, scale(updated, step)), position))
        put('momentum_change', side, scale(net, step))
        supports.append(support)
    put('support_impulse', 0, scale(add(*supports), step))


def build(m, G=1):
    cx = _conv.Context(G)
    layout = m.shapes()
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        shape = layout[name]
        rows = shape[0] if shape and name != 'support_impulse' else 1
        width = 3 if len(shape) == 2 or name == 'support_impulse' else 1
        cx.fields[name] = cx.temp(max(1, rows), width, nl.int32 if name in _MASKS else nl.float32)
        if not rows and name in BINDING.writes:
            cx.issue('fill', cx.fields[name], cx.fields[name], 0.)
    emit(cx, m)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, barycentric,
               surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
               cable_pos, cable_vel, cable_mass, weights, coordinate, stiffness, damping, cable_fixed, active):
        args = (pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, barycentric,
                surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
                cable_pos, cable_vel, cable_mass, weights, coordinate, stiffness, damping, cable_fixed, active)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], dtypes)


def prepare(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
            triangles, sample_face, barycentric, surface_density, smoothing_length,
            reference_density, pressure_coefficient, viscosity, dt, *, cable_pos, cable_vel,
            cable_mass, bindings, weights, coordinate, stiffness, damping, cable_fixed=False, active=True):
    values = locals()
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise TypeError('expected float32 pos (env, particle, 3)')
    count, particles = pos.shape[:2]
    cloth, cable = node_pos.shape[1], cable_pos.shape[1]
    triangles, sample_face, bindings = map(np.asarray, (triangles, sample_face, bindings))
    for table, shape in ((triangles, (3,)), (sample_face, ()), (bindings, (5,))):
        if table.ndim != len(shape) + 1 or table.shape[1:] != shape or table.dtype.kind not in 'iu':
            raise ValueError('invalid topology')
    triangles = tuple(map(tuple, triangles.tolist()))
    sample_face = tuple(sample_face.tolist())
    if (any(not 0 <= node < cloth for face in triangles for node in face)
            or any(not 0 <= face < len(triangles) for face in sample_face)):
        raise IndexError('invalid surface index')
    links = []
    limits = (cloth, cloth, cloth, cable, cable)
    enabled = np.broadcast_to(active, (count, len(bindings)))
    for index, link in enumerate(bindings.tolist()):
        if any(not 0 <= node < limit for node, limit in zip(link, limits, strict=True)):
            if any(enabled[:, index]):
                raise IndexError('active binding index out of range')
            link = (0, 0, 0, 0, 0)
        links.append(tuple(link))
    model = Topology(particles, cloth, cable, triangles, sample_face, tuple(links))
    data = SimpleNamespace(nenv=count)
    layout = model.shapes()
    for name in BINDING.reads:
        shape = layout[name]
        array = np.broadcast_to(values[name], (count, *shape))
        if shape and not shape[0]:
            array = np.zeros((count, 1, *shape[1:]), array.dtype)
        setattr(data, name, array)
    return model, data


def run(model, data, kernel, launch):
    """Batch raw inputs and restore logical field shapes after each device launch."""
    batches = [launch(*args) for args in kernel.batches(data)]
    result = {}
    layout = model.shapes()
    for index, name in enumerate(kernel.writes):
        shape = (data.nenv, *layout[name])
        dtype = bool if name == 'bad_mass' else np.float32
        if not all(shape):
            result[name] = np.empty(shape, dtype)
        else:
            merged = np.concatenate([batch[index] for batch in batches])
            result[name] = merged.reshape(-1, *shape[1:])[:data.nenv].astype(dtype, copy=False)
    return result


def sph_cloth_cable_step(*args, G=1, **kwargs):
    model, data = prepare(*args, **kwargs)
    kernel = build(model, G)
    return run(model, data, kernel, kernel.simulate_batch)
