"""Standalone, single-launch SPH / tetrahedron / rigid support step."""

from collections import Counter, namedtuple
from dataclasses import dataclass
from itertools import combinations, product
from math import pi, prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'sph_fem_body',
    ('pos', 'vel', 'mass', 'valid', 'position', 'velocity', 'inv_mass', 'fixed', 'boundary_mass',
     'smoothing_length', 'reference_density', 'pressure_coefficient', 'viscosity', 'dt', 'local_anchor',
     'stiffness', 'damping', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'inertia', 'body_fixed',
     'active', 'external_force', 'node_force', 'element_force', 'element_valid', 'force', 'torque'),
    ('boundary_valid', 'boundary_pos', 'boundary_vel', 'boundary_density', 'density', 'pressure',
     'boundary_pressure_force', 'boundary_viscosity_force', 'reaction', 'feedback', 'total_force',
     'total_node_force', 'bad_mass', 'pos', 'vel', 'position', 'velocity', 'embedded_position',
     'embedded_velocity', 'embedded_external_force', 'anchor_position', 'anchor_velocity', 'point_force',
     'body_force', 'body_torque', 'node_reaction', 'body_reaction', 'torque_reaction', 'xpos', 'xquat',
     'body_velocity', 'omega'),
)
_MASKS = {'valid', 'fixed', 'active', 'body_fixed', 'element_valid', 'boundary_valid', 'bad_mass'}
_Embedded = namedtuple('Embedded', 'owner valid weights position velocity external_force')


@dataclass(kw_only=True)
class _Kernel(_conv.Kernel):
    owner: np.ndarray
    weights: np.ndarray


def _layout(model):
    particles = model['pos'].shape[1]
    bodies = model['xpos'].shape[1]
    nodes, links, samples, elements = (len(model[key]) for key in ('reference', 'points', 'faces', 'tets'))
    groups = (
        ((particles,), 'mass valid reference_density pressure_coefficient boundary_density density pressure bad_mass'),
        ((particles, 3), 'pos vel external_force boundary_pressure_force boundary_viscosity_force total_force'),
        ((nodes,), 'inv_mass fixed'),
        ((nodes, 3), 'position velocity node_force feedback total_node_force embedded_external_force node_reaction'),
        ((samples,), 'boundary_mass boundary_valid'), ((samples, 3), 'boundary_pos boundary_vel reaction'),
        ((links,), 'active stiffness damping'), ((links, 3), 'local_anchor embedded_position embedded_velocity '
                                                   'anchor_position anchor_velocity point_force'),
        ((bodies,), 'body_mass body_fixed'), ((bodies, 4), 'xquat'), ((bodies, 3, 3), 'inertia'),
        ((bodies, 3), 'xpos body_velocity omega force torque body_force body_torque body_reaction torque_reaction'),
        ((elements,), 'element_valid'), ((elements, 4, 3), 'element_force'), ((), 'dt viscosity smoothing_length'),
    )
    return {name: shape for shape, names in groups for name in names.split()}


def _topology(model):
    def subtract(left, right):
        return tuple(first - second for first, second in zip(left, right, strict=True))

    def cross(left, right):
        return tuple(left[head] * right[tail] - left[tail] * right[head] for head, tail in ((1, 2), (2, 0), (0, 1)))

    def dot(left, right):
        return sum(first * second for first, second in zip(left, right, strict=True))

    reference, tets, points = (model[key] for key in ('reference', 'tets', 'points'))
    counts = Counter()
    for tet in tets:
        ordered = sorted(map(int, tet))
        origin, *corners = reference[ordered]
        first, second, third = (subtract(corner, origin) for corner in corners)
        if len(set(ordered)) == 4 and dot(first, cross(second, third)) != 0:
            counts.update(combinations(ordered, 3))
    owner = np.full(len(points), -1, int)
    weights = np.zeros((len(points), 4), np.float32)
    tolerance = 8 * np.finfo(np.float32).eps
    for link, point in enumerate(points):
        for index in sorted(set(model['candidates'][link].reshape(-1))):
            if not 0 <= index < len(tets):
                continue
            vertices = reference[tets[index]]
            edges = [subtract(vertex, vertices[0]) for vertex in vertices[1:]]
            dual = [cross(edges[head], edges[tail]) for head, tail in ((1, 2), (2, 0), (0, 1))]
            volume = dot(edges[0], dual[0])
            if abs(volume) <= tolerance * prod(max(map(abs, edge)) for edge in edges):
                continue
            offset = subtract(point, vertices[0])
            tail = [dot(normal, offset) / volume for normal in dual]
            local = [1 - sum(tail), *tail]
            if all(-tolerance <= value <= 1 + tolerance for value in local):
                owner[link] = index
                clipped = [min(max(value, 0), 1) for value in local]
                total = sum(clipped)
                weights[link] = [value / total for value in clipped]
                break
    return counts, owner, weights


class _Step:
    def __init__(self, cx, model, outputs):
        self.cx, self.model, self.outputs = cx, model, outputs
        self.op = cx.binary
        self.zero = self.op('fill', cx.fields['dt'], 0.)
        self.one = self.op('fill', self.zero, 1.)
        self.dt = cx.fields['dt']

    def read(self, name, index=0):
        return self.cx.fields[name].rows(int(index), 1)

    def write(self, name, index, value, op='copy'):
        target = self.outputs[name].rows(int(index), 1)
        if op == 'copy':
            self.cx.issue(op, target, value)
        else:
            self.cx.issue(op, target, target, value)

    def choose(self, mask, value, other=None):
        result = self.cx.temp(*value.shape)
        if other is None:
            self.cx.issue('fill', result, result, 0.)
        else:
            self.cx.issue('copy', result, other)
        for col in range(value.shape[1]):
            self.cx.issue('copy_if', result.cols(col), value.cols(col), mask)
        return result

    def mul(self, left, right):
        return self.op('mul', left, right)

    def scale(self, factor, vector):
        return _math._scale(self.cx, factor, vector)

    def cross(self, left, right):
        return _math.emit_cross(self.cx, left, right)

    def interpolate(self, name, nodes, weights):
        terms = [self.op('scale', self.read(name, node), float(weight))
                 for node, weight in zip(nodes, weights, strict=True)]
        for term in terms[1:]:
            self.cx.issue('add', terms[0], terms[0], term)
        return terms[0]

    def scatter(self, name, nodes, weights, value):
        for node, weight in zip(nodes, weights, strict=True):
            self.write(name, node, self.op('scale', value, float(weight)), 'add')

    def sample(self, counts, owner, material):
        enabled = []
        for sample, face in enumerate(self.model['faces']):
            mask = self.zero
            if counts[tuple(sorted(face))] == 1:
                start, middle, end = (self.read('position', node) for node in sorted(face))
                area = self.cross(self.op('sub', middle, start), self.op('sub', end, start))
                mask = self.op('greater', _math.emit_dot3(self.cx, area, area), self.zero)
            enabled.append(mask)
            self.write('boundary_valid', sample, mask)
            for src, dst in (('position', 'boundary_pos'), ('velocity', 'boundary_vel')):
                point = self.interpolate(src, face, self.model['weights'][sample])
                self.write(dst, sample, self.choose(mask, point))
        for link, body in enumerate(self.model['body_id']):
            arm = _math.emit_rotate(self.cx, self.read('local_anchor', link), self.read('xquat', body))
            anchor = self.op('add', self.read('xpos', body), arm)
            speed = self.op('add', self.read('body_velocity', body), self.cross(self.read('omega', body), arm))
            self.write('anchor_position', link, anchor)
            self.write('anchor_velocity', link, speed)
            if owner[link] < 0:
                continue
            nodes = self.model['tets'][owner[link]]
            point = self.interpolate('position', nodes, material[link])
            velocity = self.interpolate('velocity', nodes, material[link])
            self.write('embedded_position', link, point)
            self.write('embedded_velocity', link, velocity)
            spring = self.scale(self.read('stiffness', link), self.op('sub', anchor, point))
            damper = self.scale(self.read('damping', link), self.op('sub', speed, velocity))
            load = self.choose(self.read('active', link), self.op('add', spring, damper))
            self.write('point_force', link, load)
            self.scatter('embedded_external_force', nodes, material[link], load)
            self.write('body_force', body, load, 'sub')
            self.write('body_torque', body, self.cross(arm, load), 'sub')
        return enabled

    def advance(self, index, names, mask, inverse, load):
        location, speed = names
        old = self.read(speed, index)
        new = _math.emit_scale_add(self.cx, old, self.dt, self.scale(inverse, load))
        self.write(speed, index, self.choose(mask, new, old))
        start = self.read(location, index)
        end = _math.emit_scale_add(self.cx, start, self.dt, new)
        self.write(location, index, self.choose(mask, end, start))

    def fluid(self, enabled):
        op, read, mul = self.op, self.read, self.mul
        radius = read('smoothing_length')
        squared = mul(radius, radius)
        cube = mul(squared, radius)
        inv2 = emit_recip(self.cx, squared)
        poly = op('scale', emit_recip(self.cx, cube), 315 / (64 * pi))
        gradient = mul(op('scale', poly, -6.), inv2)
        laplace = op('scale', emit_recip(self.cx, mul(cube, cube)), 45 / pi)
        particles = range(self.model['pos'].shape[1])
        active, masses, base = [], [], []
        for index in particles:
            raw = read('mass', index)
            good = mul(op('greater', raw, self.zero), op('lt', raw, float('inf')))
            mask = self.cx.select(read('valid', index), good, 0.)
            self.write('bad_mass', index, self.cx.select(read('valid', index), op('sub', self.one, good), 0.))
            active.append(mask)
            masses.append(self.cx.select(mask, raw, 0.))
            base.append(mul(poly, masses[-1]))
        pairs = []
        for wall, indices in ((False, combinations(particles, 2)), (True, product(particles, range(len(enabled))))):
            for left, right in indices:
                target = self.outputs['boundary_pos'].rows(right, 1) if wall else read('pos', right)
                delta = op('sub', read('pos', left), target)
                dist2 = _math.emit_dot3(self.cx, delta, delta)
                both = mul(active[left], enabled[right] if wall else active[right])
                inside = mul(both, op('greater', squared, dist2))
                safe = self.cx.select(inside, dist2, 0.)
                nonzero = op('greater', safe, self.zero)
                distance = mul(safe, emit_rsqrt(self.cx, self.cx.select(nonzero, safe, 1.)))
                factor = self.cx.select(inside, op('sub', self.one, mul(safe, inv2)), 0.)
                square = mul(factor, factor)
                weight = mul(poly, mul(square, factor))
                if wall:
                    mass = self.cx.select(inside, read('boundary_mass', right), 0.)
                    self.write('boundary_density', left, mul(mass, weight), 'add')
                else:
                    mass = masses[right]
                    base[left] = op('add', base[left], mul(mass, weight))
                    base[right] = op('add', base[right], mul(masses[left], weight))
                grad = self.scale(mul(gradient, square), self.choose(inside, delta))
                pairs.append((wall, left, right, inside, mass, grad, mul(laplace, op('sub', radius, distance))))
        inverse, terms = [], []
        for index in particles:
            rho = op('add', base[index], self.outputs['boundary_density'].rows(index, 1))
            diff = op('sub', rho, read('reference_density', index))
            pressure = self.cx.select(active[index], mul(diff, read('pressure_coefficient', index)), 0.)
            self.write('density', index, rho)
            self.write('pressure', index, pressure)
            safe = self.cx.select(active[index], rho, 1.)
            inverse.append(emit_recip(self.cx, safe))
            terms.append(mul(pressure, emit_recip(self.cx, mul(safe, safe))))
        viscous = [op('fill', read('vel', index), 0.) for index in particles]
        internal = []
        for wall, left, right, inside, mass, grad, lap in pairs:
            partner = left if wall else right
            strength = mul(mul(masses[left], mass), op('add', terms[left], terms[partner]))
            normal = self.scale(op('neg', strength), grad)
            volume = mul(mul(masses[left], inverse[left]), mul(mass, inverse[partner]))
            drag = mul(mul(read('viscosity'), volume), lap)
            speed = self.outputs['boundary_vel'].rows(right, 1) if wall else read('vel', right)
            shear = self.choose(inside, self.scale(drag, op('sub', speed, read('vel', left))))
            if wall:
                self.write('boundary_pressure_force', left, normal, 'add')
                self.write('boundary_viscosity_force', left, shear, 'add')
                self.write('reaction', right, op('add', normal, shear), 'sub')
            else:
                viscous[left] = op('add', viscous[left], shear)
                viscous[right] = op('sub', viscous[right], shear)
                internal.append((left, right, normal))
        for index in particles:
            traction = op('add', self.outputs['boundary_pressure_force'].rows(index, 1),
                          self.outputs['boundary_viscosity_force'].rows(index, 1))
            external = self.choose(active[index], read('external_force', index))
            self.write('total_force', index, op('add', op('add', traction, viscous[index]), external))
        for left, right, normal in internal:
            self.write('total_force', left, normal, 'add')
            self.write('total_force', right, normal, 'sub')
        for index in particles:
            inv = emit_recip(self.cx, self.cx.select(active[index], masses[index], 1.))
            self.advance(index, ('pos', 'vel'), active[index], inv, self.outputs['total_force'].rows(index, 1))

    def solid(self):
        for sample, face in enumerate(self.model['faces']):
            self.scatter('feedback', face, self.model['weights'][sample], self.outputs['reaction'].rows(sample, 1))
        for element, nodes in enumerate(self.model['tets']):
            for corner, node in enumerate(nodes):
                load = self.read('element_force', element).cols(3 * corner, 3)
                self.write('total_node_force', node, self.choose(self.read('element_valid', element), load), 'add')
        for node in range(len(self.model['reference'])):
            link_force = self.outputs['embedded_external_force'].rows(node, 1)
            applied = self.op('add', self.read('node_force', node), link_force)
            applied = self.op('add', self.outputs['feedback'].rows(node, 1), applied)
            self.write('total_node_force', node, applied, 'add')
            total = self.outputs['total_node_force'].rows(node, 1)
            fixed = self.read('fixed', node)
            self.write('node_reaction', node, self.choose(fixed, self.op('neg', total)))
            free = self.cx.select(fixed, self.zero, 1.)
            self.advance(node, ('position', 'velocity'), free, self.read('inv_mass', node), total)

    def bodies(self):
        cx, op, read = self.cx, self.op, self.read
        for body in range(self.model['xpos'].shape[1]):
            mass = read('body_mass', body)
            dynamic = cx.select(read('body_fixed', body), self.zero, op('greater', mass, self.zero))
            fixed = op('sub', self.one, dynamic)
            force = op('add', self.outputs['body_force'].rows(body, 1), read('force', body))
            torque = op('add', self.outputs['body_torque'].rows(body, 1), read('torque', body))
            self.write('body_reaction', body, self.choose(fixed, op('neg', force)))
            self.write('torque_reaction', body, self.choose(fixed, op('neg', torque)))
            inverse = emit_recip(cx, cx.select(dynamic, mass, 1.))
            self.advance(body, ('xpos', 'body_velocity'), dynamic, inverse, force)
            quat, omega = read('xquat', body), read('omega', body)
            rotation = _math.emit_quat_to_mat(cx, quat)
            inertia = read('inertia', body)
            local = _math.emit_mat_t_vec(cx, rotation, omega)
            momentum = _math.emit_mat_vec(cx, rotation, _math.emit_mat_vec(cx, inertia, local))
            net = op('sub', torque, self.cross(omega, momentum))
            rhs = _math.emit_mat_t_vec(cx, rotation, net)
            rows = [inertia.cols(offset, 3) for offset in (0, 3, 6)]
            dual = [self.cross(rows[first], rows[second]) for first, second in ((1, 2), (2, 0), (0, 1))]
            determinant = _math.emit_dot3(cx, rows[0], dual[0])
            inverse = emit_recip(cx, cx.select(dynamic, determinant, 1.))
            response = _math.emit_mat_t_vec(cx, _math._join(cx, *dual), rhs)
            alpha = _math.emit_mat_vec(cx, rotation, self.scale(inverse, response))
            spin = self.choose(dynamic, _math.emit_scale_add(cx, omega, self.dt, alpha), omega)
            self.write('omega', body, spin)
            axis, speed = emit_normalize3(cx, spin)
            delta = _math.emit_axis_angle_to_quat(cx, axis, self.mul(self.dt, speed))
            end = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, quat))
            self.write('xquat', body, self.choose(dynamic, end, quat))


def emit(cx, model, outputs):
    topology = _topology(model)
    for name, shape in _layout(model).items():
        if name in outputs and 0 in shape:
            cx.issue('fill', outputs[name], outputs[name], 0.)
    for name in ('boundary_density', 'boundary_pressure_force', 'boundary_viscosity_force', 'reaction', 'feedback',
                 'embedded_external_force', 'body_force', 'body_torque', 'total_node_force', 'embedded_position',
                 'embedded_velocity', 'point_force'):
        cx.issue('fill', outputs[name], outputs[name], 0.)
    step = _Step(cx, model, outputs)
    enabled = step.sample(*topology)
    step.fluid(enabled)
    step.solid()
    step.bodies()
    return topology[1:]


def build(m, G=1):
    """Specialize on a scene dict's topology and counts, never its entry state."""
    cx = _conv.Context(G)
    layout = _layout(m)

    def allocate(name):
        shape = layout[name] or (1,)
        return cx.temp(max(1, shape[0]), prod(shape[1:]), nl.int32 if name in _MASKS else nl.float32)

    cx.fields = {name: allocate(name) for name in BINDING.reads}
    outputs = {name: allocate(name) for name in BINDING.writes}
    owner, weights = emit(cx, m, outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())
    count = len(cx.fields)
    cx.instructions['DMA'] += count + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, valid, position, velocity, inv_mass, fixed, boundary_mass, smoothing_length,
               reference_density, pressure_coefficient, viscosity, dt, local_anchor, stiffness, damping, xpos, xquat,
               body_velocity, omega, body_mass, inertia, body_fixed, active, external_force, node_force, element_force,
               element_valid, force, torque):
        inputs = (pos, vel, mass, valid, position, velocity, inv_mass, fixed, boundary_mass, smoothing_length,
                  reference_density, pressure_coefficient, viscosity, dt, local_anchor, stiffness, damping, xpos, xquat,
                  body_velocity, omega, body_mass, inertia, body_fixed, active, external_force, node_force,
                  element_force, element_valid, force, torque)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                   kernel, shapes[:count], types, owner=owner, weights=weights)


def run(kernel, scene, launch=None):
    """Broadcast and batch the dynamic ports, restore the reference's logical result shapes."""
    layout = _layout(scene)
    nenv = len(scene['pos'])
    fields = {}
    for name in kernel.reads:
        value = scene.get(name, name in ('active', 'element_valid'))
        shape = (nenv, *layout[name])
        if 0 in shape[1:]:
            fields[name] = np.zeros((nenv, 1, *shape[2:]), np.float32)
        else:
            fields[name] = np.broadcast_to(0 if value is None else value, shape)
    chunks = {name: [] for name in kernel.writes}
    for args in kernel.batches(SimpleNamespace(nenv=nenv, **fields)):
        result = (launch or kernel.simulate_batch)(*args)
        for name, value in zip(kernel.writes, result, strict=True):
            shape = layout[name]
            rows = value.reshape(128 * kernel.G, -1)[:, :prod(shape)]
            chunks[name].append(rows.reshape(128 * kernel.G, *shape))
    output = {key: np.concatenate(parts)[:nenv] for key, parts in chunks.items()}
    for name in ('bad_mass', 'boundary_valid'):
        output[name] = output[name].astype(bool)
    output['embedded'] = _Embedded(kernel.owner.copy(), kernel.owner >= 0, kernel.weights.copy(),
                                   output.pop('embedded_position'),
                                   output.pop('embedded_velocity'), output.pop('embedded_external_force'))
    return output
