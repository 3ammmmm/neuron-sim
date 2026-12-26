"""One resident SPH/cloth/rigid exchange, specialized on connectivity only."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as math3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'sph_cloth_body',
    ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'node_pos', 'node_vel', 'node_mass', 'fixed',
     'barycentric', 'surface_density', 'smoothing_length', 'reference_density', 'pressure_coefficient',
     'viscosity', 'xpos', 'xquat', 'body_velocity', 'omega', 'body_mass', 'inertia', 'weights',
     'local_offset', 'stiffness', 'damping', 'dt', 'active', 'body_fixed'),
    ('sample_pos', 'sample_vel', 'sample_area', 'sample_reaction', 'density_increment', 'density', 'pressure',
     'pressure_force', 'viscosity_force', 'force', 'pos', 'vel', 'bad_mass', 'face_force', 'fluid_node_force',
     'attachment_node_force', 'node_force', 'fixed_reaction', 'node_pos', 'node_vel', 'target_position',
     'target_velocity', 'point_force', 'body_force', 'body_torque', 'xpos', 'xquat', 'body_velocity', 'omega'),
)
_BITS = {'valid', 'fixed', 'active', 'body_fixed', 'bad_mass'}


@dataclass(frozen=True)
class Topology:
    particles: int
    nodes: int
    bodies: int
    triangles: tuple
    sample_face: tuple
    bindings: tuple

    def valid_binding(self, binding):
        return (0 <= binding[3] < self.bodies and len(set(binding[:3])) == 3
                and all(0 <= node < self.nodes for node in binding[:3]))

    @classmethod
    def from_inputs(cls, data):
        def indices(name, width):
            values = np.asarray(data[name])
            if values.dtype.kind not in 'iu' or values.shape[1:] != (width,):
                raise ValueError(name)
            return tuple(tuple(map(int, row)) for row in values)

        faces = np.asarray(data['sample_face'])
        if faces.ndim != 1 or faces.dtype.kind not in 'iu':
            raise ValueError('sample_face')
        return cls(*(data[key].shape[1] for key in ('pos', 'node_pos', 'xpos')),
                   indices('triangles', 3), tuple(map(int, faces)), indices('bindings', 4))

    def shapes(self):
        result = {}
        for rows, scalars, vectors in (
            (self.particles, 'mass fluid_density valid reference_density pressure_coefficient '
             'density_increment density pressure bad_mass', 'pos vel pressure_force viscosity_force force'),
            (self.nodes, 'node_mass fixed', 'node_pos node_vel fluid_node_force attachment_node_force '
             'node_force fixed_reaction'),
            (self.bodies, 'body_mass body_fixed', 'xpos body_velocity omega body_force body_torque'),
            (len(self.triangles), '', 'face_force'),
            (len(self.sample_face), 'sample_area', 'barycentric sample_pos sample_vel sample_reaction'),
            (len(self.bindings), 'active stiffness damping',
             'weights local_offset target_position target_velocity point_force'),
        ):
            result.update(dict.fromkeys(scalars.split(), (rows,)))
            result.update(dict.fromkeys(vectors.split(), (rows, 3)))
        result.update(xquat=(self.bodies, 4), inertia=(self.bodies, 3, 3))
        result.update(dict.fromkeys(('surface_density', 'smoothing_length', 'viscosity', 'dt'), ()))
        return result


@contextmanager
def _scratch(cx):
    """Recycle all local expression slots, preserving borrowed fields and outer temporaries."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - cx.free - borrowed:
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _choose(cx, mask, value, fallback=0.):
    if value.shape[1] > 1:
        mask = math3._join(cx, *([mask] * value.shape[1]))
    return cx.select(mask, value, fallback)


def _sqrt(cx, square):
    safe = cx.select(cx.binary('le', square, 0.), cx.binary('fill', square, 1.), square)
    return cx.binary('mul', square, emit_rsqrt(cx, safe))


def _interpolate(cx, values, nodes, weights):
    terms = [math3._scale(cx, weights.cols(col), values.rows(node, 1)) for col, node in enumerate(nodes)]
    return cx.binary('add', cx.binary('add', terms[0], terms[1]), terms[2])


def _scatter(cx, dst, nodes, weights, force):
    for col, node in enumerate(nodes):
        target = dst.rows(node, 1)
        cx.issue('add', target, target, math3._scale(cx, weights.cols(col), force))


def _samples(cx, model):
    fields = cx.fields
    counts = Counter(model.sample_face)
    for face, count in counts.items():
        with _scratch(cx):
            nodes = model.triangles[face]
            first, second, third = (fields['node_pos'].rows(node, 1) for node in nodes)
            normal = math3.emit_cross(cx, cx.binary('sub', second, first), cx.binary('sub', third, first))
            area = _sqrt(cx, math3.emit_dot3(cx, normal, normal))
            for sample, owner in enumerate(model.sample_face):
                if owner != face:
                    continue
                cx.issue('scale', fields['sample_area'].rows(sample, 1), area, .5 / count)
                weights = fields['barycentric'].rows(sample, 1)
                for suffix in ('pos', 'vel'):
                    value = _interpolate(cx, fields['node_' + suffix], nodes, weights)
                    cx.issue('copy', fields['sample_' + suffix].rows(sample, 1), value)


def _fluid(cx, model):
    fields = cx.fields
    op = cx.binary
    radius = fields['smoothing_length']
    radius2 = op('mul', radius, radius)
    radius3 = op('mul', radius2, radius)
    inverse2 = emit_recip(cx, radius2)
    scale = op('scale', emit_recip(cx, radius3), 315 / (64 * pi))
    gradient = op('mul', op('scale', scale, -6.), inverse2)
    laplace = op('scale', emit_recip(cx, op('mul', radius3, radius3)), 45 / pi)
    samples = op('mul_rows', fields['sample_area'], fields['surface_density'])
    zero = op('fill', radius, 0.)
    for particle in range(model.particles):
        with _scratch(cx):
            def row(name, index=particle):
                return fields[name].rows(index, 1)

            mass = row('mass')
            positive = op('mul', op('greater', mass, zero), op('lt', mass, float('inf')))
            enabled = cx.select(row('valid'), positive, 0.)
            cx.issue('copy', row('bad_mass'), cx.select(row('valid'), op('le', positive, 0.), 0.))
            mass = cx.select(enabled, mass, 1.)
            pairs = []
            increment = row('density_increment')
            for sample in range(len(model.sample_face)):
                boundary = samples.rows(sample, 1)
                delta = op('sub', row('pos'), fields['sample_pos'].rows(sample, 1))
                square = math3.emit_dot3(cx, delta, delta)
                inside = op('mul', enabled, op('mul', op('greater', boundary, zero), op('greater', radius2, square)))
                square = cx.select(inside, square, 0.)
                boundary = cx.select(inside, boundary, 0.)
                factor = op('offset', op('neg', op('mul', square, inverse2)), 1.)
                squared = op('mul', factor, factor)
                weight = op('mul', scale, op('mul', squared, factor))
                cx.issue('add', increment, increment, op('mul', boundary, weight))
                pairs.append((inside, boundary, delta, square, squared))
            rho = row('density')
            cx.issue('add', rho, cx.select(enabled, row('fluid_density'), 0.), increment)
            pressure = op('mul', op('sub', rho, row('reference_density')), row('pressure_coefficient'))
            cx.issue('copy', row('pressure'), cx.select(enabled, pressure, 0.))
            safe = cx.select(op('greater', rho, zero), rho, 1.)
            inv = emit_recip(cx, safe)
            strength = op('mul', op('scale', row('pressure'), 2.), emit_recip(cx, op('mul', safe, safe)))
            for sample, (inside, boundary, delta, square, squared) in enumerate(pairs):
                with _scratch(cx):
                    grad = math3._scale(cx, op('mul', gradient, squared), delta)
                    normal = math3._scale(cx, op('mul', op('mul', mass, boundary), strength), grad)
                    normal = _choose(cx, inside, op('neg', normal))
                    volumes = op('mul', op('mul', mass, inv), op('mul', boundary, inv))
                    kernel = op('mul', laplace, op('sub', radius, _sqrt(cx, square)))
                    drag = op('mul', op('mul', fields['viscosity'], volumes), kernel)
                    relative = op('sub', fields['sample_vel'].rows(sample, 1), row('vel'))
                    viscous = _choose(cx, inside, math3._scale(cx, drag, relative))
                    cx.issue('add', row('pressure_force'), row('pressure_force'), normal)
                    cx.issue('add', row('viscosity_force'), row('viscosity_force'), viscous)
                    reaction = fields['sample_reaction'].rows(sample, 1)
                    cx.issue('sub', reaction, reaction, op('add', normal, viscous))
            cx.issue('add', row('force'), row('pressure_force'), row('viscosity_force'))
            _advance(cx, row('pos'), row('vel'), row('force'), mass, enabled)
    for sample, face in enumerate(model.sample_face):
        with _scratch(cx):
            force = fields['sample_reaction'].rows(sample, 1)
            target = fields['face_force'].rows(face, 1)
            cx.issue('add', target, target, force)
            weights = fields['barycentric'].rows(sample, 1)
            _scatter(cx, fields['fluid_node_force'], model.triangles[face], weights, force)


def _advance(cx, position, velocity, force, mass, enabled):
    inverse = emit_recip(cx, cx.select(enabled, mass, 1.))
    acceleration = math3._scale(cx, inverse, force)
    for state, rate in ((velocity, acceleration), (position, velocity)):
        candidate = math3.emit_scale_add(cx, state, cx.fields['dt'], rate)
        cx.issue('copy', state, _choose(cx, enabled, candidate, state))


def _attach(cx, model, rotation):
    fields = cx.fields
    for index, binding in enumerate(model.bindings):
        with _scratch(cx):
            if not model.valid_binding(binding):
                for name in ('target_position', 'target_velocity', 'point_force'):
                    dst = fields[name].rows(index, 1)
                    cx.issue('fill', dst, dst, 0.)
                continue
            nodes, body = binding[:3], binding[3]
            active = fields['active'].rows(index, 1)
            weights = _choose(cx, active, fields['weights'].rows(index, 1))
            offset = _choose(cx, active, fields['local_offset'].rows(index, 1))
            arm = math3.emit_mat_vec(cx, rotation.rows(body, 1), offset)
            spin = math3.emit_cross(cx, fields['omega'].rows(body, 1), arm)
            terms = []
            for target, base, delta, source, coefficient in (
                ('target_position', 'xpos', arm, 'node_pos', 'stiffness'),
                ('target_velocity', 'body_velocity', spin, 'node_vel', 'damping'),
            ):
                value = cx.binary('add', fields[base].rows(body, 1), delta)
                cx.issue('copy', fields[target].rows(index, 1), _choose(cx, active, value))
                gap = cx.binary('sub', value, _interpolate(cx, fields[source], nodes, weights))
                terms.append(math3._scale(cx, fields[coefficient].rows(index, 1), gap))
            force = _choose(cx, active, cx.binary('add', *terms))
            cx.issue('copy', fields['point_force'].rows(index, 1), force)
            _scatter(cx, fields['attachment_node_force'], nodes, weights, force)
            total = fields['body_force'].rows(body, 1)
            torque = fields['body_torque'].rows(body, 1)
            cx.issue('sub', total, total, force)
            cx.issue('add', torque, torque, math3.emit_cross(cx, arm, cx.binary('neg', force)))


def _rigid(cx, rotation):
    fields = cx.fields
    op = cx.binary
    for body in range(rotation.shape[0]):
        with _scratch(cx):
            def row(name, index=body):
                return fields[name].rows(index, 1)

            mass = row('body_mass')
            dynamic = cx.select(row('body_fixed'), op('fill', mass, 0.), op('greater', mass, op('fill', mass, 0.)))
            _advance(cx, row('xpos'), row('body_velocity'), row('body_force'), mass, dynamic)
            basis = rotation.rows(body, 1)
            inertia = row('inertia')
            spin = row('omega')
            local = math3.emit_mat_t_vec(cx, basis, spin)
            momentum = math3.emit_mat_vec(cx, basis, math3.emit_mat_vec(cx, inertia, local))
            net = op('sub', row('body_torque'), math3.emit_cross(cx, spin, momentum))
            rhs = math3.emit_mat_t_vec(cx, basis, net)
            axes = [inertia.cols(3 * axis, 3) for axis in range(3)]
            cofactors = [math3.emit_cross(cx, axes[(axis+1) % 3], axes[(axis+2) % 3]) for axis in range(3)]
            determinant = math3.emit_dot3(cx, axes[0], cofactors[0])
            inverse = emit_recip(cx, cx.select(dynamic, determinant, 1.))
            solution = math3.emit_mat_t_vec(cx, math3._join(cx, *cofactors), rhs)
            alpha = math3.emit_mat_vec(cx, basis, math3._scale(cx, inverse, solution))
            next_spin = math3.emit_scale_add(cx, spin, fields['dt'], alpha)
            cx.issue('copy', spin, _choose(cx, dynamic, next_spin, spin))
            axis, speed = emit_normalize3(cx, spin)
            delta = math3.emit_axis_angle_to_quat(cx, axis, op('mul', fields['dt'], speed))
            quat = row('xquat')
            orientation = math3._normalize_quat(cx, math3.emit_quat_mul(cx, delta, quat))
            cx.issue('copy', quat, _choose(cx, dynamic, orientation, quat))


def emit(cx, model, constants=()):
    """Update state tiles in place after their final snapshot use."""
    fields = cx.fields
    for name in ('density_increment', 'pressure_force', 'viscosity_force', 'sample_reaction', 'face_force',
                 'fluid_node_force', 'attachment_node_force', 'body_force', 'body_torque'):
        cx.issue('fill', fields[name], fields[name], 0.)
    with _scratch(cx):
        zero = cx.binary('fill', fields['node_vel'], 0.)
        cx.issue('copy', fields['node_vel'], _choose(cx, fields['fixed'], zero, fields['node_vel']))
    _samples(cx, model)
    with _scratch(cx):
        _fluid(cx, model)
    with _scratch(cx):
        rotation = math3.emit_quat_to_mat(cx, fields['xquat'])
        _attach(cx, model, rotation)
        if model.bodies:
            _rigid(cx, rotation)
    with _scratch(cx):
        total = fields['node_force']
        cx.issue('add', total, fields['attachment_node_force'], fields['fluid_node_force'])
        cx.issue('copy', fields['fixed_reaction'], _choose(cx, fields['fixed'], cx.binary('neg', total)))
        for node in range(model.nodes):
            with _scratch(cx):
                free = cx.binary('le', cx.binary('copy', fields['fixed'].rows(node, 1)), 0.)
                _advance(cx, fields['node_pos'].rows(node, 1), fields['node_vel'].rows(node, 1),
                         total.rows(node, 1), fields['node_mass'].rows(node, 1), free)


@dataclass
class _Kernel(conv.Kernel):
    topology: Topology | None = None


def build(m, G=1):
    """Build from a Topology or an SPH/cloth/rigid argument mapping; never capture frame values."""
    model = m if isinstance(m, Topology) else Topology.from_inputs(m)
    if any(not 0 <= face < len(model.triangles) for face in model.sample_face):
        raise ValueError('sample face out of bounds')
    if any(not 0 <= node < model.nodes for triangle in model.triangles for node in triangle):
        raise ValueError('triangle node out of bounds')
    sizes = model.shapes()
    cx = conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        shape = sizes[name]
        rows = max(1, shape[0]) if shape else 1
        width = 9 if name == 'inertia' else shape[1] if len(shape) > 1 else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _BITS else nl.float32)
        if shape and not shape[0] and name not in BINDING.reads:
            cx.issue('fill', cx.fields[name], cx.fields[name], 0.)
    emit(cx, model)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, barycentric,
               surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity,
               xpos, xquat, body_velocity, omega, body_mass, inertia, weights, local_offset, stiffness,
               damping, dt, active, body_fixed):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed, barycentric,
                   surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity,
                   xpos, xquat, body_velocity, omega, body_mass, inertia, weights, local_offset, stiffness,
                   damping, dt, active, body_fixed)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name in _BITS else np.float32 for name in BINDING.reads)
    return _Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                   kernel, shapes[:inputs], types, topology=model)


def batches(leaf, data):
    """Broadcast SPH/cloth/rigid inputs to the physical fields and pad with environment zero."""
    if data['pos'].dtype != np.float32:
        raise TypeError('expected float32 state')
    count = len(data['pos'])
    if Topology.from_inputs(data) != leaf.topology:
        raise ValueError('topology changed; rebuild the kernel')
    sizes = leaf.topology.shapes()
    values = {'active': True, 'body_fixed': False, **data}
    fields = {}
    for name in leaf.reads:
        shape = sizes[name]
        if shape and not shape[0]:
            fields[name] = np.zeros((count, 1, *shape[1:]), np.float32)
        else:
            fields[name] = np.broadcast_to(values[name], (count, *shape))
    for index, binding in enumerate(leaf.topology.bindings):
        if not leaf.topology.valid_binding(binding) and any(fields['active'][:, index]):
            raise ValueError('invalid active binding')
    return leaf.batches(SimpleNamespace(nenv=count, **fields))


def unpack(leaf, data, outputs):
    sizes = leaf.topology.shapes()
    result = {}
    for name, parts in zip(leaf.writes, zip(*outputs, strict=True), strict=True):
        rows, *tail = sizes[name]
        value = np.concatenate(parts).reshape(-1, max(1, rows), *tail)[:len(data['pos']), :rows]
        result[name] = value.astype(bool) if name == 'bad_mass' else value
    return result


def sph_cloth_body(*, leaf=None, **data):
    """Simulate SPH/cloth/rigid keyword inputs, optionally reusing a matching compiled topology."""
    if leaf is None:
        leaf = build(data)
    return unpack(leaf, data, [leaf.simulate_batch(*args) for args in batches(leaf, data)])
