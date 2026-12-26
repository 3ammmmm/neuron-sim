"""Fused float32 SPH interaction with material points on moving triangles."""

from collections import Counter
from dataclasses import dataclass, field
from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


BINDING = Binding(
    'sph_cloth_coupling',
    ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'node_pos', 'node_vel', 'node_mass', 'fixed',
     'reference_density', 'pressure_coefficient', 'dt'),
    ('sample_pos', 'sample_vel', 'sample_area', 'sample_reaction', 'density_increment', 'density',
     'pressure', 'pressure_force', 'viscosity_force', 'force', 'pos', 'vel', 'bad_mass', 'node_force',
     'fixed_reaction', 'node_pos', 'node_vel'),
)


@dataclass(frozen=True)
class Model:
    particles: int
    nodes: int
    samples: tuple
    surface_density: float
    radius: float
    viscosity: float
    kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]

    def shape(self, name):
        if name == 'dt':
            return 1, 1
        if name.startswith('sample_'):
            return len(self.samples), 1 if name == 'sample_area' else 3
        if name.startswith('node_') or name in ('fixed', 'fixed_reaction'):
            return self.nodes, 1 if name in ('fixed', 'node_mass') else 3
        return self.particles, 3 if name in ('pos', 'vel') or name.endswith('force') else 1


class State(SimpleNamespace):
    def replace(self, **changes):
        return State(**(vars(self) | changes))


def _length(cx, squared):
    positive = cx.binary('greater', squared, cx.binary('fill', squared, 0.))
    return cx.binary('mul', squared, emit_rsqrt(cx, cx.select(positive, squared, 1.)))


def _choose(cx, mask, vector, default=0.):
    result = cx.temp(*vector.shape)
    if isinstance(default, conv.Tile):
        cx.issue('copy', result, default)
    else:
        cx.issue('fill', result, result, default)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _sample(cx, model, moving):
    fields = cx.fields
    corners = [conv.gather_static(cx, fields['node_pos'], [nodes[corner] for nodes, _, _ in model.samples])
               for corner in range(3)]
    cross = emit_cross(cx, cx.binary('sub', corners[1], corners[0]), cx.binary('sub', corners[2], corners[0]))
    length = _length(cx, emit_dot3(cx, cross, cross))
    for index, (nodes, weights, count) in enumerate(model.samples):
        cx.issue('scale', fields['sample_area'].rows(index, 1), length.rows(index, 1), .5 / count)
        for name, source in (('sample_pos', fields['node_pos']), ('sample_vel', moving)):
            target = fields[name].rows(index, 1)
            for corner, (node, weight) in enumerate(zip(nodes, weights, strict=True)):
                term = cx.binary('scale', source.rows(node, 1), weight)
                if corner == 0:
                    cx.issue('copy', target, term)
                else:
                    cx.issue('add', target, target, term)
                cx.release(term)
    return cx.binary('scale', fields['sample_area'], model.surface_density)


def _neighbors(cx, model, active, boundary_mass):
    fields = cx.fields
    particles = tuple(index for index in range(model.particles) for _ in model.samples)
    samples = tuple(range(len(model.samples))) * model.particles
    delta = cx.binary('sub', conv.gather_static(cx, fields['pos'], particles),
                      conv.gather_static(cx, fields['sample_pos'], samples))
    squared = emit_dot3(cx, delta, delta)
    radius2 = float(np.float32(model.radius ** 2))
    scale = float(np.float32(315 / (64 * pi)) / np.float32(radius2 * model.radius))
    mass = conv.gather_static(cx, boundary_mass, samples)
    inside = cx.binary('lt', squared, radius2)
    cx.issue('mul', inside, inside, conv.gather_static(cx, active, particles))
    cx.issue('mul', inside, inside, cx.binary('greater', mass, cx.binary('fill', mass, 0.)))
    distance2 = cx.select(inside, squared, 0.)
    factor = cx.binary('offset', cx.binary('scale', distance2, -1. / radius2), 1.)
    square = cx.binary('mul', factor, factor)
    weight = cx.binary('scale', cx.binary('mul', square, factor), scale)
    increment = cx.select(inside, cx.binary('mul', mass, weight), 0.)
    conv.scatter_add_static(cx, fields['density_increment'], particles, increment)
    gradient = cx.binary('mul', cx.binary('scale', factor, -6. * scale / radius2), factor)
    gap = cx.binary('offset', cx.binary('neg', _length(cx, distance2)), model.radius)
    lap = cx.binary('scale', gap, float(np.float32(45 / pi) / np.float32(model.radius ** 6)))
    return particles, samples, inside, mass, _scale(cx, gradient, delta), lap


def _loads(cx, model, particles, samples, inside, mass, gradient, lap):
    fields = cx.fields
    rho = conv.gather_static(cx, fields['density'], particles)
    pressure = conv.gather_static(cx, fields['pressure'], particles)
    fluid_mass = cx.select(inside, conv.gather_static(cx, fields['mass'], particles), 0.)
    inverse = emit_recip_or(cx, rho, inside, 0.)
    inverse2 = emit_recip_or(cx, cx.binary('mul', rho, rho), inside, 0.)
    strength = cx.binary('mul', cx.binary('scale', pressure, -2.), inverse2)
    cx.issue('mul', strength, strength, cx.binary('mul', fluid_mass, mass))
    normal = _choose(cx, inside, _scale(cx, strength, gradient))
    volumes = cx.binary('mul', cx.binary('mul', fluid_mass, inverse), cx.binary('mul', mass, inverse))
    drag = cx.binary('mul', cx.binary('scale', volumes, model.viscosity), lap)
    relative = cx.binary('sub', conv.gather_static(cx, fields['sample_vel'], samples),
                         conv.gather_static(cx, fields['vel'], particles))
    viscous = _choose(cx, inside, _scale(cx, drag, relative))
    conv.scatter_add_static(cx, fields['pressure_force'], particles, normal)
    conv.scatter_add_static(cx, fields['viscosity_force'], particles, viscous)
    opposite = cx.binary('neg', cx.binary('add', normal, viscous))
    reaction = fields['sample_reaction']
    conv.scatter_add_static(cx, reaction, samples, opposite)
    for index, (nodes, weights, _) in enumerate(model.samples):
        for node, weight in zip(nodes, weights, strict=True):
            part = cx.binary('scale', reaction.rows(index, 1), weight)
            target = fields['node_force'].rows(node, 1)
            cx.issue('add', target, target, part)
            cx.release(part)


def _advance(cx, prefix, mask, stationary_velocity):
    fields = cx.fields
    mass = fields[prefix + 'mass']
    step = conv.gather_static(cx, fields['dt'], [0] * mass.shape[0])
    inverse = emit_recip_or(cx, mass, mask, 0.)
    acceleration = _scale(cx, inverse, fields[prefix + 'force'])
    velocity = emit_scale_add(cx, fields[prefix + 'vel'], step, acceleration)
    position = emit_scale_add(cx, fields[prefix + 'pos'], step, velocity)
    fields[prefix + 'vel'] = _choose(cx, mask, velocity, stationary_velocity)
    fields[prefix + 'pos'] = _choose(cx, mask, position, fields[prefix + 'pos'])


def emit(cx, model, constants):
    fields = cx.fields
    for name in ('density_increment', 'pressure_force', 'viscosity_force', 'sample_reaction', 'node_force'):
        if name in fields:
            cx.issue('fill', fields[name], fields[name], 0.)
    mass = fields['mass']
    positive = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    usable = cx.binary('mul', positive, cx.binary('lt', mass, float('inf')))
    active = cx.select(fields['valid'], usable, 0.)
    cx.issue('copy', fields['bad_mass'], cx.select(fields['valid'], cx.binary('lt', usable, 1.), 0.))
    free = cx.select(fields['fixed'], cx.binary('fill', fields['node_mass'], 0.), 1.)
    if model.samples:
        boundary_mass = _sample(cx, model, _choose(cx, free, fields['node_vel']))
        neighbors = _neighbors(cx, model, active, boundary_mass)
    cx.issue('add', fields['density'], cx.select(active, fields['fluid_density'], 0.), fields['density_increment'])
    excess = cx.binary('sub', fields['density'], fields['reference_density'])
    fields['pressure'] = cx.select(active, cx.binary('mul', excess, fields['pressure_coefficient']), 0.)
    if model.samples:
        _loads(cx, model, *neighbors)
    cx.issue('add', fields['force'], fields['pressure_force'], fields['viscosity_force'])
    fields['fixed_reaction'] = _choose(cx, fields['fixed'], cx.binary('neg', fields['node_force']))
    nonzero = cx.binary('greater', cx.binary('abs', fields['dt']), cx.binary('fill', fields['dt'], 0.))
    _advance(cx, '', cx.binary('mul_rows', active, nonzero), fields['vel'])
    _advance(cx, 'node_', free, 0.)


def build(m, G=1):
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows, width = m.shape(name)
        if rows and name not in cx.fields and name not in ('pressure', 'fixed_reaction'):
            kind = nl.int32 if name in ('valid', 'fixed', 'bad_mass') else nl.float32
            cx.fields[name] = cx.temp(rows, width, kind)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    indices = tuple(cx.fields[name].slot for name in names)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(indices)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
               reference_density, pressure_coefficient, dt):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass,
                                        fixed, reference_density, pressure_coefficient, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    kinds = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in dtypes[:inputs])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], kinds, output_names=names)


def prepare(pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
            triangles, sample_face, barycentric, surface_density, smoothing_length,
            reference_density, pressure_coefficient, viscosity, dt):
    """Pack raw fields and immutable topology for run_segment or compiled launches."""
    pos = np.asarray(pos)
    node_pos = np.asarray(node_pos, np.float32)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    environments, particles = pos.shape[:2]
    if node_pos.ndim != 3 or node_pos.shape[::2] != (environments, 3) or not particles or not node_pos.shape[1]:
        raise ValueError('expected nonempty particle and node axes')
    triangles, faces = np.asarray(triangles), np.asarray(sample_face)
    weights = np.asarray(barycentric, np.float32)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or faces.ndim != 1 or faces.dtype.kind not in 'iu' or weights.shape != (len(faces), 3)
            or any(not 0 <= node < node_pos.shape[1] for node in triangles.flat)
            or any(not 0 <= face < len(triangles) for face in faces)):
        raise ValueError('invalid sample topology')
    counts = Counter(faces.tolist())
    samples = tuple((tuple(triangles[face].tolist()), tuple(row.tolist()), counts[face])
                    for face, row in zip(faces, weights, strict=True))
    if any(not all(value >= 0 for value in row) or abs(sum(row) - 1) > 4 * np.finfo(np.float32).eps
           for _, row, _ in samples):
        raise ValueError('invalid barycentric weights')
    surface, radius, mu = (float(np.float32(value)) for value in (surface_density, smoothing_length, viscosity))
    if not all(map(isfinite, (surface, radius, mu))) or surface < 0 or radius <= 0 or mu < 0:
        raise ValueError('invalid material constants')
    model = Model(particles, node_pos.shape[1], samples, surface, radius, mu)
    data = State(nenv=environments, dtype=pos.dtype)
    values = (pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
              reference_density, pressure_coefficient, dt)
    for name, value in zip(BINDING.reads, values, strict=True):
        rows, width = model.shape(name)
        shape = (environments, rows, 3) if width == 3 else (environments, rows)
        if name == 'dt':
            shape = (environments,)
        kind = bool if name in ('valid', 'fixed') else np.float32
        array = np.asarray(value, dtype=kind)
        if name in ('vel', 'mass', 'fluid_density', 'valid', 'node_vel') and array.shape != shape:
            raise ValueError(f'expected {name} of shape {shape}')
        setattr(data, name, np.broadcast_to(array, shape))
    for name in BINDING.writes:
        if name not in BINDING.reads:
            rows, width = model.shape(name)
            shape = (environments, rows, 3) if width == 3 else (environments, rows)
            setattr(data, name, np.empty(shape, bool if name == 'bad_mass' else np.float32))
    return model, data


def sph_cloth_coupling(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    result, _ = conv.run_segment(model, data, BINDING.segment)
    return {name: getattr(result, name) for name in BINDING.writes}
