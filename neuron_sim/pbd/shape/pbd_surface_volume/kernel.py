"""Resident XPBD projection of disjoint oriented closed surfaces."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class SurfaceModel(NamedTuple):
    particles: int
    components: int
    triangles: np.ndarray
    face_component: np.ndarray
    iterations: int


class SurfaceVolumeStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_surface_volume',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass',
                   'rest_volume', 'compliance', 'valid', 'constraint_valid'),
                  (*SurfaceVolumeStep._fields, 'volume', 'gradient', 'response'))


def _topology(model):
    particles, components, faces, ids, rounds = model
    if not isinstance(rounds, (int, np.integer)) or isinstance(rounds, bool) or rounds < 0:
        raise ValueError('expected nonnegative integer iterations')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (F, 3)')
    if ids.shape != (len(faces),) or ids.dtype.kind not in 'iu':
        raise ValueError('expected a component per triangle')
    owner = {}
    roots = {}
    for face, component in zip(faces, ids, strict=True):
        if not 0 <= component < components:
            raise ValueError('component index out of range')
        for node in face:
            if not 0 <= node < particles:
                raise ValueError('particle index out of range')
            if owner.setdefault(node, component) != component:
                raise ValueError('components must not share particles')
            roots[component] = min(node, roots.get(component, particles))
    nodes = sorted(owner)
    return nodes, [owner[node] for node in nodes], [roots[component] for component in ids]


def _predict(cx):
    fields = cx.fields
    mass, valid = fields['inv_mass'], fields['valid']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(valid, positive, 0.)
    cx.release(positive)
    original, predicted = fields['original_position'], fields['predicted_position']
    work = cx.binary('fill', original, 0.)
    speed = cx.binary('fill', original, 0.)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), original.cols(axis), valid)
        cx.issue('copy_if', work.cols(axis), fields['acceleration'].cols(axis), dynamic)
        cx.issue('copy_if', speed.cols(axis), fields['initial_velocity'].cols(axis), dynamic)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, speed, work)
    cx.release(speed)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, predicted, work)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', fields['position'], predicted)
    return dynamic


def _recover(cx, dynamic):
    fields = cx.fields
    step, velocity = fields['timestep'], fields['velocity']
    inverse = emit_recip(cx, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    displacement = cx.binary('sub', fields['position'], fields['original_position'])
    cx.issue('mul_rows', displacement, displacement, inverse)
    cx.release(inverse)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), displacement.cols(axis), dynamic)
    cx.release(displacement)


def _geometry(cx, model, roots):
    fields = cx.fields
    points = fields['position']
    first, second, third = [conv.gather_static(cx, points, indices) for indices in model.triangles.T]
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    normals = emit_cross(cx, second, third)
    cx.release(second)
    cx.release(third)
    origins = conv.gather_static(cx, points, roots)
    cx.issue('sub', first, first, origins)
    cx.release(origins)
    triple = emit_dot3(cx, first, normals)
    cx.release(first)
    volume, gradient = fields['volume'], fields['gradient']
    cx.issue('fill', volume, volume, 0.)
    conv.scatter_add_static(cx, volume, model.face_component, triple)
    cx.release(triple)
    cx.issue('fill', gradient, gradient, 0.)
    for indices in model.triangles.T:
        conv.scatter_add_static(cx, gradient, indices, normals)
    cx.release(normals)
    for tile in (volume, gradient):
        cx.issue('scale', tile, tile, 1 / 6)


def _project(cx, nodes, owners, weights, alpha, target):
    fields = cx.fields
    gradient = conv.gather_static(cx, fields['gradient'], nodes)
    norm = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', norm, norm, weights)
    response, total = fields['response'], fields['multiplier']
    cx.issue('fill', response, response, 0.)
    conv.scatter_add_static(cx, response, owners, norm)
    cx.release(norm)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    denominator = cx.binary('add', response, alpha)
    safe = cx.select(positive, denominator, 1.)
    cx.release(denominator)
    residual = cx.binary('sub', target, fields['volume'])
    penalty = cx.binary('mul', alpha, total)
    cx.issue('sub', residual, residual, penalty)
    cx.release(penalty)
    numerator = cx.select(positive, residual, 0.)
    cx.release(positive)
    cx.release(residual)
    change = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    cx.issue('add', total, total, change)
    scale = conv.gather_static(cx, change, owners)
    cx.release(change)
    cx.issue('mul', scale, scale, weights)
    stationary = cx.binary('le', scale, 0.)
    nonnegative = cx.binary('ge', scale, 0.)
    cx.issue('mul', stationary, stationary, nonnegative)
    cx.release(nonnegative)
    points = conv.gather_static(cx, fields['position'], nodes)
    for axis in range(3):
        part = gradient.cols(axis)
        cx.issue('mul', part, part, scale)
        cx.issue('add', part, points.cols(axis), part)
        cx.issue('copy_if', part, points.cols(axis), stationary)
    conv.scatter_static(cx, fields['position'], nodes, gradient)
    for tile in (points, gradient, scale, stationary):
        cx.release(tile)


def emit(cx, model, constants):
    """Diagnostics describe the geometry entering the last projection."""
    nodes, owners, roots = _topology(model)
    fields = cx.fields
    dynamic = _predict(cx)
    for name in ('multiplier', 'volume', 'gradient', 'response'):
        cx.issue('fill', fields[name], fields[name], 0.)
    if len(nodes) and model.iterations:
        invalid = cx.binary('le', fields['valid'], 0.)
        missing = conv.gather_static(cx, invalid, nodes)
        cx.release(invalid)
        count = cx.binary('fill', fields['rest_volume'], 0.)
        conv.scatter_add_static(cx, count, owners, missing)
        cx.release(missing)
        complete = cx.binary('le', count, 0.)
        cx.release(count)
        active = cx.select(fields['constraint_valid'], complete, 0.)
        cx.release(complete)
        enabled = conv.gather_static(cx, active, owners)
        mass = conv.gather_static(cx, fields['inv_mass'], nodes)
        weights = cx.select(enabled, mass, 0.)
        cx.release(enabled)
        cx.release(mass)
        target = cx.select(active, fields['rest_volume'], 0.)
        softness = cx.select(active, fields['compliance'], 0.)
        cx.release(active)
        step = cx.binary('fill', softness, 1.)
        cx.issue('mul_rows', step, step, fields['timestep'].cols(0))
        cx.issue('mul', step, step, step)
        alpha = emit_div(cx, softness, step)
        cx.release(step)
        cx.release(softness)
        for _ in range(model.iterations):
            _geometry(cx, model, roots)
            _project(cx, nodes, owners, weights, alpha, target)
        for tile in (weights, alpha, target):
            cx.release(tile)
    _recover(cx, dynamic)
    cx.release(dynamic)


def build(m: SurfaceModel, G=1):
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        component = name in ('rest_volume', 'compliance', 'constraint_valid', 'volume', 'response', 'multiplier')
        rows = m.components if component else (1 if name == 'timestep' else m.particles)
        width = 1 if component or name in ('inv_mass', 'valid') else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def surface_kernel(timestep, original_position, initial_velocity, acceleration, inv_mass,
                       rest_volume, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       rest_volume, compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       surface_kernel, shapes[:inputs], (np.float32,) * 7 + (np.int32,) * 2)


def pbd_surface_volume(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
                       triangles, face_component, valid, constraint_valid, iterations):
    """Simulate a float32 surface step with the standalone particle interface."""
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    arrays = (position, velocity, acceleration, inv_mass, rest_volume, compliance)
    if any(field.dtype != np.float32 for field in arrays):
        raise TypeError('expected float32 particle and component arrays')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching (E, P, 3) vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E, P) weights and validity')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse mass')
    if (rest_volume.ndim != 2 or len(rest_volume) != len(position) or compliance.shape != rest_volume.shape
            or constraint_valid.shape != rest_volume.shape or constraint_valid.dtype != np.bool_):
        raise ValueError('expected (E, C) parameters and validity')
    model = SurfaceModel(position.shape[1], rest_volume.shape[1], triangles, face_component, iterations)
    kernel = build(model)
    for component in np.unique(face_component):
        nodes = np.unique(triangles[face_component == component])
        active = constraint_valid[:, component] & valid[:, nodes].all(axis=1)
        softness = compliance[active, component]
        if not (np.isfinite(rest_volume[active, component]).all() and np.isfinite(softness).all()
                and (softness >= 0).all()):
            raise ValueError('expected finite targets and finite nonnegative compliance')
    data = SimpleNamespace(nenv=len(position), timestep=np.broadcast_to(step, (len(position), 3)),
                           original_position=position, initial_velocity=velocity, acceleration=acceleration,
                           inv_mass=inv_mass, rest_volume=rest_volume, compliance=compliance, valid=valid,
                           constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    if not batches:
        return SurfaceVolumeStep(position.copy(), position.copy(), velocity.copy(), rest_volume.copy())
    values = [np.concatenate(parts)[:len(position), 0] for parts in zip(*batches, strict=True)]
    return SurfaceVolumeStep(*values[:3], values[3][..., 0])
