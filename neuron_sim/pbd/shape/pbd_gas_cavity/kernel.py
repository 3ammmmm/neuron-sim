"""One resident XPBD step for closed, fixed-mass gas cavities."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class GasCavityStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    volume: np.ndarray
    pressure: np.ndarray
    node_force: np.ndarray
    next_volume: np.ndarray
    boundary_work: np.ndarray
    next_internal_energy: np.ndarray
    next_temperature: np.ndarray
    next_pressure: np.ndarray
    cavity_valid: np.ndarray


class Model(NamedTuple):
    particles: int
    cavities: int
    triangles: np.ndarray
    labels: np.ndarray
    endpoints: np.ndarray
    iterations: int
    timestep: np.float32


BINDING = Binding('pbd_gas_cavity',
                  ('initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'internal_energy',
                   'gas_mass', 'specific_heat', 'gamma', 'external_pressure', 'rest_length', 'compliance',
                   'enabled', 'valid', 'constraint_valid'), GasCavityStep._fields)


def _anchors(model):
    owners = {}
    anchors = []
    for label in range(model.cavities):
        faces = model.triangles[model.labels == label].tolist()
        edges = {}
        for index, face in enumerate(faces):
            key = tuple(sorted(face))
            pivot = face.index(key[0])
            orientation = face[pivot - 1] < face[(pivot + 1) % 3]
            if len(set(face)) != 3 or (key in owners and owners[key] != (not orientation)):
                raise ValueError('degenerate or inconsistently shared triangle')
            owners[key] = None if key in owners else orientation
            for pair in zip(face, face[1:] + face[:1], strict=True):
                if pair in edges:
                    raise ValueError('duplicate directed edge')
                edges[pair] = index
        neighbors = [set() for _ in faces]
        for (start, end), index in edges.items():
            if (end, start) not in edges:
                raise ValueError('open shell')
            neighbors[index].add(edges[end, start])
        seen = set()
        pending = {0} if faces else set()
        while pending:
            index = pending.pop()
            seen.add(index)
            pending.update(neighbors[index] - seen)
        if not faces or len(seen) != len(faces):
            raise ValueError('expected one closed shell per cavity')
        anchors.append(faces[0][0])
    return np.asarray(anchors)[model.labels]


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _measure(cx, model, anchors, points, enabled, volume):
    start, middle, end = (conv.gather_static(cx, points, column) for column in model.triangles.T)
    cx.issue('sub', middle, middle, start)
    cx.issue('sub', end, end, start)
    normal = emit_cross(cx, middle, end)
    _release(cx, middle, end)
    origin = conv.gather_static(cx, points, anchors)
    cx.issue('sub', start, start, origin)
    moment = emit_dot3(cx, start, normal)
    _release(cx, start, origin)
    total = cx.binary('fill', volume, 0.)
    conv.scatter_add_static(cx, total, model.labels, moment)
    cx.issue('scale', total, total, 1 / 6)
    cx.issue('fill', volume, volume, 0.)
    cx.issue('copy_if', volume, total, enabled)
    _release(cx, moment, total)
    active = _positive(cx, volume)
    finite = cx.binary('lt', volume, float('inf'))
    cx.issue('mul', active, active, finite)
    cx.release(finite)
    return active, normal


def _divide(cx, numerator, denominator, active, dst):
    safe = cx.select(active, denominator, 1.)
    quotient = emit_div(cx, numerator, safe, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.issue('fill', dst, dst, 0.)
    cx.issue('copy_if', dst, quotient, active)
    _release(cx, safe, quotient)


def _load(cx, model, normal, active):
    fields = cx.fields
    difference = cx.binary('sub', fields['pressure'], fields['external_pressure'])
    load = conv.gather_static(cx, difference, model.labels)
    mask = conv.gather_static(cx, active, model.labels)
    cx.issue('scale', normal, normal, 1 / 6)
    corner = _scale(cx, load, normal)
    cx.issue('fill', normal, normal, 0.)
    for axis in range(3):
        cx.issue('copy_if', normal.cols(axis), corner.cols(axis), mask)
    _release(cx, difference, load, mask, corner)
    force = fields['node_force']
    cx.issue('fill', force, force, 0.)
    for index, face in enumerate(model.triangles.tolist()):
        for node in face:
            target = force.rows(node, 1)
            cx.issue('add', target, target, normal.rows(index, 1))
    cx.release(normal)


def _project(cx, model, mass):
    fields = cx.fields
    points, multiplier = fields['position'], fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    if not model.iterations or not len(model.endpoints):
        return
    left, right = model.endpoints.T
    first, second = (conv.gather_static(cx, mass, column) for column in (left, right))
    weight = cx.binary('add', first, second)
    active = _positive(cx, weight)
    for column in (left, right):
        valid = conv.gather_static(cx, fields['valid'], column)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    enabled = cx.select(fields['constraint_valid'], active, 0.)
    cx.release(active)
    alpha = cx.binary('scale', fields['compliance'], float(1 / (model.timestep * model.timestep)))
    cx.issue('add', weight, weight, alpha)
    for _ in range(model.iterations):
        for index, (start, end) in enumerate(model.endpoints.tolist()):
            origin, target = points.rows(start, 1), points.rows(end, 1)
            delta = cx.binary('sub', origin, target)
            length = _normalize(cx, delta)
            solve = _positive(cx, length)
            cx.issue('mul', solve, solve, enabled.rows(index, 1))
            current = multiplier.rows(index, 1)
            residual = cx.binary('mul', alpha.rows(index, 1), current)
            cx.issue('sub', length, fields['rest_length'].rows(index, 1), length)
            cx.issue('sub', residual, length, residual)
            change = cx.temp(1, 1)
            _divide(cx, residual, weight.rows(index, 1), solve, change)
            cx.issue('add', current, current, change)
            correction = _scale(cx, change, delta)
            _release(cx, length, residual, change, delta)
            for op, point, masses in (('add', origin, first), ('sub', target, second)):
                inverse = masses.rows(index, 1)
                movable = _positive(cx, inverse)
                cx.issue('mul', movable, movable, solve)
                updated = _scale(cx, inverse, correction)
                cx.issue(op, updated, point, updated)
                for axis in range(3):
                    cx.issue('copy_if', point.cols(axis), updated.cols(axis), movable)
                _release(cx, movable, updated)
            _release(cx, solve, correction)
    _release(cx, first, second, weight, enabled, alpha)


def _advance(cx, model, initial):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = _positive(cx, mass)
    work = _scale(cx, mass, fields['node_force'])
    cx.issue('add', work, fields['acceleration'], work)
    cx.issue('scale', work, work, float(model.timestep))
    cx.issue('add', work, fields['initial_velocity'], work)
    cx.issue('scale', work, work, float(model.timestep))
    cx.issue('add', work, initial, work)
    predicted, points = fields['predicted_position'], fields['position']
    cx.issue('copy', predicted, initial)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', points, predicted)
    _project(cx, model, mass)
    speed = cx.binary('sub', points, initial)
    cx.issue('scale', speed, speed, float(1 / model.timestep))
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), speed.cols(axis), dynamic)
    _release(cx, speed, mass, dynamic)


def emit(cx, model, constants):
    fields = cx.fields
    anchors = _anchors(model)
    initial = cx.binary('fill', fields['initial_position'], 0.)
    for axis in range(3):
        cx.issue('copy_if', initial.cols(axis), fields['initial_position'].cols(axis), fields['valid'])
    enabled = cx.binary('copy', fields['enabled'])
    valid = cx.binary('copy', fields['valid'])
    corners = zip(model.labels.repeat(3).tolist(), model.triangles.ravel().tolist(), strict=True)
    for label, node in sorted(set(corners)):
        row = enabled.rows(label, 1)
        cx.issue('mul', row, row, valid.rows(node, 1))
    cx.release(valid)
    active, normal = _measure(cx, model, anchors, initial, enabled, fields['volume'])
    factor = cx.binary('offset', fields['gamma'], -1.)
    numerator = cx.binary('mul', factor, fields['internal_energy'])
    _divide(cx, numerator, fields['volume'], active, fields['pressure'])
    _load(cx, model, normal, active)
    _advance(cx, model, initial)
    cx.release(initial)
    final = fields['next_volume']
    settled, normal = _measure(cx, model, anchors, fields['position'], enabled, final)
    _release(cx, enabled, normal)
    cx.issue('mul', settled, settled, active)
    cx.issue('copy', fields['cavity_valid'], settled)
    work, energy = fields['boundary_work'], fields['next_internal_energy']
    delta = cx.binary('sub', final, fields['volume'])
    cx.issue('mul', delta, fields['pressure'], delta)
    cx.issue('fill', work, work, 0.)
    cx.issue('copy_if', work, delta, settled)
    cx.issue('copy', energy, fields['internal_energy'])
    cx.issue('sub', delta, energy, work)
    cx.issue('copy_if', energy, delta, settled)
    capacity = cx.binary('mul', fields['gas_mass'], fields['specific_heat'])
    _divide(cx, energy, capacity, settled, fields['next_temperature'])
    cx.issue('mul', numerator, factor, energy)
    _divide(cx, numerator, final, settled, fields['next_pressure'])
    _release(cx, active, settled, factor, numerator, delta, capacity)


def build(model, G=1):
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('valid', 'inv_mass'):
            rows, width = model.particles, 1
        elif name in ('initial_position', 'initial_velocity', 'acceleration', 'predicted_position',
                      'position', 'velocity', 'node_force'):
            rows, width = model.particles, 3
        elif name in ('rest_length', 'compliance', 'constraint_valid', 'multiplier'):
            rows, width = max(1, len(model.endpoints)), 1
        else:
            rows, width = model.cavities, 1
        mask = name in ('enabled', 'valid', 'constraint_valid', 'cavity_valid')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def gas_kernel(position, velocity, acceleration, inv_mass, internal_energy, gas_mass, specific_heat,
                   gamma, external_pressure, rest_length, compliance, enabled, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, internal_energy, gas_mass,
                                       specific_heat, gamma, external_pressure, rest_length, compliance,
                                       enabled, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       gas_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,) * 3)


def prepare(timestep, position, velocity, acceleration, inv_mass, triangles, face_cavity,
            internal_energy, gas_mass, specific_heat, gamma, external_pressure, cavity_valid,
            rest_length, compliance, endpoints, valid, constraint_valid, iterations):
    """Bind static topology and pack unmodified state; no geometric inputs are derived here."""
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration)):
        raise ValueError('expected matching particle vectors')
    envs, particles = position.shape[:2]
    if valid.shape != (envs, particles) or inv_mass.shape != valid.shape or valid.dtype != bool:
        raise ValueError('expected particle weights and boolean validity')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse mass')
    gas = internal_energy, gas_mass, specific_heat, gamma, external_pressure
    if (cavity_valid.ndim != 2 or len(cavity_valid) != envs or cavity_valid.dtype != bool
            or any(field.shape != cavity_valid.shape for field in gas)):
        raise ValueError('expected matching gas arrays')
    cavities = cavity_valid.shape[1]
    for nodes, width in ((triangles, 3), (endpoints, 2)):
        if (nodes.ndim != 2 or nodes.shape[1] != width or nodes.dtype.kind not in 'iu'
                or (nodes < 0).any() or (nodes >= particles).any()):
            raise ValueError('invalid particle indices')
    if (face_cavity.shape != (len(triangles),) or face_cavity.dtype.kind not in 'iu'
            or (face_cavity < 0).any() or (face_cavity >= cavities).any()):
        raise ValueError('invalid cavity labels')
    if constraint_valid.dtype != bool or any(field.shape != (envs, len(endpoints))
                                             for field in (rest_length, compliance, constraint_valid)):
        raise ValueError('expected matching constraint arrays')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass,
                                                   *gas, rest_length, compliance)):
        raise TypeError('expected float32 state')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    for values in (rest_length[active], compliance[active]):
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError('invalid constraint parameters')
    if not len(endpoints):
        rest_length = compliance = np.zeros((envs, 1), np.float32)
        constraint_valid = np.zeros((envs, 1), bool)
    model = Model(particles, cavities, triangles, face_cavity, endpoints, int(iterations), dt[()])
    data = SimpleNamespace(nenv=envs, initial_position=position, initial_velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, internal_energy=internal_energy,
                           gas_mass=gas_mass, specific_heat=specific_heat, gamma=gamma,
                           external_pressure=external_pressure, enabled=cavity_valid, valid=valid,
                           rest_length=rest_length, compliance=compliance, constraint_valid=constraint_valid)
    return model, data


def unpack(model, data, batches):
    arrays = []
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        array = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
        if array.shape[-1] == 1:
            array = array[..., 0]
        if name == 'multiplier':
            array = array[:, :len(model.endpoints)]
        if name == 'cavity_valid':
            array = array.astype(bool)
        arrays.append(array)
    result = GasCavityStep(*arrays)
    active = np.isfinite(result.volume) & (result.volume > 0)
    gas = data.internal_energy, data.gas_mass, data.specific_heat, data.gamma, data.external_pressure
    if (any(not np.isfinite(field[active]).all() for field in gas) or (data.internal_energy[active] < 0).any()
            or (data.gas_mass[active] <= 0).any() or (data.specific_heat[active] <= 0).any()
            or (data.gamma[active] <= 1).any() or (data.external_pressure[active] < 0).any()):
        raise ValueError('invalid active gas parameters')
    if (result.next_internal_energy[result.cavity_valid] < 0).any():
        raise ValueError('boundary work exceeds internal energy; reduce timestep')
    return result


def pbd_gas_cavity(timestep, position, velocity, acceleration, inv_mass, triangles, face_cavity,
                   internal_energy, gas_mass, specific_heat, gamma, external_pressure, cavity_valid,
                   rest_length, compliance, endpoints, valid, constraint_valid, iterations):
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, triangles, face_cavity,
                          internal_energy, gas_mass, specific_heat, gamma, external_pressure, cavity_valid,
                          rest_length, compliance, endpoints, valid, constraint_valid, iterations)
    kernel = build(model)
    if not data.nenv:
        return GasCavityStep(position.copy(), position.copy(), velocity.copy(), rest_length.copy(),
                             internal_energy.copy(), internal_energy.copy(), position.copy(),
                             *(internal_energy.copy() for _ in range(5)), cavity_valid.copy())
    return unpack(model, data, [kernel.simulate_batch(*args) for args in kernel.batches(data)])
