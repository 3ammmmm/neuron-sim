"""Fused prediction, ordered compliant chamber sweeps and final diagnostics."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_connected_chambers',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass',
                   'reference_volume', 'coefficient', 'external_pressure', 'compliance', 'region_group',
                   'valid', 'constraint_valid', 'face_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'region_volume',
                   'group_volume', 'pressure', 'target_volume', 'gradient', 'group_valid'))


def _topology(triangles, face_region, particles):
    faces, labels = np.asarray(triangles), np.asarray(face_region)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu'
            or any(not 0 <= node < particles for node in faces.flat)):
        raise ValueError('expected triangle indices in particle range')
    if labels.shape != (len(faces),) or labels.dtype.kind not in 'iu':
        raise ValueError('expected one integer region per face')
    regions = sorted(set(labels.tolist()))
    if regions != list(range(len(regions))):
        raise ValueError('expected consecutive region indices starting at zero')
    owners, pairs, anchors, shells = {}, [], [], []
    for region in regions:
        indices = np.flatnonzero(labels == region).tolist()
        shells.append((indices, sorted(set(faces[indices].ravel().tolist()))))
        anchors.append(int(faces[indices[0], 0]))
        edges = {}
        for index in indices:
            vertices = faces[index].tolist()
            key = tuple(sorted(vertices))
            if len(set(key)) != 3:
                raise ValueError('degenerate triangle')
            pivot = vertices.index(key[0])
            winding = vertices[(pivot + 1) % 3] == key[1]
            if key in owners:
                other, orientation = owners[key]
                if orientation is None or orientation == winding or labels[other] == region:
                    raise ValueError('expected two opposite sides of a shared wall')
                pairs.append((other, index))
                owners[key] = other, None
            else:
                owners[key] = index, winding
            for edge in zip(vertices, vertices[1:] + vertices[:1], strict=True):
                if edge in edges:
                    raise ValueError('duplicate directed edge')
                edges[edge] = index
        neighbors = {index: [] for index in indices}
        for edge, index in edges.items():
            if edge[::-1] not in edges:
                raise ValueError('open chamber')
            neighbors[index].append(edges[edge[::-1]])
        pending = [indices[0]]
        while pending:
            pending.extend(neighbors.pop(pending.pop(), ()))
        if neighbors:
            raise ValueError('disconnected shell')
    return faces.astype(int), labels.astype(int), np.asarray(anchors)[labels], pairs, shells


def _sum(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(index, 1))
    return total


def _positive(cx, values):
    zero = cx.binary('fill', values, 0.)
    result = cx.binary('greater', values, zero)
    cx.release(zero)
    return result


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    moving = _positive(cx, mass)
    weights = cx.select(fields['valid'], mass, 0.)
    step = fields['timestep']
    delta = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', delta, fields['initial_velocity'], delta)
    cx.issue('mul_rows', delta, delta, step)
    cx.issue('add', delta, fields['original_position'], delta)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        column = fields['position'].cols(axis)
        cx.issue('copy', column, fields['original_position'].cols(axis))
        cx.issue('copy_if', column, delta.cols(axis), moving)
        cx.issue('copy_if', predicted.cols(axis), column, fields['valid'])
    cx.issue('copy', fields['position'], predicted)
    cx.release(delta)
    cx.release(moving)
    return weights


def _membership(cx, topology, group, gas, valid, alpha):
    _, labels, _, pairs, _ = topology
    fields = cx.fields
    selected = cx.binary('ge', fields['region_group'], group)
    upper = cx.binary('le', fields['region_group'], group)
    cx.issue('mul', selected, selected, upper)
    cx.release(upper)
    count = _sum(cx, selected)
    nonempty = _positive(cx, count)
    cx.release(count)
    enabled = cx.select(fields['constraint_valid'].rows(group, 1), nonempty, 0.)
    cx.release(nonempty)
    for region in range(selected.shape[0]):
        ok = cx.select(selected.rows(region, 1), valid.rows(region, 1), 1.)
        cx.issue('mul', enabled, enabled, ok)
        cx.release(ok)
    cx.issue('mul_rows', selected, selected, enabled)
    contents = cx.select(selected, gas, 0.)
    amount = _sum(cx, contents)
    cx.release(contents)
    outside = cx.select(enabled, fields['external_pressure'].rows(group, 1), 1.)
    target = emit_div(cx, amount, outside)
    cx.issue('copy', fields['target_volume'].rows(group, 1), target)
    cx.release(target)
    cx.release(outside)
    softness = cx.select(enabled, alpha.rows(group, 1), 0.)
    exterior = conv.gather_static(cx, selected, labels)
    for first, second in pairs:
        left, right = exterior.rows(first, 1), exterior.rows(second, 1)
        both = cx.binary('mul', left, right)
        cx.issue('sub', left, left, both)
        cx.issue('sub', right, right, both)
        cx.release(both)
    return selected, enabled, exterior, amount, softness


def _geometry(cx, topology):
    faces, labels, anchors, _, _ = topology
    points = cx.fields['position']
    start, middle, end, origin = [conv.gather_static(cx, points, nodes) for nodes in (*faces.T, anchors)]
    cx.issue('sub', middle, middle, start)
    cx.issue('sub', end, end, start)
    normal = emit_cross(cx, middle, end)
    cx.release(middle)
    cx.release(end)
    cx.issue('sub', start, start, origin)
    cx.release(origin)
    moment = emit_dot3(cx, start, normal)
    cx.release(start)
    volumes = cx.binary('fill', cx.fields['region_volume'], 0.)
    conv.scatter_add_static(cx, volumes, labels, moment)
    cx.release(moment)
    cx.issue('scale', volumes, volumes, 1 / 6)
    return volumes, normal


def _joint(cx, faces, exterior, normal, gradient):
    masked = cx.binary('fill', normal, 0.)
    for axis in range(3):
        cx.issue('copy_if', masked.cols(axis), normal.cols(axis), exterior)
    cx.issue('fill', gradient, gradient, 0.)
    for index, face in enumerate(faces.tolist()):
        for node in face:
            row = gradient.rows(node, 1)
            cx.issue('add', row, row, masked.rows(index, 1))
    cx.issue('scale', gradient, gradient, 1 / 6)
    cx.release(masked)


def _project(cx, group, weights, gradient, active, total, softness):
    fields = cx.fields
    multiplier = fields['multiplier'].rows(group, 1)
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, weights)
    response = _sum(cx, terms)
    cx.release(terms)
    movable = _positive(cx, response)
    cx.issue('mul', movable, movable, active)
    cx.issue('add', response, response, softness)
    safe = cx.select(movable, response, 1.)
    cx.release(response)
    residual = cx.binary('sub', fields['target_volume'].rows(group, 1), total)
    penalty = cx.binary('mul', softness, multiplier)
    cx.issue('sub', residual, residual, penalty)
    cx.release(penalty)
    numerator = cx.select(movable, residual, 0.)
    cx.release(residual)
    cx.release(movable)
    change = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    cx.issue('add', multiplier, multiplier, change)
    scale = cx.binary('mul_rows', weights, change)
    cx.release(change)
    nonzero = cx.binary('mask_bits', scale, 0x7fffffff)
    for axis in range(3):
        point = fields['position'].cols(axis)
        updated = cx.binary('mul', gradient.cols(axis), scale)
        cx.issue('add', updated, point, updated)
        cx.issue('copy_if', point, updated, nonzero)
        cx.release(updated)
    cx.release(nonzero)
    cx.release(scale)


def emit(cx, model, constants):
    topology, groups, iterations = model
    faces, _, _, _, shells = topology
    fields = cx.fields
    weights = _predict(cx)
    particles = weights.shape[0]
    valid = cx.binary('fill', fields['region_volume'], 1.)
    nodes_ok = cx.binary('copy', fields['valid'])
    faces_ok = cx.binary('copy', fields['face_valid'])
    for region, (indices, nodes) in enumerate(shells):
        row = valid.rows(region, 1)
        for index in indices:
            cx.issue('mul', row, row, faces_ok.rows(index, 1))
        for node in nodes:
            cx.issue('mul', row, row, nodes_ok.rows(node, 1))
    cx.release(nodes_ok)
    cx.release(faces_ok)
    gas = cx.binary('mul', fields['reference_volume'], fields['coefficient'])
    step = fields['timestep'].cols(0)
    square = cx.binary('mul', step, step)
    denom = cx.binary('fill', fields['compliance'], 1.)
    cx.issue('mul_rows', denom, denom, square)
    alpha = emit_div(cx, fields['compliance'], denom)
    cx.release(denom)
    cx.release(square)
    memberships = [_membership(cx, topology, group, gas, valid, alpha) for group in range(groups)]
    for tile in (gas, valid, alpha):
        cx.release(tile)
    for name in ('multiplier', 'region_volume'):
        cx.issue('fill', fields[name], fields[name], 0.)
    for sweep in range(iterations + 1):
        final = sweep == iterations
        for group, (selected, enabled, exterior, amount, softness) in enumerate(memberships):
            if not final or group == 0:
                volumes, normal = _geometry(cx, topology)
            gradient = fields['gradient'].rows(group * particles, particles)
            _joint(cx, faces, exterior, normal, gradient)
            included = cx.select(selected, volumes, 0.)
            total = _sum(cx, included)
            positive = _positive(cx, volumes)
            checks = cx.select(selected, positive, 1.)
            cx.release(positive)
            active = cx.binary('copy', enabled)
            for region in range(selected.shape[0]):
                cx.issue('mul', active, active, checks.rows(region, 1))
            cx.release(checks)
            if final:
                cx.issue('add', fields['region_volume'], fields['region_volume'], included)
                cx.issue('copy', fields['group_volume'].rows(group, 1), total)
                cx.issue('copy', fields['group_valid'].rows(group, 1), active)
                safe = cx.select(active, total, 1.)
                pressure = emit_div(cx, amount, safe)
                output = fields['pressure'].rows(group, 1)
                cx.issue('fill', output, output, 0.)
                cx.issue('copy_if', output, pressure, active)
                cx.release(pressure)
                cx.release(safe)
            else:
                _project(cx, group, weights, gradient, active, total, softness)
            for tile in (included, total, active):
                cx.release(tile)
            if not final or group == groups - 1:
                cx.release(volumes)
                cx.release(normal)
    for membership in memberships:
        for tile in membership:
            cx.release(tile)
    displacement = cx.binary('sub', fields['position'], fields['original_position'])
    duration = cx.binary('fill', displacement, 1.)
    cx.issue('mul_rows', duration, duration, fields['timestep'])
    velocity = emit_div(cx, displacement, duration)
    moving = _positive(cx, weights)
    cx.issue('fill', fields['velocity'], fields['velocity'], 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), velocity.cols(axis), moving)
    for tile in (velocity, displacement, duration, weights, moving):
        cx.release(tile)


def build(m, G=1):
    """Build for (triangles, face_region, nparticle, ngroup, iterations), not runtime membership."""
    triangles, face_region, nparticle, ngroup, iterations = m
    if not all(isinstance(value, (int, np.integer)) and not isinstance(value, bool)
               for value in (nparticle, ngroup, iterations)) or min(nparticle, ngroup, iterations + 1) < 1:
        raise ValueError('expected positive counts and nonnegative iterations')
    topology = _topology(triangles, face_region, nparticle)
    regions = len(topology[-1])
    cx = conv.Context(G)
    vectors = ('original_position', 'initial_velocity', 'acceleration', 'predicted_position', 'position', 'velocity')
    integers = ('region_group', 'valid', 'face_valid', 'constraint_valid', 'group_valid')
    for name in (*BINDING.reads, *BINDING.writes):
        if name in (*vectors, 'inv_mass', 'valid'):
            rows = nparticle
        elif name in ('reference_volume', 'coefficient', 'region_group', 'region_volume'):
            rows = regions
        else:
            rows = {'face_valid': len(triangles), 'timestep': 1, 'gradient': ngroup * nparticle}.get(name, ngroup)
        width = 3 if name in (*vectors, 'timestep', 'gradient') else 1
        cx.fields[name] = cx.temp(int(rows), width, nl.int32 if name in integers else nl.float32)
    emit(cx, (topology, ngroup, iterations), ())
    ops, shapes, dtypes = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError('chamber slots exceed SBUF capacity')

    @nki.jit
    def chambers(timestep, original_position, initial_velocity, acceleration, inv_mass, reference_volume,
                 coefficient, external_pressure, compliance, region_group, valid, constraint_valid, face_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       reference_volume, coefficient, external_pressure, compliance, region_group,
                                       valid, constraint_valid, face_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       chambers, shapes[:len(inputs)], inputs)
