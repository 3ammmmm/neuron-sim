"""Snapshot valve exchange and explicit pressure loading on closed shells."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_scale_add
from neuron_sim.pbd.shape.pbd_connected_chambers.kernel import _positive, _topology
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_chamber_valves',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass', 'valid',
                   'initial_inventory', 'external_pressure', 'conductance', 'opening', 'one_way'),
                  ('position', 'velocity', 'inventory', 'volume', 'pressure', 'flow', 'load_pressure', 'node_force'))


def _surface(cx, topology, points):
    faces, labels, anchors, _, _ = topology
    first, second, third = (conv.gather_static(cx, points, nodes) for nodes in faces.T)
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    normal = emit_cross(cx, second, third)
    cx.release(second)
    cx.release(third)
    origin = conv.gather_static(cx, points, anchors)
    cx.issue('sub', first, first, origin)
    cx.release(origin)
    moment = emit_dot3(cx, first, normal)
    cx.release(first)
    volume = cx.fields['volume']
    cx.issue('fill', volume, volume, 0.)
    conv.scatter_add_static(cx, volume, labels, moment)
    cx.issue('scale', volume, volume, 1 / 6)
    cx.release(moment)
    return normal


def _route(cx, balance, endpoints, reverse, amount):
    backward = cx.select(reverse, amount, 0.)
    forward = cx.binary('sub', amount, backward)
    for index, (left, right) in enumerate(endpoints):
        for chamber, part in ((left, forward), (right, backward)):
            row = balance.rows(int(chamber), 1)
            cx.issue('add', row, row, part.rows(index, 1))
    cx.release(backward)
    cx.release(forward)


def _exchange(cx, valves):
    fields = cx.fields
    initial, updated = fields['initial_inventory'], fields['inventory']
    if not len(valves):
        cx.issue('copy', updated, initial)
        return
    step = fields['timestep'].cols(0)
    pressure = emit_div(cx, initial, fields['volume'])
    left, right = (conv.gather_static(cx, pressure, nodes) for nodes in valves.T)
    cx.release(pressure)
    cx.issue('sub', left, left, right)
    cx.release(right)
    negative = cx.binary('lt', left, 0.)
    blocked = cx.select(fields['one_way'], negative, 0.)
    zero = cx.binary('fill', left, 0.)
    cx.issue('copy_if', left, zero, blocked)
    for tile in (negative, zero, blocked):
        cx.release(tile)
    request = cx.binary('mul_rows', fields['conductance'], step)
    cx.issue('mul', request, request, fields['opening'])
    cx.issue('mul', request, request, left)
    cx.release(left)
    reverse = cx.binary('lt', request, 0.)
    outgoing = cx.binary('fill', initial, 0.)
    amount = cx.binary('abs', request)
    _route(cx, outgoing, valves, reverse, amount)
    cx.release(amount)

    limited = cx.binary('greater', outgoing, initial)
    debit = cx.select(limited, initial, outgoing)
    cx.issue('sub', updated, initial, debit)
    cx.release(debit)
    safe = cx.select(limited, outgoing, 1.)
    cx.release(outgoing)
    ratio = emit_div(cx, initial, safe)
    scale = cx.select(limited, ratio, 1.)
    for tile in (safe, ratio, limited):
        cx.release(tile)
    left, right = (conv.gather_static(cx, scale, nodes) for nodes in valves.T)
    cx.release(scale)
    cx.issue('copy_if', left, right, reverse)
    cx.issue('mul', request, request, left)
    cx.release(left)
    cx.release(right)
    transfer = cx.binary('abs', request)
    _route(cx, updated, valves[:, ::-1], reverse, transfer)
    cx.release(transfer)
    cx.release(reverse)
    duration = cx.binary('fill', request, 1.)
    cx.issue('mul_rows', duration, duration, step)
    flow = emit_div(cx, request, duration)
    cx.issue('copy', fields['flow'], flow)
    for tile in (duration, request, flow):
        cx.release(tile)


def _advance(cx):
    fields = cx.fields
    step, original, moved = fields['timestep'], fields['original_position'], fields['position']
    weights = cx.select(fields['valid'], fields['inv_mass'], 0.)
    moving = _positive(cx, weights)
    square = cx.binary('mul', step.cols(0), step.cols(0))
    cx.issue('mul_rows', weights, weights, square)
    cx.release(square)
    prediction = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', prediction, fields['initial_velocity'], prediction)
    cx.issue('mul_rows', prediction, prediction, step)
    cx.issue('add', prediction, original, prediction)
    corrected = emit_scale_add(cx, prediction, weights, fields['node_force'])
    cx.release(prediction)
    cx.release(weights)
    cx.issue('fill', moved, moved, 0.)
    for axis in range(3):
        cx.issue('copy_if', moved.cols(axis), original.cols(axis), fields['valid'])
        cx.issue('copy_if', moved.cols(axis), corrected.cols(axis), moving)
    cx.release(corrected)
    delta = cx.binary('sub', moved, original)
    duration = cx.binary('fill', delta, 1.)
    cx.issue('mul_rows', duration, duration, step)
    recovered = emit_div(cx, delta, duration)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), moving)
    for tile in (moving, delta, duration, recovered):
        cx.release(tile)


def emit(cx, model, constants):
    topology, valves = model
    faces, labels = topology[:2]
    fields = cx.fields
    normal = _surface(cx, topology, fields['original_position'])
    _exchange(cx, valves)
    load = emit_div(cx, fields['inventory'], fields['volume'])
    cx.issue('copy', fields['load_pressure'], load)
    cx.issue('sub', load, load, fields['external_pressure'])
    gauge = conv.gather_static(cx, load, labels)
    cx.release(load)
    for axis in range(3):
        column = normal.cols(axis)
        cx.issue('mul', column, column, gauge)
    cx.release(gauge)
    cx.issue('scale', normal, normal, 1 / 6)
    force = fields['node_force']
    cx.issue('fill', force, force, 0.)
    for index, face in enumerate(faces.tolist()):
        for node in face:
            row = force.rows(node, 1)
            cx.issue('add', row, row, normal.rows(index, 1))
    cx.release(normal)
    _advance(cx)
    cx.release(_surface(cx, topology, fields['position']))
    pressure = emit_div(cx, fields['inventory'], fields['volume'])
    cx.issue('copy', fields['pressure'], pressure)
    cx.release(pressure)


def build(m, G=1):
    """Specialize (triangles, face_chamber, nparticle, valves) for valid outward shells."""
    triangles, labels, particles, valves = m
    if not isinstance(particles, (int, np.integer)) or isinstance(particles, bool) or particles < 1:
        raise ValueError('expected a positive particle count')
    topology = _topology(triangles, labels, particles)
    chambers = len(topology[-1])
    valves = np.asarray(valves)
    if (valves.ndim != 2 or valves.shape[1] != 2 or valves.dtype.kind not in 'iu'
            or any(not (0 <= left < chambers and 0 <= right < chambers and left != right)
                   for left, right in valves.tolist())):
        raise ValueError('expected distinct valid chamber endpoints (M,2)')
    cx = conv.Context(G)
    vectors = ('original_position', 'initial_velocity', 'acceleration', 'position', 'velocity', 'node_force')
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('conductance', 'opening', 'one_way', 'flow'):
            if not len(valves):
                continue
            rows = len(valves)
        elif name in (*vectors, 'valid', 'inv_mass'):
            rows = int(particles)
        else:
            rows = 1 if name == 'timestep' else chambers
        width = 3 if name in (*vectors, 'timestep') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ('valid', 'one_way') else nl.float32)
    emit(cx, (topology, valves), ())
    reads = tuple(name for name in BINDING.reads if name in cx.fields)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(writes)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError('valve slots exceed SBUF capacity')

    def launch(args):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    @nki.jit
    def chamber_valves(timestep, original_position, initial_velocity, acceleration, inv_mass, valid,
                       initial_inventory, external_pressure, conductance, opening, one_way):
        return launch((timestep, original_position, initial_velocity, acceleration, inv_mass, valid,
                       initial_inventory, external_pressure, conductance, opening, one_way))

    @nki.jit
    def sealed(timestep, original_position, initial_velocity, acceleration, inv_mass, valid,
               initial_inventory, external_pressure):
        return launch((timestep, original_position, initial_velocity, acceleration, inv_mass, valid,
                       initial_inventory, external_pressure))

    inputs = tuple(np.int32 if name in ('valid', 'one_way') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       chamber_valves if len(valves) else sealed, shapes[:len(reads)], inputs, reads, writes)
