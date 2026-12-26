"""Isothermal cloth chambers with simultaneous, inventory-limited exchange."""

from collections import namedtuple
from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('cloth_chamber_exchange', ('position', 'gas', 'conductance', 'dt', 'external_pressure', 'active'),
                  ('volume', 'valid', 'initial_pressure', 'flux', 'transfer', 'gas', 'pressure',
                   'face_force', 'node_force'))
ClothChamberExchange = namedtuple('ClothChamberExchange', BINDING.writes)


def _topology(faces, sides, openings, vertices, count):
    faces = np.asarray(faces)
    if faces.shape != (len(sides), 3) or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles')
    if any(not 0 <= node < vertices for node in faces.flat):
        raise IndexError('face vertex out of bounds')
    triangles = faces.tolist()
    if len({tuple(sorted(face)) for face in triangles}) != len(faces) or any(len(set(face)) != 3 for face in triangles):
        raise ValueError('expected distinct triangles')

    def pairs(values):
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[1] != 2 or array.dtype.kind != 'i':
            raise ValueError('expected signed integer chamber pairs')
        if any(not (-1 <= left < count and -1 <= right < count and left != right) for left, right in array):
            raise ValueError('invalid chamber pair')
        return array.tolist()

    sides = pairs(sides)
    shells = [[] for _ in range(count)]
    for index, pair in enumerate(sides):
        for side, chamber in enumerate(pair):
            if chamber >= 0:
                shells[chamber].append((index, side))
    for shell in shells:
        edges = {}
        for index, reverse in shell:
            nodes = triangles[index][::-1] if reverse else triangles[index]
            for edge in zip(nodes, nodes[1:] + nodes[:1], strict=True):
                if edge in edges:
                    raise ValueError('inconsistent face orientation')
                edges[edge] = index
        neighbors = {index: set() for index, _ in shell}
        for edge, index in edges.items():
            if edge[::-1] not in edges:
                raise ValueError('open chamber')
            neighbors[index].add(edges[edge[::-1]])
        pending = list(neighbors)[:1]
        while pending:
            current = pending.pop()
            pending.extend(neighbors.pop(current, ()))
        if not shell or neighbors:
            raise ValueError('expected one connected shell per chamber')
    return triangles, sides, shells, pairs(openings)


def _row(tile, index):
    return tile.rows(index, 1)


def _geometry(cx, faces, shells):
    fields = cx.fields
    position = fields['position']
    magnitude = cx.binary('abs', position)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    good = cx.temp(position.shape[0], 1)
    cx.issue('min_cols', good, finite)
    cx.release(finite)
    points = cx.binary('fill', position, 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), position.cols(axis), good)
    intact = cx.binary('copy', fields['active'])
    corners = []
    for nodes in zip(*faces, strict=True):
        mask = conv.gather_static(cx, good, nodes)
        cx.issue('mul', intact, intact, mask)
        cx.release(mask)
        corners.append(conv.gather_static(cx, points, nodes))
    cx.release(good)
    origin, first, second = corners
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    normal = emit_cross(cx, first, second)
    cx.release(first)
    cx.release(second)
    size = cx.binary('abs', normal)
    norm = cx.temp(len(faces), 1)
    cx.issue('sum_cols', norm, size)
    cx.release(size)
    zero = cx.binary('fill', norm, 0.)
    cx.issue('greater', norm, norm, zero)
    cx.release(zero)
    cx.issue('mul', intact, intact, norm)
    cx.release(norm)

    anchors, indices, owners, signs = [], [], [], []
    for chamber, shell in enumerate(shells):
        head, reverse = shell[0]
        anchor = faces[head][-1 if reverse else 0]
        for index, side in shell:
            anchors.append(anchor)
            indices.append(index)
            owners.append(chamber)
            signs.append(side)
    offsets = conv.gather_static(cx, origin, indices)
    cx.release(origin)
    bases = conv.gather_static(cx, points, anchors)
    cx.release(points)
    cx.issue('sub', offsets, offsets, bases)
    cx.release(bases)
    normals = conv.gather_static(cx, normal, indices)
    terms = emit_dot3(cx, offsets, normals)
    cx.release(offsets)
    cx.release(normals)
    volume = fields['volume']
    total = cx.binary('fill', volume, 0.)
    closed = cx.binary('fill', volume, 1.)
    for item, owner in enumerate(owners):
        subtotal, enabled = _row(total, owner), _row(closed, owner)
        cx.issue('sub' if signs[item] else 'add', subtotal, subtotal, _row(terms, item))
        cx.issue('mul', enabled, enabled, _row(intact, indices[item]))
    cx.release(intact)
    cx.release(terms)
    cx.issue('scale', total, total, 1 / 6)
    cx.issue('fill', volume, volume, 0.)
    cx.issue('copy_if', volume, total, closed)
    cx.release(total)
    cx.release(closed)
    return normal


def _ends(cx, values, outside, pairs):
    ends = []
    for indices in zip(*pairs, strict=True):
        tile = cx.temp(len(indices), 1)
        for index, chamber in enumerate(indices):
            cx.issue('copy', _row(tile, index), outside if chamber == -1 else _row(values, chamber))
        ends.append(tile)
    return ends


def _collect(cx, openings, template, amounts, negative, *, incoming=False):
    reverse = cx.select(negative, amounts, 0.)
    forward = cx.binary('sub', amounts, reverse)
    cx.issue('neg', reverse, reverse)
    contributions = (reverse, forward) if incoming else (forward, reverse)
    total = cx.binary('fill', template, 0.)
    for index, pair in enumerate(openings):
        for chamber, directed in zip(pair, contributions, strict=True):
            if chamber >= 0:
                target = _row(total, chamber)
                cx.issue('add', target, target, _row(directed, index))
    cx.release(forward)
    cx.release(reverse)
    return total


def _exchange(cx, openings, valid, gas):
    fields = cx.fields
    updated, transfer, flux = fields['gas'], fields['transfer'], fields['flux']
    if not openings:
        cx.issue('copy', updated, gas)
        for output in (transfer, flux):
            cx.issue('fill', output, output, 0.)
        return
    step = fields['dt']
    one = cx.binary('fill', step, 1.)
    start, end = _ends(cx, fields['initial_pressure'], fields['external_pressure'], openings)
    left, right = _ends(cx, valid, one, openings)
    cx.issue('mul', left, left, right)
    cx.release(right)
    cx.issue('sub', start, start, end)
    cx.release(end)
    demand = cx.binary('mul_rows', fields['conductance'], step)
    cx.issue('mul', demand, demand, start)
    cx.release(start)
    enabled = cx.select(left, demand, 0.)
    cx.release(demand)
    cx.release(left)
    negative = cx.binary('lt', enabled, 0.)
    total = _collect(cx, openings, gas, enabled, negative)
    limited = cx.binary('greater', total, gas)
    spent = cx.select(limited, gas, total)
    cx.issue('sub', updated, gas, spent)
    cx.release(spent)
    safe = cx.select(limited, total, 1.)
    cx.release(total)
    ratio = emit_div(cx, gas, safe)
    cx.release(safe)
    scale = cx.select(limited, ratio, 1.)
    cx.release(limited)
    cx.release(ratio)
    donor, other = _ends(cx, scale, one, openings)
    cx.release(scale)
    cx.issue('copy_if', donor, other, negative)
    cx.release(other)
    cx.issue('mul', transfer, enabled, donor)
    cx.release(donor)
    cx.release(enabled)
    received = _collect(cx, openings, gas, transfer, negative, incoming=True)
    cx.release(negative)
    cx.issue('add', updated, updated, received)
    cx.release(received)
    zero_step = cx.binary('le', step, 0.)
    safe = cx.select(zero_step, one, step)
    cx.release(one)
    cx.release(zero_step)
    steps = conv.gather_static(cx, safe, [0] * len(openings))
    cx.release(safe)
    rate = emit_div(cx, transfer, steps)
    cx.issue('copy', flux, rate)
    cx.release(rate)
    cx.release(steps)


def emit(cx, model, constants=()):
    faces, sides, shells, openings = model
    fields = cx.fields
    normal = _geometry(cx, faces, shells)
    volume = fields['volume']
    zero = cx.binary('fill', volume, 0.)
    valid = cx.binary('greater', volume, zero)
    cx.release(zero)
    cx.issue('copy', fields['valid'], valid)
    inverse = emit_recip_or(cx, volume, valid, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    gas = fields['gas']
    cx.issue('mul', fields['initial_pressure'], gas, inverse)
    fields['gas'] = cx.temp(*gas.shape)
    _exchange(cx, openings, valid, gas)
    cx.issue('mul', fields['pressure'], fields['gas'], inverse)
    cx.release(inverse)
    exterior = fields['external_pressure']
    boundary = conv.gather_static(cx, exterior, [0] * len(shells))
    cx.issue('copy_if', boundary, fields['pressure'], valid)
    cx.release(valid)
    minus, plus = _ends(cx, boundary, exterior, sides)
    cx.release(boundary)
    cx.issue('sub', minus, minus, plus)
    cx.release(plus)
    cx.issue('scale', normal, normal, 0.5)
    for axis in range(3):
        cx.issue('mul', fields['face_force'].cols(axis), normal.cols(axis), minus)
    cx.release(minus)
    cx.issue('scale', normal, fields['face_force'], 1 / 3)
    nodes = fields['node_force']
    cx.issue('fill', nodes, nodes, 0.)
    for index, face in enumerate(faces):
        for vertex in face:
            target = _row(nodes, vertex)
            cx.issue('add', target, target, _row(normal, index))
    cx.release(normal)


def build(faces, sides, openings, vertices, count, G=1):
    model = _topology(faces, sides, openings, vertices, count)
    cx = conv.Context(G)
    ports = max(1, len(openings))
    sizes = dict(position=(vertices, 3), conductance=(ports, 1), dt=(1, 1), external_pressure=(1, 1),
                 active=(len(faces), 1), flux=(ports, 1), transfer=(ports, 1), face_force=(len(faces), 3),
                 node_force=(vertices, 3))
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        dtype = nl.int32 if name in ('active', 'valid') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), dtype)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, gas, conductance, dt, external_pressure, active):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, gas, conductance, dt, external_pressure, active)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(BINDING.reads)], (np.float32,) * 5 + (np.int32,))


def cloth_chamber_exchange(position, faces, sides, gas, openings, conductance, dt, external_pressure=0,
                           active=True, *, G=1):
    """Run the float32 NKI simulator, returning one logical row per environment."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    if position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    nenv, vertices, _ = position.shape
    count = np.shape(gas)[-1]
    program = build(faces, sides, openings, vertices, count, G)

    def parameter(value, *tail):
        array = np.broadcast_to(np.asarray(value, np.float32), (nenv, *tail))
        if any(not isfinite(item) or item < 0 for item in array.flat):
            raise ValueError('expected finite nonnegative parameters')
        return array

    active = np.broadcast_to(active, (nenv, len(faces)))
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    ports = parameter(conductance, len(openings))
    data = SimpleNamespace(nenv=nenv, position=position, gas=parameter(gas, count), active=active,
                           conductance=ports if len(openings) else np.zeros((nenv, 1), np.float32),
                           dt=parameter(dt), external_pressure=parameter(external_pressure))
    shapes = ((count,), (count,), (count,), (len(openings),), (len(openings),), (count,), (count,),
              (len(faces), 3), (vertices, 3))
    results = [np.empty((nenv, *shape), bool if name == 'valid' else np.float32)
               for name, shape in zip(program.writes, shapes, strict=True)]
    batch = 128 * G
    for index, args in enumerate(program.batches(data)):
        for result, tile in zip(results, program.simulate_batch(*args), strict=True):
            target = result[index * batch:(index + 1) * batch]
            if target.size:
                target[:] = tile.reshape(batch, *target.shape[1:])[:len(target)]
    return ClothChamberExchange(*results)
