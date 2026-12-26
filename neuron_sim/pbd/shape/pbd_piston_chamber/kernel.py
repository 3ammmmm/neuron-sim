"""Prescribed shell and piston endpoints, with runtime chamber membership."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_piston_chamber',
                  ('position', 'next_position', 'inv_mass', 'face_chamber', 'chamber_piston',
                   'piston_area', 'stroke', 'next_stroke', 'internal_energy', 'external_pressure',
                   'node_valid', 'chamber_valid'),
                  ('geometry_volume', 'swept_volume', 'volume', 'pressure', 'node_force',
                   'piston_force', 'surface_work', 'piston_work', 'internal_energy', 'valid'))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    return exponent


def _matches(cx, labels, index):
    mask = cx.binary('ge', labels, index)
    upper = cx.binary('le', labels, index)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _faces(cx, points, triangles):
    first, left, right = [conv.gather_static(cx, points, indices) for indices in triangles.T]
    cx.issue('sub', left, left, first)
    cx.issue('sub', right, right, first)
    normal = emit_cross(cx, left, right)
    cx.release(left)
    cx.release(right)
    return points, first, normal


def _six_volume(cx, geometry, candidates, selected):
    points, first, normal = geometry
    origin = cx.temp(1, 3)
    cx.issue('fill', origin, origin, 0.)
    for node, face in candidates:
        for axis in range(3):
            cx.issue('copy_if', origin.cols(axis), points.rows(node, 1).cols(axis), selected.rows(face, 1))
    relative = cx.binary('fill', first, 1.)
    cx.issue('mul_rows', relative, relative, origin)
    cx.issue('sub', relative, first, relative)
    moment = emit_dot3(cx, relative, normal)
    included = cx.select(selected, moment, 0.)
    total = cx.binary('copy', included.rows(0, 1))
    for face in range(1, included.shape[0]):
        cx.issue('add', total, total, included.rows(face, 1))
    for tile in (origin, relative, moment, included):
        cx.release(tile)
    return total


def _load(cx, triangles, selected, normal, net):
    included = cx.binary('fill', normal, 0.)
    for axis in range(3):
        cx.issue('copy_if', included.cols(axis), normal.cols(axis), selected)
    load = cx.binary('fill', cx.fields['node_force'], 0.)
    for indices in triangles.T:
        conv.scatter_add_static(cx, load, indices, included)
    cx.release(included)
    cx.issue('scale', load, load, 1 / 6)
    for axis in range(3):
        cx.issue('mul_rows', load.cols(axis), load.cols(axis), net)
    return load


def _settle(cx, chamber, triangles, candidates, old, new, usable):
    fields = cx.fields

    def row(name):
        return fields[name].rows(chamber, 1)

    selected = _matches(cx, fields['face_chamber'], chamber)
    checks = cx.select(selected, usable, 1.)
    active = cx.binary('copy', row('chamber_valid'))
    for face in range(len(triangles)):
        cx.issue('mul', active, active, checks.rows(face, 1))
    cx.release(checks)
    before = _six_volume(cx, old, candidates, selected)
    after = _six_volume(cx, new, candidates, selected)
    wall = cx.binary('sub', after, before)
    for tile in (before, after, wall):
        cx.issue('scale', tile, tile, 1 / 6)
    area, energy, back = row('piston_area'), row('internal_energy'), row('external_pressure')
    zero = cx.binary('fill', area, 0.)
    start, end = cx.binary('copy', zero), cx.binary('copy', zero)
    routes = []
    for piston in range(fields['stroke'].shape[0]):
        match = _matches(cx, row('chamber_piston'), piston)
        routes.append(match)
        cx.issue('copy_if', start, fields['stroke'].rows(piston, 1), match)
        cx.issue('copy_if', end, fields['next_stroke'].rows(piston, 1), match)
    old_volume = cx.binary('mul', area, start)
    cx.issue('sub', old_volume, before, old_volume)
    swept = cx.binary('mul', area, end)
    volume = cx.binary('sub', after, swept)
    magnitude = cx.binary('abs', area)
    check = cx.binary('ge', back, 0.)
    cx.issue('mul', active, active, check)

    def require_positive(*values):
        for value in values:
            finite = _finite(cx, value)
            cx.issue('mul', active, active, finite)
            cx.release(finite)
            cx.issue('greater', check, value, zero)
            cx.issue('mul', active, active, check)

    def pressure_at(amount, space):
        safe = cx.select(active, space, 1.)
        numerator = cx.select(active, amount, 0.)
        cx.issue('scale', numerator, numerator, .4)
        result = emit_div(cx, numerator, safe)
        cx.release(numerator)
        cx.release(safe)
        return result

    require_positive(magnitude, energy, before, after, old_volume, volume)
    initial = pressure_at(energy, old_volume)
    cx.issue('mul', wall, initial, wall)
    shaft = cx.binary('neg', initial)
    cx.issue('mul', shaft, shaft, area)
    cx.issue('sub', end, end, start)
    cx.issue('mul', shaft, shaft, end)
    updated = cx.binary('add', wall, shaft)
    cx.issue('sub', updated, energy, updated)
    require_positive(initial, updated)
    pressure = pressure_at(updated, volume)
    require_positive(pressure)
    net = cx.binary('sub', pressure, back)
    reaction = cx.binary('neg', net)
    cx.issue('mul', reaction, reaction, area)
    good = _finite(cx, reaction)
    cx.issue('mul', active, active, good)
    load = _load(cx, triangles, selected, new[2], net)
    components = _finite(cx, load)
    nodes = cx.temp(load.shape[0], 1)
    cx.issue('min_cols', nodes, components)
    for node in range(nodes.shape[0]):
        cx.issue('mul', active, active, nodes.rows(node, 1))
    cx.issue('copy', row('valid'), active)
    for name, value in (('geometry_volume', after), ('swept_volume', swept), ('volume', volume),
                        ('pressure', pressure), ('surface_work', wall), ('piston_work', shaft)):
        cx.issue('copy_if', row(name), value, active)
    cx.issue('copy_if', energy, updated, active)
    cx.issue('fill', nodes, nodes, 1.)
    cx.issue('mul_rows', nodes, nodes, active)
    for axis in range(3):
        contribution = cx.select(nodes, load.cols(axis), 0.)
        target = fields['node_force'].cols(axis)
        cx.issue('add', target, target, contribution)
        cx.release(contribution)
    for piston, match in enumerate(routes):
        cx.issue('mul', match, match, active)
        contribution = cx.select(match, reaction, 0.)
        target = fields['piston_force'].rows(piston, 1)
        cx.issue('add', target, target, contribution)
        cx.release(contribution)
        cx.release(match)
    for tile in (selected, active, before, after, zero, start, end, old_volume, swept, volume, magnitude,
                 check, initial, wall, shaft, updated, pressure, net, reaction, good, load, components, nodes):
        cx.release(tile)


def emit(cx, model, constants):
    triangles, candidates = model
    fields = cx.fields
    for name in BINDING.writes:
        if name not in ('internal_energy', 'valid'):
            cx.issue('fill', fields[name], fields[name], 0.)
    mass = fields['inv_mass']
    usable = _finite(cx, mass)
    nonnegative = cx.binary('ge', mass, 0.)
    cx.issue('mul', usable, usable, nonnegative)
    valid = cx.select(fields['node_valid'], usable, 0.)
    face_ok = conv.gather_static(cx, valid, triangles[:, 0])
    for indices in triangles.T[1:]:
        other = conv.gather_static(cx, valid, indices)
        cx.issue('mul', face_ok, face_ok, other)
        cx.release(other)
    moving = cx.binary('fill', mass, 0.)
    cx.issue('greater', moving, mass, moving)
    points = cx.binary('copy', fields['position'])
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), fields['next_position'].cols(axis), moving)
    for tile in (usable, nonnegative, valid, moving):
        cx.release(tile)
    old = _faces(cx, fields['position'], triangles)
    new = _faces(cx, points, triangles)
    for chamber in range(fields['pressure'].shape[0]):
        _settle(cx, chamber, triangles, candidates, old, new, face_ok)
    for tile in (face_ok, *old[1:], *new):
        cx.release(tile)


def build(m, G=1):
    """Build for (triangles, particle_count, chamber_count, piston_count)."""
    triangles, particles, chambers, pistons = m
    triangles = np.asarray(triangles)
    if not all(isinstance(size, (int, np.integer)) and not isinstance(size, bool) and size > 0
               for size in (particles, chambers, pistons)):
        raise ValueError('expected positive particle, chamber and piston counts')
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or triangles.dtype.kind not in 'iu'
            or any(not 0 <= node < particles for node in triangles.flat)):
        raise ValueError('expected triangle indices in particle range')
    candidates = sorted(((min(face), index) for index, face in enumerate(triangles.tolist())), reverse=True)
    cx = conv.Context(G)
    integers = ('face_chamber', 'chamber_piston', 'node_valid', 'chamber_valid', 'valid')
    vectors = ('position', 'next_position', 'node_force')
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        if name in (*vectors, 'node_valid', 'inv_mass'):
            rows = particles
        elif name in ('stroke', 'next_stroke', 'piston_force'):
            rows = pistons
        else:
            rows = len(triangles) if name == 'face_chamber' else chambers
        cx.fields[name] = cx.temp(int(rows), 3 if name in vectors else 1, nl.int32 if name in integers else nl.float32)
    emit(cx, (triangles, candidates), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError('piston chamber slots exceed SBUF capacity')

    @nki.jit
    def piston_step(position, next_position, inv_mass, face_chamber, chamber_piston, piston_area, stroke,
                    next_stroke, internal_energy, external_pressure, node_valid, chamber_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, next_position, inv_mass, face_chamber, chamber_piston, piston_area,
                                       stroke, next_stroke, internal_energy, external_pressure, node_valid, chamber_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       piston_step, shapes[:len(inputs)], inputs)
