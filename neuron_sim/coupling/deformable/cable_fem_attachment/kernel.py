"""Material cable to moving triangle links, evaluated on one input frame."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.coupling.deformable.cable_fem_attachment.static import BINDING as BINDING
from neuron_sim.types import make_data_class

CableFemAttachment = NamedTuple('CableFemAttachment', [(name, np.ndarray) for name in BINDING.writes])
_Data = make_data_class(BINDING.reads + BINDING.writes[:-2])
_MAX = float(np.finfo(np.float32).max)
_INTEGER = ('cable_fixed', 'fem_fixed', 'faces', 'active', 'valid', 'segment')


def _inside(cx, value, low, high):
    result = cx.binary('ge', value, low)
    upper = cx.binary('le', value, high)
    cx.issue('mul', result, result, upper)
    cx.release(upper)
    return result


def _require(cx, valid, condition):
    cx.issue('mul', valid, valid, condition)
    cx.release(condition)


def _locate(cx, valid):
    arc, lengths = cx.fields['arc_length'], cx.fields['rest_length']
    ones = cx.binary('fill', arc, 1.)
    knot = cx.binary('fill', arc, 0.)
    start = cx.binary('copy', knot)
    span = cx.binary('copy', ones)
    segment = cx.binary('fill', arc, -1.)
    for index in range(lengths.shape[0]):
        step = cx.binary('mul_rows', ones, lengths.rows(index, 1))
        end = cx.binary('add', knot, step)
        cx.issue('sub', step, end, knot)
        take = cx.binary('greater', end, knot)
        after = cx.binary('greater', knot, arc)
        cx.issue('greater', take, take, after)
        cx.issue('copy_if', start, knot, take)
        cx.issue('copy_if', span, step, take)
        cx.issue('fill', after, after, float(index))
        cx.issue('copy_if', segment, after, take)
        for tile in (step, take, after, knot):
            cx.release(tile)
        knot = end
    _require(cx, valid, _inside(cx, arc, 0., _MAX))
    _require(cx, valid, cx.binary('ge', segment, 0.))
    past = cx.binary('greater', arc, knot)
    cx.issue('greater', valid, valid, past)
    distance = cx.binary('sub', arc, start)
    fraction = emit_div(cx, distance, span)
    interior = cx.binary('greater', span, distance)
    right = cx.select(interior, fraction, 1.)
    left = cx.binary('sub', ones, right)
    for tile in (ones, knot, start, span, past, distance, fraction, interior):
        cx.release(tile)
    return segment, (left, right)


def _gather(cx, side, indices):
    """Keep corner order for interpolation and retain the transpose for scatter."""
    positions, speeds = (cx.fields[side + suffix] for suffix in ('_position', '_velocity'))
    count = indices[0].shape[0]
    ones = cx.temp(count, 3)
    cx.issue('fill', ones, ones, 1.)
    samples = [(cx.binary('fill', ones, 0.), cx.binary('fill', ones, 0.)) for index in indices]
    masks = []
    for node in range(positions.shape[0]):
        matches = [_inside(cx, index, float(node), float(node)) for index in indices]
        masks.append(matches)
        for component, source in enumerate((positions, speeds)):
            row = cx.binary('mul_rows', ones, source.rows(node, 1))
            for sample, match in zip(samples, matches, strict=True):
                for axis in range(3):
                    cx.issue('copy_if', sample[component].cols(axis), row.cols(axis), match)
            cx.release(row)
    cx.release(ones)
    return samples, masks


def _triangle(cx, valid):
    faces, bary = cx.fields['faces'], cx.fields['weights']
    indices = [faces.cols(axis) for axis in range(3)]
    for index in indices:
        _require(cx, valid, _inside(cx, index, 0., float(cx.fields['fem_position'].shape[0] - 1)))
    weights = [bary.cols(axis) for axis in range(3)]
    for weight in weights:
        _require(cx, valid, _inside(cx, weight, 0., 1.))
    total = cx.binary('add', weights[0], weights[1])
    cx.issue('add', total, total, weights[2])
    tolerance = 3. * 2.**-23
    _require(cx, valid, _inside(cx, total, 1. - tolerance, 1. + tolerance))
    samples, masks = _gather(cx, 'fem', indices)
    edges = [cx.binary('sub', sample[0], samples[0][0]) for sample in samples[1:]]
    normal = emit_cross(cx, *edges)
    magnitude = cx.binary('mask_bits', normal, 0x7fffffff)
    for axis in range(3):
        _require(cx, valid, _inside(cx, magnitude.cols(axis), 0., _MAX))
    size = cx.temp(*valid.shape)
    cx.issue('sum_cols', size, magnitude)
    zero = cx.binary('fill', size, 0.)
    _require(cx, valid, cx.binary('greater', size, zero))
    for tile in (total, *edges, normal, magnitude, size, zero):
        cx.release(tile)
    return samples, masks, weights


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), factor)
    return result


def _sample(cx, side, samples, weights):
    for component, suffix in enumerate(('_anchor', '_anchor_velocity')):
        anchor = cx.binary('fill', samples[0][component], 0.)
        for sample, weight in zip(samples, weights, strict=True):
            term = _scale(cx, sample[component], weight)
            cx.issue('add', anchor, anchor, term)
            cx.release(term)
            cx.release(sample[component])
        cx.fields[side + suffix] = anchor


def _commit(cx, side, masks, weights, load):
    fields = cx.fields
    velocity, inverse, fixed = (fields[side + suffix] for suffix in ('_velocity', '_inv_mass', '_fixed'))
    force = cx.binary('fill', velocity, 0.)
    for node, matches in enumerate(masks):
        factor = cx.binary('fill', weights[0], 0.)
        for match, weight in zip(matches, weights, strict=True):
            cx.issue('copy_if', factor, weight, match)
            cx.release(match)
        terms = _scale(cx, load, factor)
        row = force.rows(node, 1)
        for link in range(terms.shape[0]):
            cx.issue('add', row, row, terms.rows(link, 1))
        cx.release(terms)
        cx.release(factor)
    held = cx.binary('le', inverse, 0.)
    pinned = cx.binary('ge', fixed, 1.)
    cx.issue('add', held, held, pinned)
    cx.release(pinned)
    free = cx.binary('lt', held, 1.)
    step = cx.binary('mul_rows', inverse, fields['dt'])
    delta = _scale(cx, force, step)
    candidate = cx.binary('add', velocity, delta)
    updated = cx.binary('copy', velocity)
    reaction = cx.binary('fill', force, 0.)
    opposite = cx.binary('neg', force)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), held)
        change = cx.select(free, delta.cols(axis), 0.)
        cx.issue('mask_bits', change, change, 0x7fffffff)
        cx.issue('copy_if', updated.cols(axis), candidate.cols(axis), change)
        cx.release(change)
    for tile in (held, free, step, delta, candidate, opposite):
        cx.release(tile)
    fields[side + '_force'] = force
    fields[side + '_reaction'] = reaction
    fields[side + '_velocity'] = updated


def emit(cx):
    fields = cx.fields
    valid = cx.binary('ge', fields['active'], 1.)
    for name in ('stiffness', 'damping'):
        _require(cx, valid, _inside(cx, fields[name], 0., _MAX))
    segment, basis = _locate(cx, valid)
    fem, triangles, bary = _triangle(cx, valid)
    selected = cx.select(valid, segment, -1.)
    for name, source in (('valid', valid), ('segment', selected)):
        fields[name] = cx.temp(*valid.shape, nl.int32)
        cx.issue('copy', fields[name], source)
    cx.release(selected)
    weights = cx.temp(valid.shape[0], 2)
    cx.issue('fill', weights, weights, 0.)
    for index, value in enumerate(basis):
        cx.issue('copy_if', weights.cols(index), value, valid)
        cx.release(value)
    fields['cable_weights'] = weights
    basis = (weights.cols(0), weights.cols(1))
    bary = [cx.select(valid, weight, 0.) for weight in bary]
    successor = cx.binary('offset', segment, 1.)
    cable, endpoints = _gather(cx, 'cable', (segment, successor))
    cx.release(segment)
    cx.release(successor)
    _sample(cx, 'cable', cable, basis)
    _sample(cx, 'fem', fem, bary)
    loads = []
    for suffix, name, coefficient in (('_anchor', 'relative_position', 'stiffness'),
                                      ('_anchor_velocity', 'relative_velocity', 'damping')):
        fields[name] = cx.binary('sub', fields['fem' + suffix], fields['cable' + suffix])
        safe = cx.select(valid, fields[coefficient], 0.)
        loads.append(_scale(cx, fields[name], safe))
        cx.release(safe)
    load = cx.binary('add', *loads)
    fields['link_force'] = load
    opposite = cx.binary('neg', load)
    fields['cable_moment'] = emit_cross(cx, fields['cable_anchor'], load)
    fields['fem_moment'] = emit_cross(cx, fields['fem_anchor'], opposite)
    _commit(cx, 'cable', endpoints, basis, load)
    _commit(cx, 'fem', triangles, bary, opposite)
    for tile in (*loads, *bary, opposite, valid):
        cx.release(tile)


def build(ncable, nfem, nlink, G=1):
    cx = _conv.Context(G)
    connected = ncable >= 2 and nfem >= 3 and nlink > 0
    velocities = tuple(name for name, count in (('cable_velocity', ncable), ('fem_velocity', nfem)) if count)
    reads = BINDING.reads if connected else velocities
    for name in reads:
        rows = {'cable': ncable, 'fem': nfem, 'rest': ncable - 1, 'dt': 1}.get(name.split('_')[0], nlink)
        width = 3 if name.endswith(('position', 'velocity', 'faces', 'weights')) else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
    if connected:
        emit(cx)
    else:
        for name in BINDING.writes[:-2]:
            rows = nlink if name in BINDING.writes[:12] else (ncable if name.startswith('cable') else nfem)
            if rows:
                width = {'valid': 1, 'segment': 1, 'cable_weights': 2}.get(name, 3)
                tile = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
                cx.issue('fill', tile, tile, -1 if name == 'segment' else 0)
                cx.fields[name] = tile
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    @nki.jit
    def kernel(cable_pos, cable_vel, cable_mass, cable_fixed, fem_pos, fem_vel, fem_mass, fem_fixed,
               rest, arc, faces, weights, stiffness, damping, dt, active):
        return launch((cable_pos, cable_vel, cable_mass, cable_fixed, fem_pos, fem_vel, fem_mass, fem_fixed,
                       rest, arc, faces, weights, stiffness, damping, dt, active))

    @nki.jit
    def isolated(first=None, second=None):
        return launch((first, second)[:len(reads)])

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if connected else isolated, shapes[:len(reads)], types, reads, writes)


def prepare(cable_position, cable_velocity, cable_inv_mass, cable_fixed,
            fem_position, fem_velocity, fem_inv_mass, fem_fixed,
            rest_length, arc_length, faces, weights, stiffness, damping, dt, active=True, *, G=1):
    nenv = len(cable_position)

    def real(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    def nonnegative(value, shape):
        array = real(value, shape)
        if any(not 0 <= item < np.inf for item in array.flat):
            raise ValueError('expected finite nonnegative lengths, inverse masses and timestep')
        return array

    def mask(value, shape):
        array = np.broadcast_to(value, shape)
        if array.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return array

    arrays = {}
    for side, position, velocity, inverse, fixed in (
            ('cable', cable_position, cable_velocity, cable_inv_mass, cable_fixed),
            ('fem', fem_position, fem_velocity, fem_inv_mass, fem_fixed)):
        if position.ndim != 3 or position.shape != (nenv, position.shape[1], 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        arrays[side + '_position'] = position
        arrays[side + '_velocity'] = velocity
        arrays[side + '_inv_mass'] = nonnegative(inverse, position.shape[:2])
        arrays[side + '_fixed'] = mask(fixed, position.shape[:2])
        for suffix in ('_force', '_reaction'):
            arrays[side + suffix] = np.empty_like(position)
    faces = np.asarray(faces)
    if faces.ndim not in (2, 3) or faces.shape[-1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle indices')
    shape = (nenv, faces.shape[-2])
    ncable, nfem = cable_position.shape[1], fem_position.shape[1]
    if faces.dtype.itemsize > 4 or faces.dtype == np.uint32:
        faces = np.array([int(item) if 0 <= int(item) <= 2147483647 else -1 for item in faces.flat],
                         np.int32).reshape(faces.shape)
    arrays.update(rest_length=nonnegative(rest_length, (nenv, max(ncable - 1, 0))), arc_length=real(arc_length, shape),
                  faces=np.broadcast_to(faces, (*shape, 3)), weights=real(weights, (*shape, 3)),
                  stiffness=real(stiffness, shape), damping=real(damping, shape), dt=nonnegative(dt, (nenv, 1)),
                  active=mask(active, shape), valid=np.empty(shape, np.bool_), segment=np.empty(shape, np.int32),
                  cable_weights=np.empty((*shape, 2), np.float32))
    for name in BINDING.writes[3:12]:
        arrays[name] = np.empty((*shape, 3), np.float32)
    return build(ncable, nfem, shape[1], G), _Data(nenv, np.float32, **arrays)


def run(*args, **kwargs):
    kernel, data = prepare(*args, **kwargs)
    result = kernel.simulate(data)
    return CableFemAttachment(*(getattr(result, name) for name in BINDING.writes))
