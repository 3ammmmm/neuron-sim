"""Mixed-mode cohesive seams with one resident history update per seam."""

from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.cloth.seams.cloth_seam_rotation.kernel import _align, _geometry, _gradient, _sample
from neuron_sim.cloth.thermal.cloth_thermal_bend.kernel import _inverse, _target
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.seams.cloth_mixed_seam_damage.static import BINDING

MixedSeamDamage = NamedTuple('MixedSeamDamage', [(name, np.ndarray) for name in BINDING.writes])
_INPUTS = tuple(name for name in BINDING.reads if name != 'edges')


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _commit(cx, modes):
    fields = cx.fields
    normalized = _divide(cx, modes, fields['onset'])
    equivalent = _norm(cx, normalized)
    square = cx.binary('mul', modes, modes)
    potential = emit_dot3(cx, fields['stiffness'], square)
    cx.issue('scale', potential, potential, .5)
    _release(cx, normalized, square, modes)
    old = cx.binary('copy', fields['damage'])
    zero = cx.binary('fill', old, 0.)
    cx.issue('copy_if', old, zero, fields['reset'])
    excess = cx.binary('offset', equivalent, -1.)
    span = cx.binary('offset', fields['failure'], -1.)
    trial = _divide(cx, excess, span)
    below = cx.binary('greater', fields['failure'], equivalent)
    updated = cx.select(below, trial, 1.)
    retain = cx.binary('greater', old, updated)
    cx.issue('copy_if', updated, old, retain)
    _release(cx, zero, excess, span, trial, below, retain)
    failed = cx.binary('ge', updated, 1.)
    intact = cx.binary('neg', updated)
    cx.issue('offset', intact, intact, 1.)
    energy = cx.binary('mul', intact, potential)
    loss = cx.binary('sub', updated, old)
    cx.issue('mul', loss, loss, potential)
    moduli = _scale(cx, intact, fields['stiffness'])
    _release(cx, old, potential, intact)
    return equivalent, updated, failed, energy, loss, moduli


def _tilt(cx, valid, normal, edge, arm, slip, pull, shear, height, forces):
    area_vector = emit_cross(cx, edge, arm)
    area = emit_dot3(cx, normal, area_vector)
    inverse = _inverse(cx, area, valid)
    tilt = cx.binary('mul', shear, height)
    cx.issue('sub', tilt, pull, tilt)
    cx.issue('mul', tilt, tilt, inverse)
    _release(cx, area_vector, area, inverse)
    loads = []
    for left, right in ((slip, arm), (edge, slip)):
        cross = emit_cross(cx, left, right)
        projection = emit_dot3(cx, normal, cross)
        cx.issue('mul', projection, projection, tilt)
        loads.append(_scale(cx, projection, normal))
        _release(cx, cross, projection)
    total = cx.binary('add', *loads)
    cx.issue('sub', forces[0], forces[0], total)
    for index, load in enumerate(loads, 1):
        cx.issue('add', forces[index], forces[index], load)
    _release(cx, tilt, total, *loads)


def _scatter(cx, indices, weights, forces):
    nodes = cx.binary('fill', cx.fields['position'], 0.)
    contributions = [_scale(cx, weight, force) for pair, force in zip(weights, forces, strict=True) for weight in pair]
    for row, seam in enumerate(indices):
        for node, value in zip(seam.flat, contributions, strict=True):
            dest = nodes.rows(int(node), 1)
            cx.issue('add', dest, dest, value.rows(row, 1))
    _release(cx, *contributions)
    return nodes


def emit(cx, edges):
    """Borrow dynamic fields, returning owned tiles in binding order."""
    fields = cx.fields
    indices = edges.reshape(len(edges), 6, 2)
    coord = fields['coordinate']
    complement = cx.binary('neg', coord)
    cx.issue('offset', complement, complement, 1.)
    weights = [(complement.cols(index), coord.cols(index)) for index in range(6)]
    valid = cx.binary('copy', fields['active'])
    points = [_sample(cx, fields['position'], indices[:, index], pair, valid) for index, pair in enumerate(weights)]
    centers = [cx.binary('add', points[start], points[start + 1]) for start in (0, 3)]
    frames = [_geometry(cx, *points[start:start + 3], valid) for start in (0, 3)]
    gap = cx.binary('sub', centers[1], centers[0])
    cx.issue('scale', gap, gap, .5)
    _release(cx, *centers)
    along, up, factors = [], [], []
    for edge, arm, area, length, size in frames:
        inv_length, inv_size = _inverse(cx, length, valid), _inverse(cx, size, valid)
        along.append(_scale(cx, inv_length, edge))
        up.append(_scale(cx, inv_size, area))
        factors.append((arm, length, inv_length, inv_size))
        _release(cx, area, size)
    tangent, normals, angle, axis = _align(cx, along, up, valid)
    _release(cx, tangent, normals)
    normal = up[0]
    for col in range(3):
        masked = cx.select(valid, gap.cols(col), 0.)
        cx.issue('copy', gap.cols(col), masked)
        cx.release(masked)
    height = emit_dot3(cx, gap, normal)
    positive = cx.binary('ge', height, 0.)
    opening = cx.select(positive, height, 0.)
    slip = _scale(cx, height, normal)
    cx.issue('sub', slip, gap, slip)
    target = cx.binary('neg', fields['target_angle'])
    bend = _target(cx, angle, target, valid)
    magnitude = _norm(cx, slip)
    modes = _join(cx, opening, magnitude, bend)
    _release(cx, positive, target, magnitude)
    equivalent, damage, failed, energy, loss, moduli = _commit(cx, modes)
    pull = cx.binary('mul', moduli.cols(0), opening)
    shear = moduli.cols(1)
    traction = _scale(cx, pull, normal)
    sliding = _scale(cx, shear, slip)
    cx.issue('add', traction, traction, sliding)
    opposite = cx.binary('neg', traction)
    force = _join(cx, traction, opposite)
    torque = cx.binary('mul', moduli.cols(2), bend)
    cx.issue('neg', torque, torque)
    couples = cx.binary('neg', axis), axis
    directions = _join(cx, *couples)
    moment = _scale(cx, torque, directions)
    lever = emit_cross(cx, gap, traction)
    cx.issue('add', moment.cols(0, 3), moment.cols(0, 3), lever)
    _release(cx, gap, lever, directions, bend, sliding)
    forces = []
    for side, load in enumerate((traction, opposite)):
        gradients = _gradient(cx, couples[side], along[side], up[side], *factors[side])
        cx.issue('scale', load, load, .5)
        for index, gradient in enumerate(gradients):
            point = _scale(cx, torque, gradient)
            if index < 2:
                cx.issue('add', point, point, load)
            forces.append(point)
        _release(cx, *gradients, load, couples[side], along[side], *factors[side][1:])
    _tilt(cx, valid, normal, frames[0][0], factors[0][0], slip, pull, shear, height, forces)
    _release(cx, torque, moduli, pull, height, *up, *frames[0][:2], *frames[1][:2])
    point_force = _join(cx, *forces)
    nodes = _scatter(cx, indices, weights, forces)
    _release(cx, complement, *forces)
    masks = []
    for value in (failed, valid):
        mask = cx.temp(len(edges), 1, nl.int32)
        cx.issue('copy', mask, value)
        cx.release(value)
        masks.append(mask)
    return opening, slip, angle, equivalent, damage, masks[0], energy, loss, force, moment, point_force, nodes, masks[1]


def build(nvertex, edges, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 4 or edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu' or not len(edges):
        raise ValueError('expected nonempty integer edges (seam,2,3,2)')
    if any(not 0 <= int(node) < nvertex for node in edges.flat):
        raise IndexError('cloth node index out of bounds')
    return _build(nvertex, tuple(map(int, edges.flat)), G)


@lru_cache(maxsize=8)
def _build(nvertex, topology, G):
    edges = np.asarray(topology).reshape(-1, 2, 3, 2)
    cx = Context(G)
    sizes = [(nvertex, 3)] + [(len(edges), width) for width in (6, 3, 3, 1, 1, 1, 1, 1)]
    for name, size in zip(_INPUTS, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('active', 'reset') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, edges))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, coordinate, stiffness, onset, failure, damage, target_angle, active, reset):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (position, coordinate, stiffness, onset, failure, damage, target_angle, active, reset)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)], (np.float32,) * 7 + (np.int32,) * 2, input_names=_INPUTS)


def advance(position, edges, coordinate, stiffness, onset, failure, damage=0., target_angle=0., active=True,
            reset=False, *, G=1, launch=None):
    """Pack reference inputs and launch one batch at a time, defaulting to NKI simulation."""
    position, edges = np.asarray(position), np.asarray(edges)
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env,node,3)')
    if position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    if edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (seam,2,3,2)')
    nenv, nvertex = position.shape[:2]
    shape = nenv, len(edges)

    def field(value, size=shape):
        array = np.broadcast_to(np.asarray(value, np.float32), size)
        if not np.isfinite(array).all():
            raise ValueError('expected finite seam parameters')
        return array

    coordinate = field(coordinate, edges.shape[:-1])
    stiffness, onset = (field(value, (*shape, 3)) for value in (stiffness, onset))
    failure, damage, target_angle = map(field, (failure, damage, target_angle))
    if any((array < 0).any() or (array > 1).any() for array in (coordinate, damage)):
        raise ValueError('coordinate and damage must lie in [0,1]')
    if (stiffness < 0).any() or (onset <= 0).any() or (failure <= 1).any():
        raise ValueError('expected stiffness >= 0, onset > 0 and failure > 1')
    active, reset = np.broadcast_to(active, shape), np.broadcast_to(reset, shape)
    if active.dtype != np.bool_ or reset.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    inputs = (position, np.broadcast_to(coordinate, (nenv, *coordinate.shape)), stiffness, onset,
              failure, damage, target_angle, active, reset)
    data = SimpleNamespace(nenv=nenv, **dict(zip(_INPUTS, inputs, strict=True)))
    sides = (*shape, 2, 3)
    sizes = [shape, (*shape, 3), *[shape] * 6, sides, sides, (*sides, 3), position.shape, shape]
    results = [np.zeros(size, bool if name in ('failed', 'valid') else np.float32)
               for name, size in zip(BINDING.writes, sizes, strict=True)]
    if len(edges):
        program = build(nvertex, edges, G)
        for batch, args in enumerate(program.batches(data)):
            outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
            start = batch * 128 * G
            for result, value in zip(results, outputs, strict=True):
                dest = result[start:start + 128 * G]
                dest[:] = value.reshape(128 * G, *dest.shape[1:])[:len(dest)]
    return MixedSeamDamage(*results)
