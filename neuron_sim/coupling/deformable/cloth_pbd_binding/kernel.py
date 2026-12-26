"""Ordered compliant triangle bindings on two independently indexed surfaces."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class Model(NamedTuple):
    timestep: float
    ncloth: int
    npbd: int
    bindings: np.ndarray
    iterations: int = 1


class SurfaceStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray


class ClothPbdBinding(NamedTuple):
    cloth: SurfaceStep
    pbd: SurfaceStep
    point_position: np.ndarray
    point_velocity: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


SIDES = ('cloth', 'pbd')
BINDING = Binding(
    'cloth_pbd_binding',
    tuple(f'{side}_{key}' for side in SIDES for key in ('position', 'velocity', 'inv_mass', 'valid'))
    + ('weights', 'rest_gap', 'compliance', 'constraint_valid'),
    tuple(f'{side}_next_{key}' for side in SIDES for key in SurfaceStep._fields)
    + ClothPbdBinding._fields[2:],
)


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _predict(cx, side, dt):
    fields = cx.fields
    valid = fields[f'{side}_valid']
    mass = cx.select(valid, fields[f'{side}_inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    moving = cx.binary('greater', mass, zero)
    cx.release(zero)
    target = fields[f'{side}_next_position']
    cx.issue('fill', target, target, 0.)
    drift = cx.binary('scale', fields[f'{side}_velocity'], dt)
    cx.issue('add', drift, drift, fields[f'{side}_position'])
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields[f'{side}_position'].cols(axis), valid)
        cx.issue('copy_if', target.cols(axis), drift.cols(axis), moving)
    cx.release(drift)
    reaction = fields[f'{side}_next_reaction']
    cx.issue('fill', reaction, reaction, 0.)
    return mass, moving


def _interpolate(cx, field, indices, weights, dst):
    cx.issue('fill', dst, dst, 0.)
    for corner, node in enumerate(indices):
        term = cx.binary('mul', field.rows(int(node), 1), weights.rows(corner, 1))
        cx.issue('add', dst, dst, term)
        cx.release(term)


def _prepare(cx, row, pair, masses, inv_dt2):
    fields = cx.fields
    active = cx.binary('copy', fields['constraint_valid'].rows(row, 1))
    mass = cx.temp(6, 1)
    for side, indices, values in zip(SIDES, pair, masses, strict=True):
        for corner, node in enumerate(indices):
            index = (0 if side == 'cloth' else 3) + corner
            valid = fields[f'{side}_valid'].rows(int(node), 1)
            cx.issue('mul', active, active, valid)
            cx.issue('copy', mass.rows(index, 1), values.rows(int(node), 1))
    bary = cx.temp(6, 1)
    cx.issue('fill', bary, bary, 0.)
    for index in range(6):
        cx.issue('copy_if', bary.rows(index, 1), fields['weights'].rows(6 * row + index, 1), active)
    cx.release(active)
    cx.issue('mul', mass, mass, bary)
    terms = cx.binary('mul', mass, bary)
    response = cx.binary('copy', terms.rows(0, 1))
    for index in range(1, 6):
        cx.issue('add', response, response, terms.rows(index, 1))
    cx.release(terms)
    cx.issue('le', fields['no_response'].rows(row, 1), response, 0.)
    zero = cx.binary('fill', response, 0.)
    solve = cx.binary('greater', response, zero)
    cx.release(zero)
    alpha = cx.select(solve, fields['compliance'].rows(row, 1), 0.)
    cx.issue('scale', alpha, alpha, inv_dt2)
    cx.issue('add', response, response, alpha)
    inverse = emit_recip_or(cx, response, solve, 0.)
    cx.release(response)
    mask = _xyz(cx, solve)
    gap = cx.select(mask, fields['rest_gap'].rows(row, 1), 0.)
    cx.release(mask)
    cx.release(solve)
    vectors = tuple(_xyz(cx, tile) for tile in (bary, mass, alpha, inverse))
    for tile in (bary, mass, alpha, inverse):
        cx.release(tile)
    return (*vectors, gap)


def _project(cx, row, pair, bary, mobility, alpha, inverse, gap):
    multiplier = cx.fields['multiplier'].rows(row, 1)
    change = cx.binary('copy', gap)
    point = cx.temp(1, 3)
    for side, name in enumerate(SIDES):
        field = cx.fields[f'{name}_next_position']
        _interpolate(cx, field, pair[side], bary.rows(3 * side, 3), point)
        cx.issue('add' if side == 0 else 'sub', change, change, point)
    cx.issue('mul', point, alpha, multiplier)
    cx.issue('sub', change, change, point)
    cx.issue('mul', change, change, inverse)
    cx.issue('add', multiplier, multiplier, change)
    for side, name in enumerate(SIDES):
        for corner, node in enumerate(pair[side]):
            target = cx.fields[f'{name}_next_position'].rows(int(node), 1)
            scale = mobility.rows(3 * side + corner, 1)
            cx.issue('mul', point, scale, change)
            cx.issue('sub' if side == 0 else 'add', point, target, point)
            cx.issue('copy_if', target, point, scale)
    cx.release(point)
    cx.release(change)


def emit(cx, model, constants):
    dt = np.float32(model.timestep)
    inv_dt2 = float(np.float32(1) / (dt * dt))
    masses, moving = zip(*(_predict(cx, side, float(dt)) for side in SIDES), strict=True)
    fields = cx.fields
    if len(model.bindings):
        multiplier = fields['multiplier']
        cx.issue('fill', multiplier, multiplier, 0.)
    rows = [_prepare(cx, row, pair, masses, inv_dt2) for row, pair in enumerate(model.bindings)]
    for mass in masses:
        cx.release(mass)
    for _ in range(model.iterations):
        for row, pair in enumerate(model.bindings):
            _project(cx, row, pair, *rows[row])
    for side, name in enumerate(SIDES):
        position = fields[f'{name}_next_position']
        velocity = fields[f'{name}_next_velocity']
        delta = cx.binary('sub', position, fields[f'{name}_position'])
        cx.issue('scale', delta, delta, float(np.float32(1) / dt))
        cx.issue('fill', velocity, velocity, 0.)
        for axis in range(3):
            cx.issue('copy_if', velocity.cols(axis), delta.cols(axis), moving[side])
        cx.release(delta)
        reaction = fields[f'{name}_next_reaction']
        for row, pair in enumerate(model.bindings):
            weights = rows[row][0].rows(3 * side, 3)
            for key, field in (('point_position', position), ('point_velocity', velocity)):
                _interpolate(cx, field, pair[side], weights, fields[key].rows(2 * row + side, 1))
            for corner, node in enumerate(pair[side]):
                target = reaction.rows(int(node), 1)
                force = cx.binary('mul', weights.rows(corner, 1), multiplier.rows(row, 1))
                cx.issue('scale', force, force, inv_dt2)
                cx.issue('add' if side == 0 else 'sub', target, target, force)
                cx.release(force)
        zero = cx.binary('fill', moving[side], 0.)
        for axis in range(3):
            cx.issue('copy_if', reaction.cols(axis), zero, moving[side])
        cx.release(zero)
        cx.release(moving[side])
    for tiles in rows:
        for tile in tiles:
            cx.release(tile)


def build(m, G=1):
    """Specialize for the step, two mesh sizes and ordered local triangle indices."""
    dt = np.asarray(m.timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if not isinstance(m.iterations, (int, np.integer)) or isinstance(m.iterations, bool) or m.iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    pairs = m.bindings
    if pairs.ndim != 3 or pairs.shape[1:] != (2, 3) or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,2,3) bindings')
    for side, size in enumerate((m.ncloth, m.npbd)):
        if size <= 0 or any(not 0 <= node < size for node in pairs[:, side].flat):
            raise ValueError('surface index out of range')
    count = len(pairs)
    reads = BINDING.reads if count else BINDING.reads[:8]
    writes = BINDING.writes if count else BINDING.writes[:6]
    cx = conv.Context(G)
    for name in (*reads, *writes):
        rows = m.ncloth if name.startswith('cloth_') else m.npbd if name.startswith('pbd_') else count
        if name == 'weights':
            rows *= 6
        if name.startswith('point_'):
            rows *= 2
        mask = name.endswith('valid') or name == 'no_response'
        width = 1 if mask or name.endswith('inv_mass') or name in ('weights', 'compliance') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def binding_kernel(cloth_pos, cloth_vel, cloth_mass, cloth_valid, pbd_pos, pbd_vel, pbd_mass, pbd_valid,
                       weights=None, rest_gap=None, compliance=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (cloth_pos, cloth_vel, cloth_mass, cloth_valid, pbd_pos, pbd_vel, pbd_mass, pbd_valid,
                  weights, rest_gap, compliance, constraint_valid)
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name.endswith('valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       binding_kernel, shapes[:len(reads)], types, reads, writes)


def advance(timestep, cloth, pbd, bindings, weights, rest_gap, compliance, constraint_valid, iterations=1):
    """Simulate a float32 frame with the same logical surface fields as the reference."""
    count = len(cloth.position)
    for surface in (cloth, pbd):
        shape = surface.position.shape
        if (len(shape) != 3 or shape[::2] != (count, 3) or surface.velocity.shape != shape
                or surface.inv_mass.shape != shape[:2] or surface.valid.shape != shape[:2]):
            raise ValueError('inconsistent surface fields')
    rows = (count, len(bindings))
    if (weights.shape != (*rows, 2, 3) or rest_gap.shape != (*rows, 3)
            or compliance.shape != rows or constraint_valid.shape != rows):
        raise ValueError('inconsistent binding fields')
    model = Model(timestep, cloth.position.shape[1], pbd.position.shape[1], bindings, iterations)
    kernel = build(model)
    values = (*cloth, *pbd, weights, rest_gap, compliance, constraint_valid)
    data = SimpleNamespace(nenv=count, **dict(zip(kernel.reads, values, strict=True)))
    for name, value in zip(kernel.reads, values, strict=True):
        if value.dtype != (np.bool_ if name.endswith('valid') else np.float32):
            raise TypeError('expected float32 fields and boolean masks')
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    shapes = [cloth.position.shape] * 3 + [pbd.position.shape] * 3 + [weights.shape] * 2 + [
        rest_gap.shape, constraint_valid.shape]
    result = []
    for index, shape in enumerate(shapes):
        dtype = bool if index == 9 else np.float32
        if 0 in shape:
            result.append(np.empty(shape, dtype))
        else:
            array = np.concatenate([batch[index] for batch in batches])[:count]
            result.append(array.reshape(shape).astype(dtype, copy=False))
    return ClothPbdBinding(SurfaceStep(*result[:3]), SurfaceStep(*result[3:6]), *result[6:])
