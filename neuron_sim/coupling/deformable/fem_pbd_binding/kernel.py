"""Resident, row-ordered XPBD projection of two independently indexed meshes."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('fem_pbd_binding', (
    'timestep', 'fem_position', 'fem_velocity', 'fem_inv_mass', 'pbd_position', 'pbd_velocity', 'pbd_inv_mass',
    'tet_valid', 'owner', 'fem_weights', 'particles', 'pbd_weights', 'compliance', 'constraint_valid',
), (
    'fem_position', 'pbd_position', 'fem_velocity', 'pbd_velocity', 'fem_support_impulse', 'pbd_support_impulse',
    'fem_anchor', 'pbd_anchor', 'response', 'multiplier', 'no_response',
))
FemPbdProjection = namedtuple('FemPbdProjection', BINDING.writes)
_INTEGER = {'owner', 'particles', 'tet_valid', 'constraint_valid', 'no_response'}


def _xyz(cx, column):
    result = cx.temp(column.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', result.cols(axis), column)
    return result


def _matches(cx, indices, value):
    mask = cx.binary('ge', indices, value)
    upper = cx.binary('lt', indices, value + 1)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _weights(cx, tets):
    """Use -1 for absent slots so zero-weight members remain distinguishable."""
    fields = cx.fields
    active = cx.binary('fill', fields['owner'], 0.)
    weights = [[cx.binary('fill', active, -1.) for _ in range(fields[side + '_position'].shape[0])]
               for side in ('fem', 'pbd')]
    for cell, nodes in enumerate(tets):
        match = _matches(cx, fields['owner'], cell)
        valid = cx.binary('ge', fields['tet_valid'].rows(cell, 1), 1)
        cx.issue('mul_rows', match, match, valid)
        cx.issue('add', active, active, match)
        for corner, node in enumerate(nodes):
            cx.issue('copy_if', weights[0][node], fields['fem_weights'].cols(corner), match)
        cx.release(valid)
        cx.release(match)
    enabled = cx.binary('ge', fields['constraint_valid'], 1)
    cx.issue('mul', active, active, enabled)
    cx.release(enabled)
    for node, weight in enumerate(weights[1]):
        for corner in range(fields['particles'].shape[1]):
            match = _matches(cx, fields['particles'].cols(corner), node)
            cx.issue('copy_if', weight, fields['pbd_weights'].cols(corner), match)
            cx.release(match)
    return active, weights


def _accumulate(cx, dest, left, right, subtract=False, mask=None):
    product = cx.binary('mul', left, right)
    cx.issue('sub' if subtract else 'add', dest if mask is None else product, dest, product)
    if mask is not None:
        cx.issue('copy_if', dest, product, mask)
    cx.release(product)


def emit(cx, model, constants):
    tets, iterations = model
    fields = cx.fields
    response, multiplier = fields['response'], fields['multiplier']
    for name in ('response', 'multiplier', 'fem_anchor', 'pbd_anchor', 'fem_support_impulse', 'pbd_support_impulse'):
        cx.issue('fill', fields[name], fields[name], 0.)
    active, weights = _weights(cx, tets)
    nodes = []
    for side, columns in zip(('fem', 'pbd'), weights, strict=True):
        positions = fields[side + '_position']
        cx.issue('copy', positions, fields['initial_' + side + '_position'])
        for node, column in enumerate(columns):
            present = cx.binary('ge', column, 0.)
            cx.issue('mul', present, present, active)
            weight = cx.select(present, column, 0.)
            cx.release(column)
            mass = fields[side + '_inv_mass'].rows(node, 1)
            mobility = cx.binary('mul_rows', weight, mass)
            _accumulate(cx, response, weight, mobility)
            nodes.append((side, node, positions.rows(node, 1), _xyz(cx, weight), _xyz(cx, mobility), _xyz(cx, present)))
            cx.release(present)
            cx.release(weight)
            cx.release(mobility)
    cx.release(active)

    cx.issue('le', fields['no_response'], response, 0.)
    zero = cx.binary('fill', response, 0.)
    solve = cx.binary('greater', response, zero)
    cx.release(zero)
    inv_dt = emit_recip(cx, fields['timestep'])
    dt2 = cx.binary('mul', fields['timestep'], fields['timestep'])
    inv_dt2 = emit_recip(cx, dt2)
    cx.release(dt2)
    regularizer = cx.select(solve, fields['compliance'], 0.)
    cx.issue('mul_rows', regularizer, regularizer, inv_dt2)
    cx.release(inv_dt2)
    denominator = cx.binary('add', response, regularizer)
    safe = cx.select(solve, denominator, 1.)
    cx.release(denominator)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    scale = _xyz(cx, inverse)
    solving = _xyz(cx, solve)
    alpha = _xyz(cx, regularizer)
    for tile in (inverse, solve, regularizer):
        cx.release(tile)
    for _ in range(iterations):
        for row in range(response.shape[0]):
            total = multiplier.rows(row, 1)
            gap = cx.binary('fill', total, 0.)
            for side, _, position, weight, _, present in nodes:
                _accumulate(cx, gap, position, weight.rows(row, 1), side == 'pbd', present.rows(row, 1))
            _accumulate(cx, gap, total, alpha.rows(row, 1))
            cx.issue('neg', gap, gap)
            cx.issue('mul', gap, gap, scale.rows(row, 1))
            change = cx.select(solving.rows(row, 1), gap, 0.)
            cx.issue('add', total, total, change)
            for side, _, position, _, mobility, _ in nodes:
                moving = mobility.rows(row, 1)
                _accumulate(cx, position, change, moving, side == 'pbd', moving)
            cx.release(change)
            cx.release(gap)
    for tile in (scale, solving, alpha):
        cx.release(tile)

    rate = _xyz(cx, inv_dt)
    cx.release(inv_dt)
    impulse = cx.binary('mul_rows', multiplier, rate)
    for side, node, position, weight, mobility, present in nodes:
        anchor = fields[side + '_anchor']
        term = cx.binary('mul_rows', weight, position)
        cx.issue('add', term, anchor, term)
        cx.issue('copy_if', anchor, term, present)
        cx.release(term)
        support = fields[side + '_support_impulse'].rows(node, 1)
        for row in range(response.shape[0]):
            _accumulate(cx, support, weight.rows(row, 1), impulse.rows(row, 1), side == 'fem', present.rows(row, 1))
        for tile in (weight, mobility, present):
            cx.release(tile)
    cx.release(impulse)
    for side in ('fem', 'pbd'):
        mass = fields[side + '_inv_mass']
        stationary = cx.binary('le', mass, 0.)
        fixed = _xyz(cx, stationary)
        cx.release(stationary)
        position, velocity = fields[side + '_position'], fields[side + '_velocity']
        initial = fields['initial_' + side + '_position']
        cx.issue('sub', velocity, position, initial)
        magnitude = cx.binary('abs', velocity)
        unchanged = cx.binary('le', magnitude, 0.)
        cx.release(magnitude)
        cx.issue('add', unchanged, unchanged, fixed)
        cx.issue('copy_if', position, initial, unchanged)
        cx.issue('mul_rows', velocity, velocity, rate)
        predicted = fields['initial_' + side + '_velocity']
        cx.issue('add', velocity, predicted, velocity)
        cx.issue('copy_if', velocity, predicted, unchanged)
        cx.release(unchanged)
        support = fields[side + '_support_impulse']
        reaction = cx.select(fixed, support, 0.)
        cx.issue('copy', support, reaction)
        cx.release(reaction)
        cx.release(fixed)
    cx.release(rate)


def build(tets, nfem, npbd, constraints, arity, iterations, G=1):
    """Specialize connectivity of the FEM mesh, but not the attachment targets."""
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or arity < 1:
        raise ValueError('expected tetrahedra and positive PBD arity')
    if (tets < 0).any() or (tets >= nfem).any():
        raise IndexError('FEM node out of bounds')
    if min(nfem, npbd) < 1 or constraints < 0:
        raise ValueError('expected nonempty meshes and nonnegative binding count')
    constraints = max(1, constraints)
    cx = conv.Context(G)
    sizes = {'timestep': (1, 1), 'tet_valid': (max(1, len(tets)), 1), 'fem_weights': (constraints, 4),
             'particles': (constraints, arity), 'pbd_weights': (constraints, arity)}
    for side, count in (('fem', nfem), ('pbd', npbd)):
        for field in ('position', 'velocity', 'support_impulse', 'inv_mass'):
            sizes[side + '_' + field] = (count, 1 if field == 'inv_mass' else 3)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in cx.fields:
            cx.fields['initial_' + name] = cx.fields[name]
        width = 3 if name.endswith('anchor') or name == 'multiplier' else 1
        cx.fields[name] = cx.temp(*sizes.get(name, (constraints, width)), nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, (tets.tolist(), iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def projection(dt, fem_x, fem_v, fem_mass, pbd_x, pbd_v, pbd_mass, valid, owner, fem_w, particles, pbd_w,
                   soft, mask):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (dt, fem_x, fem_v, fem_mass, pbd_x, pbd_v, pbd_mass, valid, owner, fem_w, particles, pbd_w, soft, mask)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       projection, shapes[:len(types)], types)


def pack(timestep, fem_position, fem_velocity, fem_inv_mass, pbd_position, pbd_velocity, pbd_inv_mass,
         tets, tet_valid, owner, fem_weights, particles, pbd_weights, compliance, constraint_valid, iterations):
    values = locals()
    nenv = len(fem_position)
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if any(values[name].dtype != np.float32 for name in BINDING.reads[1:] if name not in _INTEGER):
        raise TypeError('expected float32')
    if particles.dtype.kind not in 'iu' or owner.dtype.kind not in 'iu':
        raise TypeError('expected integer topology')
    if (particles < 0).any() or (particles >= pbd_position.shape[1]).any():
        raise IndexError('PBD node out of bounds')
    if tet_valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    for position, velocity, mass in ((fem_position, fem_velocity, fem_inv_mass),
                                     (pbd_position, pbd_velocity, pbd_inv_mass)):
        if (position.ndim != 3 or mass.ndim != 2 or position.shape != (nenv, mass.shape[1], 3)
                or velocity.shape != position.shape
                or mass.shape != position.shape[:2] or not np.isfinite(mass).all() or (mass < 0).any()):
            raise ValueError('invalid nodal states or inverse masses')
    shape = (nenv, len(owner))
    if (owner.ndim != 1 or particles.ndim != 2 or len(particles) != len(owner) or tet_valid.shape != (nenv, len(tets))
            or fem_weights.shape != (len(owner), 4) or pbd_weights.shape != (nenv, *particles.shape)
            or compliance.shape != shape or constraint_valid.shape != shape):
        raise ValueError('inconsistent binding dimensions')
    data = SimpleNamespace(nenv=nenv, constraints=len(owner), **{name: values[name] for name in BINDING.reads})
    data.timestep = np.broadcast_to(dt, (nenv,))
    if owner.dtype.itemsize > 4 or owner.dtype.kind == 'u':
        owner = owner.astype(np.int64)
        owner[(owner < 0) | (owner >= len(tets))] = len(tets)
    data.owner = np.broadcast_to(owner, shape)
    for name in ('fem_weights', 'particles'):
        array = values[name]
        setattr(data, name, np.broadcast_to(array, (nenv, *array.shape)))
    if not len(tets):
        data.tet_valid = np.zeros((nenv, 1), bool)
    if not len(owner):
        for name in ('owner', 'fem_weights', 'particles', 'pbd_weights', 'compliance', 'constraint_valid'):
            field = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *field.shape[2:]), field.dtype))
    return data


def run(kernel, data, launch):
    if not data.nenv:
        nodes = (data.fem_position, data.pbd_position, data.fem_velocity, data.pbd_velocity)
        anchors = (0, data.constraints, 3)
        return FemPbdProjection(*(array.copy() for array in nodes), *(array.copy() for array in nodes[:2]),
                                np.empty(anchors, np.float32), np.empty(anchors, np.float32),
                                np.empty(anchors[:2], np.float32), np.empty(anchors, np.float32),
                                np.empty(anchors[:2], bool))
    chunks = {name: [] for name in kernel.writes}
    for batch in kernel.batches(data):
        for name, output in zip(kernel.writes, launch(*batch), strict=True):
            chunks[name].append(output.reshape(-1, *output.shape[2:]))
    arrays = {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}
    for name in ('fem_anchor', 'pbd_anchor', 'multiplier', 'response', 'no_response'):
        arrays[name] = arrays[name][:, :data.constraints]
    arrays['response'] = arrays['response'][..., 0]
    arrays['no_response'] = arrays['no_response'][..., 0].astype(bool)
    return FemPbdProjection(**arrays)


def project(timestep, fem_position, fem_velocity, fem_inv_mass, pbd_position, pbd_velocity, pbd_inv_mass,
            tets, tet_valid, owner, fem_weights, particles, pbd_weights, compliance, constraint_valid, iterations):
    data = pack(**locals())
    kernel = build(tets, fem_position.shape[1], pbd_position.shape[1], len(owner), particles.shape[1], iterations)
    return run(kernel, data, kernel.simulate_batch)
