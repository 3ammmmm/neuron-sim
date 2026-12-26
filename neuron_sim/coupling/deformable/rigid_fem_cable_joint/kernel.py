"""Runtime tetrahedral embedding and coupled rigid/FEM/cable projection."""

from collections import namedtuple
from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

JointResult = namedtuple('JointResult', (
    'valid no_response failed anchors anchor_velocity fem_response body_response impulse '
    'body_impulse angular_impulse fem_impulse cable_impulse body_reaction angular_reaction '
    'fem_reaction cable_reaction body_velocity omega fem_velocity cable_velocity'
))
BINDING = Binding('rigid_fem_cable_joint', (
    'xpos', 'xquat', 'body_velocity', 'omega', 'body_inv_mass', 'inv_inertia', 'local_anchor',
    'fem_position', 'fem_velocity', 'fem_inv_mass', 'tets', 'owner', 'weights', 'cable_position',
    'cable_velocity', 'cable_inv_mass', 'dt', 'compliance', 'beta', 'active', 'tet_valid',
), JointResult._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INTEGER = ('owner', 'tets', 'active', 'tet_valid')


@dataclass(frozen=True)
class Spec:
    nbody: int
    nfem: int
    ncable: int
    ntet: int
    body_id: tuple
    cable_node: tuple


def _zeros(cx, rows, width):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _equal(cx, tile, index):
    delta = cx.binary('offset', tile, -float(index))
    cx.issue('mask_bits', delta, delta, 0x7fffffff)
    cx.issue('lt', delta, delta, .5)
    return delta


def _embed(cx, spec):
    fields = cx.fields
    count = len(spec.body_id)
    valid = _zeros(cx, count, 1)
    nodes = _zeros(cx, count, 4)
    owner = cx.binary('copy', fields['owner'])
    tets = cx.binary('copy', fields['tets'])
    usable = cx.binary('copy', fields['tet_valid'])
    for index in range(spec.ntet):
        match = _equal(cx, owner, index)
        cx.issue('mul_rows', match, match, usable.rows(index, 1))
        cx.issue('add', valid, valid, match)
        for corner in range(4):
            selected = cx.binary('mul_rows', match, tets.rows(index, 1).cols(corner))
            cx.issue('add', nodes.cols(corner), nodes.cols(corner), selected)
            cx.release(selected)
        cx.release(match)
    _math._release(cx, owner, tets, usable)
    weights = _zeros(cx, count, 4)
    for corner in range(4):
        cx.issue('copy_if', weights.cols(corner), fields['weights'].cols(corner), valid)
    basis = cx.temp(count, spec.nfem)
    for node in range(spec.nfem):
        mask = _equal(cx, nodes, node)
        cx.issue('mul', mask, mask, weights)
        cx.issue('sum_cols', basis.cols(node), mask)
        cx.release(mask)
    _math._release(cx, nodes, weights)
    fields['valid'] = valid
    return basis


def _project(cx, basis, values, *, transpose=False):
    """Apply the same embedding or its adjoint to three vector components."""
    links, nodes = basis.shape
    rows, terms = (nodes, links) if transpose else (links, nodes)
    strides = (1, nodes) if transpose else (nodes, 1)
    weights = _chol._pattern(cx, basis, rows, terms, *strides)
    pitch = cx.shapes[values.slot][-1]
    result = cx.temp(rows, 3)
    scratch = cx.temp(rows, terms)
    product = _chol._pattern(cx, scratch, rows, terms, terms, 1)
    for axis in range(3):
        source = _chol._pattern(cx, values.cols(axis), rows, terms, 0, pitch)
        _chol._binary(cx, 'broadcast_mul', product, weights, source)
        target = _chol._pattern(cx, result.cols(axis), rows, 1, 3, 1)
        _chol._binary(cx, 'rhs_sum', target, product, None)
    cx.release(scratch)
    return result


def _anchors(cx, spec, basis):
    fields = cx.fields
    count = len(spec.body_id)
    quat = _conv.gather_static(cx, fields['xquat'], spec.body_id)
    arm = _math.emit_rotate(cx, fields['local_anchor'], quat)
    spin = _conv.gather_static(cx, fields['omega'], spec.body_id)
    drift = _math.emit_cross(cx, spin, arm)
    for name, suffix, offset in [('anchors', 'position', arm), ('anchor_velocity', 'velocity', drift)]:
        rigid = _conv.gather_static(cx, fields['xpos' if suffix == 'position' else 'body_velocity'], spec.body_id)
        cx.issue('add', rigid, rigid, offset)
        fem = _project(cx, basis, fields['fem_' + suffix])
        cable = _conv.gather_static(cx, fields['cable_' + suffix], spec.cable_node)
        fields[name] = _math._join(cx, rigid, fem, cable)
        _math._release(cx, rigid, fem, cable)
    _math._release(cx, quat, spin, drift)
    skew = _zeros(cx, count, 9)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('neg', skew.cols(3 * axis + head), arm.cols(tail))
        cx.issue('copy', skew.cols(3 * axis + tail), arm.cols(head))
    return arm, skew


def _assemble(cx, spec, basis, skew, inertia):
    fields = cx.fields
    count = len(spec.body_id)
    size = 6 * count
    matrix = _zeros(cx, size, size)
    weighted = cx.temp(*basis.shape)
    for node in range(spec.nfem):
        cx.issue('mul_rows', weighted.cols(node), basis.cols(node), fields['fem_inv_mass'].rows(node, 1))
    local = _conv.gather_static(cx, inertia, spec.body_id)
    left = _math.emit_mat_mat(cx, skew, local)
    right = _math.emit_mat_t(cx, skew)
    fields['body_response'] = cx.temp(count, 9)
    fields['fem_response'] = cx.temp(count, 1)
    for row, body in enumerate(spec.body_id):
        for col, other in enumerate(spec.body_id):
            if body == other:
                block = _math.emit_mat_mat(cx, left.rows(row, 1), right.rows(col, 1))
                for axis in range(3):
                    diag = block.cols(4 * axis)
                    cx.issue('add', diag, diag, fields['body_inv_mass'].rows(body, 1))
                if row == col:
                    cx.issue('copy', fields['body_response'].rows(row, 1), block)
                for block_row, block_col in ((row, col), (count + row, col), (count + row, count + col)):
                    if block_row >= block_col:
                        for axis in range(3):
                            dest = matrix.rows(3 * block_row + axis, 1).cols(3 * block_col, 3)
                            cx.issue('copy', dest, block.cols(3 * axis, 3))
                cx.release(block)
            if row < col:
                continue
            terms = cx.binary('mul', weighted.rows(row, 1), basis.rows(col, 1))
            response = cx.temp(1, 1)
            cx.issue('sum_cols', response, terms)
            if row == col:
                cx.issue('copy', fields['fem_response'].rows(row, 1), response)
            for axis in range(3):
                diag = matrix.rows(3 * row + axis, 1).cols(3 * col + axis)
                cx.issue('add', diag, diag, response)
                if spec.cable_node[row] == spec.cable_node[col]:
                    diag = matrix.rows(3 * (row + count) + axis, 1).cols(3 * (col + count) + axis)
                    cx.issue('add', diag, diag, fields['cable_inv_mass'].rows(spec.cable_node[row], 1))
            _math._release(cx, terms, response)
    _math._release(cx, weighted, local, left, right)
    return matrix


def _solve(cx, matrix):
    fields = cx.fields
    size = matrix.shape[0]
    count = size // 6
    speed, anchors = fields['anchor_velocity'], fields['anchors']
    step = fields['dt']
    bias = cx.binary('mul_rows', fields['beta'], emit_recip(cx, step))
    regularizer = cx.binary('mul_rows', fields['compliance'], emit_recip(cx, cx.binary('mul', step)))
    active = cx.select(fields['active'], fields['valid'], 0.)
    rhs = cx.temp(size, 1)
    enabled = cx.temp(size, 1)
    cutoff = cx.temp(1, size)
    omitted = cx.temp(count, 2)
    for end in range(2):
        start = 3 * (end + 1)
        gap = cx.binary('sub', anchors.cols(0, 3), anchors.cols(start, 3))
        delta = cx.binary('sub', speed.cols(0, 3), speed.cols(start, 3))
        target = _math.emit_scale_add(cx, delta, bias, gap)
        diagonal = cx.temp(count, 3)
        for link in range(count):
            base = 3 * (end * count + link)
            for axis in range(3):
                index = base + axis
                cx.issue('copy', diagonal.rows(link, 1).cols(axis), matrix.rows(index, 1).cols(index))
        positive = cx.binary('le', diagonal, 0.)
        cx.issue('lt', positive, positive, .5)
        live = _math._scale(cx, active, positive)
        cx.release(positive)
        cx.issue('sum_cols', omitted.cols(end), live)
        cx.issue('lt', omitted.cols(end), omitted.cols(end), .5)
        for link in range(count):
            for axis in range(3):
                index = 3 * (end * count + link) + axis
                cx.issue('copy', enabled.rows(index, 1), live.rows(link, 1).cols(axis))
                cx.issue('copy', rhs.rows(index, 1), target.rows(link, 1).cols(axis))
        _math._release(cx, gap, delta, target, diagonal, live)
    area = _chol._pattern(cx, matrix, size, size, size, 1)
    for strides in ((1, 0), (0, 1)):
        mask = _chol._pattern(cx, enabled, size, size, *strides)
        _chol._binary(cx, 'broadcast_mul', area, area, mask)
    rhs = cx.select(enabled, rhs, 0.)
    one = cx.temp(1, 1)
    cx.issue('fill', one, one, 1.)
    for index in range(size):
        diag = matrix.rows(index, 1).cols(index)
        cx.issue('add', diag, diag, regularizer.rows(index // 3 % count, 1))
        disabled = cx.binary('lt', enabled.rows(index, 1), .5)
        cx.issue('copy_if', diag, one, disabled)
        cx.issue('scale', cutoff.cols(index), diag, 3 * 2.**-23)
        cx.release(disabled)
    inverse, failed = _chol.emit_factor(cx, matrix)
    pivots = cx.temp(1, size)
    diagonal = _chol._pattern(cx, matrix, 1, size, 0, size + 1)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, pivots, 1, size, 0, 1), diagonal, diagonal)
    good = cx.binary('greater', pivots, cutoff)
    finite = cx.binary('le', pivots, 3.4028234663852886e38)
    cx.issue('mul', good, good, finite)
    success = cx.temp(1, 1)
    cx.issue('min_cols', success, good)
    cx.issue('copy_if', success, _zeros(cx, 1, 1), failed)
    cx.issue('lt', failed, success, .5)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    solution = _zeros(cx, count, 9)
    for link in range(count):
        for end in range(2):
            cx.issue('copy_if', omitted.rows(link, 1).cols(end), one, failed)
            for axis in range(3):
                index = 3 * (end * count + link) + axis
                cx.issue('copy_if', solution.rows(link, 1).cols(3 + 3 * end + axis), rhs.rows(index, 1), success)
    point = solution.cols(0, 3)
    cx.issue('add', point, solution.cols(3, 3), solution.cols(6, 3))
    cx.issue('neg', point, point)
    fields.update(impulse=solution, no_response=omitted, failed=failed)


def emit(cx, spec):
    """Borrow all input slots and bind fresh outputs, including updated velocities."""
    fields = cx.fields
    borrowed = set(range(len(cx.shapes))) - cx.free
    basis = _embed(cx, spec)
    arm, skew = _anchors(cx, spec, basis)
    inertia = _zeros(cx, spec.nbody, 9)
    moving = cx.binary('le', fields['body_inv_mass'], 0.)
    cx.issue('lt', moving, moving, .5)
    for col in range(9):
        cx.issue('copy_if', inertia.cols(col), fields['inv_inertia'].cols(col), moving)
    matrix = _assemble(cx, spec, basis, skew, inertia)
    _solve(cx, matrix)
    impulse = fields['impulse']
    point = impulse.cols(0, 3)
    torque = _math.emit_cross(cx, arm, point)
    for name, rows, ids, values in [('body', spec.nbody, spec.body_id, point),
                                    ('angular', spec.nbody, spec.body_id, torque),
                                    ('cable', spec.ncable, spec.cable_node, impulse.cols(6, 3))]:
        total = _zeros(cx, rows, 3)
        _conv.scatter_add_static(cx, total, ids, values)
        fields[name + '_impulse'] = total
    fields['fem_impulse'] = _project(cx, basis, impulse.cols(3, 3), transpose=True)
    for name in ('body', 'angular', 'fem', 'cable'):
        angular = name == 'angular'
        mass = fields[('body' if angular else name) + '_inv_mass']
        total = fields[name + '_impulse']
        velocity = 'omega' if angular else name + '_velocity'
        change = _math.emit_mat_vec(cx, inertia, total) if angular else _math._scale(cx, mass, total)
        result = cx.binary('add', fields[velocity], change)
        fixed = cx.binary('le', mass, 0.)
        reaction = _zeros(cx, *total.shape)
        opposite = cx.binary('neg', total)
        for axis in range(3):
            cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
            cx.issue('copy_if', result.cols(axis), fields[velocity].cols(axis), fixed)
        fields[name + '_reaction'] = reaction
        fields[velocity] = result
        _math._release(cx, fixed, opposite, change)
    for name in ('valid', 'no_response', 'failed'):
        flag = cx.temp(*fields[name].shape, nl.int32)
        cx.issue('copy', flag, fields[name])
        fields[name] = flag
    retained = borrowed | {fields[name].slot for name in BINDING.writes}
    for slot in set(range(len(cx.shapes))) - retained - cx.free:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(m, G=1):
    bodies, nodes, cables, cells = m.nbody, m.nfem, m.ncable, m.ntet
    links = len(m.body_id)
    dimensions = ((bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3), (bodies, 1), (bodies, 9), (links, 3),
                  (nodes, 3), (nodes, 3), (nodes, 1), (cells, 4), (links, 1), (links, 4), (cables, 3),
                  (cables, 3), (cables, 1), (1, 1), (links, 1), (links, 1), (links, 1), (cells, 1))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, dimensions, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(dimensions) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, body_velocity, omega, body_inv_mass, inv_inertia, local_anchor,
               fem_position, fem_velocity, fem_inv_mass, tets, owner, weights, cable_position,
               cable_velocity, cable_inv_mass, dt, compliance, beta, active, tet_valid):
        inputs = (xpos, xquat, body_velocity, omega, body_inv_mass, inv_inertia, local_anchor,
                  fem_position, fem_velocity, fem_inv_mass, tets, owner, weights, cable_position,
                  cable_velocity, cable_inv_mass, dt, compliance, beta, active, tet_valid)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(dimensions)], types)


def bind(xpos, xquat, body_velocity, omega, body_inv_mass, inv_inertia, body_id, local_anchor,
         fem_position, fem_velocity, fem_inv_mass, tets, owner, weights, cable_position, cable_velocity,
         cable_inv_mass, cable_node, dt, compliance=0, beta=0, active=True, tet_valid=True):
    """Validate inputs and pack shared topology as runtime batch fields."""
    nenv, bodies, width = xpos.shape
    nodes, cables, links, cells = fem_position.shape[1], cable_position.shape[1], len(owner), len(tets)
    if not links or not cells:
        raise ValueError('expected a nonempty joint and tetrahedron table')
    if any(array.dtype != np.float32 for array in (xpos, xquat, body_velocity, omega, inv_inertia, local_anchor,
                                                  fem_position, fem_velocity, weights, cable_position, cable_velocity)):
        raise TypeError('expected float32 states and weights')
    if (width != 3 or xquat.shape != (nenv, bodies, 4) or omega.shape != xpos.shape
            or inv_inertia.shape != (nenv, bodies, 3, 3) or local_anchor.shape != (links, 3)
            or weights.shape != (links, 4) or tets.shape != (cells, 4) or owner.shape != (links,)):
        raise ValueError('invalid joint shape')
    if any(array.dtype.kind not in 'iu' for array in (body_id, cable_node, tets, owner)):
        raise TypeError('expected integer topology')
    for ids, size in ((body_id, bodies), (cable_node, cables), (tets, nodes)):
        if (ids < 0).any() or (ids >= size).any():
            raise IndexError('joint index out of bounds')
    if body_id.shape != (links,) or cable_node.shape != (links,):
        raise ValueError('expected one body and cable node per joint')
    for cell, local in zip(owner, weights, strict=True):
        if 0 <= cell < cells and (len(set(tets[cell])) != 4 or not np.isfinite(local).all()
                                  or (local < 0).any() or (local > 1).any()
                                  or abs(local.sum() - 1) > 4 * np.finfo(np.float32).eps):
            raise ValueError('expected four distinct nodes and normalized barycentric weights')
    spec = Spec(bodies, nodes, cables, cells, tuple(map(int, body_id)), tuple(map(int, cable_node)))
    values = locals()
    arrays = {name: values[name] for name in BINDING.reads}
    for prefix, size in [('body', bodies), ('fem', nodes), ('cable', cables)]:
        position = xpos if prefix == 'body' else arrays[prefix + '_position']
        if position.shape != (nenv, size, 3) or arrays[prefix + '_velocity'].shape != position.shape:
            raise ValueError('expected matching (env, object, 3) states')
        for suffix in ('impulse', 'reaction'):
            arrays[prefix + '_' + suffix] = np.empty_like(position)
    for name, shape in [('body_inv_mass', (nenv, bodies)), ('fem_inv_mass', (nenv, nodes)),
                        ('cable_inv_mass', (nenv, cables)), ('dt', (nenv,)), ('compliance', (nenv, links)),
                        ('beta', (nenv, links))]:
        value = np.broadcast_to(np.asarray(arrays[name], np.float32), shape)
        if not np.isfinite(value).all() or (value < 0).any() or (name == 'dt' and (value == 0).any()):
            raise ValueError(f'invalid {name}')
        arrays[name] = value
    for name, size in [('active', links), ('tet_valid', cells)]:
        arrays[name] = np.broadcast_to(arrays[name], (nenv, size))
        if arrays[name].dtype != np.bool_:
            raise TypeError('expected boolean masks')
    arrays['owner'] = owner.clip(0, cells).astype(np.int32)
    arrays['owner'][owner < 0] = -1
    for name in ('tets', 'owner', 'weights', 'local_anchor'):
        arrays[name] = np.broadcast_to(arrays[name], (nenv, *arrays[name].shape))
    for name in ('anchors', 'anchor_velocity', 'body_response', 'impulse'):
        arrays[name] = np.empty((nenv, links, 3, 3), np.float32)
    arrays.update(valid=np.empty((nenv, links), bool), no_response=np.empty((nenv, links, 2), bool),
                  failed=np.empty(nenv, bool), fem_response=np.empty((nenv, links), np.float32),
                  angular_impulse=np.empty_like(xpos), angular_reaction=np.empty_like(xpos))
    return spec, _Data(nenv, np.float32, **arrays)


def run(*args, G=1, **kwargs):
    spec, data = bind(*args, **kwargs)
    result = build(spec, G).simulate(data)
    return JointResult(*(getattr(result, name) for name in BINDING.writes))
