"""Compliant FEM/cloth ties with static connectivity and per-frame material data."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

CoupledSide = namedtuple('CoupledSide', 'point_position point_velocity point_force node_force '
                         'reaction position velocity')
FemClothCoupling = namedtuple('FemClothCoupling', 'fem cloth gap relative_velocity normal_gap tangent_gap '
                             'normal_velocity tangent_velocity normal_force tangent_force')
_SIDES = ('fem', 'cloth')
_COEFF = ('normal_stiffness', 'tangent_stiffness', 'normal_damping', 'tangent_damping')
_MASKS = ('fem_fixed', 'cloth_fixed', 'active')
BINDING = Binding(
    'fem_cloth_coupling',
    ('fem_position', 'fem_velocity', 'fem_weights', 'cloth_position', 'cloth_velocity', 'cloth_weights',
     'normal', *_COEFF, 'fem_inv_mass', 'cloth_inv_mass', 'dt', *_MASKS),
    tuple(f'{side}_{field}' for side in _SIDES for field in CoupledSide._fields) + FemClothCoupling._fields[2:],
)


def _scale(cx, scalar, vector):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), scalar, vector.cols(axis))
    return result


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _sample(cx, state, nodes, weights, active, face=False):
    corners = [gather_static(cx, state, column) for column in nodes.T]
    axis = None
    if face:
        first = cx.binary('sub', corners[1], corners[0])
        second = cx.binary('sub', corners[2], corners[0])
        axis = emit_cross(cx, first, second)
        cx.release(first)
        cx.release(second)
    total = _scale(cx, weights.cols(0), corners[0])
    cx.release(corners[0])
    for index, corner in enumerate(corners[1:], 1):
        updated = emit_scale_add(cx, total, weights.cols(index), corner)
        cx.release(corner)
        cx.release(total)
        total = updated
    point = _masked(cx, active, total)
    cx.release(total)
    return point, axis


def _reciprocal(cx, value):
    return cx.binary('recip_exact', value)


def _projections(cx, normal, active, gap, relative):
    axis = _masked(cx, active, normal)
    magnitude = cx.binary('abs', axis)
    cx.issue('neg', magnitude, magnitude)
    maximum = cx.temp(axis.shape[0], 1)
    cx.issue('min_cols', maximum, magnitude)
    cx.release(magnitude)
    cx.issue('neg', maximum, maximum)
    safe = cx.select(active, maximum, 1.)
    cx.release(maximum)
    divisor = cx.temp(*axis.shape)
    for col in range(3):
        cx.issue('copy', divisor.cols(col), safe)
    cx.release(safe)
    direction = emit_div(cx, axis, divisor, seed=_reciprocal, steps=0)
    cx.release(divisor)
    cx.release(axis)
    squared = emit_dot3(cx, direction, direction)
    denominator = cx.select(active, squared, 1.)
    cx.release(squared)
    inverse = emit_recip(cx, denominator, seed=_reciprocal, steps=0)
    cx.release(denominator)
    projected = []
    for vector in (gap, relative):
        factor = emit_dot3(cx, direction, vector)
        cx.issue('mul', factor, factor, inverse)
        projected.append(_scale(cx, factor, direction))
        cx.release(factor)
    cx.release(direction)
    cx.release(inverse)
    return projected


def _force(cx, gap, velocity, stiffness, damping, active):
    elastic = _scale(cx, stiffness, gap)
    combined = emit_scale_add(cx, elastic, damping, velocity)
    cx.release(elastic)
    result = _masked(cx, active, combined)
    cx.release(combined)
    return result


def _advance(cx, nodes, position, velocity, weights, load, inv_mass, fixed, active, dt):
    force = cx.binary('fill', position, 0.)
    contributions = []
    for corner in range(nodes.shape[1]):
        weight = cx.select(active, weights.cols(corner), 0.)
        contributions.append(_scale(cx, weight, load))
        cx.release(weight)
    for row, indices in enumerate(nodes):
        for index, contribution in zip(indices, contributions, strict=True):
            scatter_add_static(cx, force, (index,), contribution.rows(row, 1))
    for contribution in contributions:
        cx.release(contribution)
    balancing = cx.binary('neg', force)
    reaction = _masked(cx, fixed, balancing)
    cx.release(balancing)
    step = cx.binary('fill', inv_mass, 1.)
    cx.issue('mul_rows', step, step, dt)
    magnitude = cx.binary('abs', step)
    zero = cx.binary('fill', step, 0.)
    free = cx.binary('greater', magnitude, zero)
    cx.release(magnitude)
    cx.issue('copy_if', free, zero, fixed)
    cx.release(zero)
    impulse = cx.binary('mul', step, inv_mass)
    updated = emit_scale_add(cx, velocity, impulse, force)
    cx.release(impulse)
    moved = emit_scale_add(cx, position, step, updated)
    cx.release(step)
    for result, old in ((updated, velocity), (moved, position)):
        for col in range(3):
            selected = cx.select(free, result.cols(col), old.cols(col))
            cx.issue('copy', result.cols(col), selected)
            cx.release(selected)
    cx.release(free)
    return force, reaction, moved, updated


def emit(cx, fem_nodes, cloth_nodes, derive_normal=False):
    """Borrow resident binding fields and return owned tiles in BINDING.writes order."""
    fields = cx.fields
    active = fields['active']
    points = []
    sides = []
    for side, nodes in zip(_SIDES, (fem_nodes, cloth_nodes), strict=True):
        position, velocity, weights, mass, fixed = (fields[f'{side}_{name}'] for name in
                                                   ('position', 'velocity', 'weights', 'inv_mass', 'fixed'))
        point, face = _sample(cx, position, nodes, weights, active, derive_normal and side == 'cloth')
        speed, _ = _sample(cx, velocity, nodes, weights, active)
        points.append((point, speed))
        sides.append((nodes, position, velocity, weights, mass, fixed))
    gap = cx.binary('sub', points[1][0], points[0][0])
    relative = cx.binary('sub', points[1][1], points[0][1])
    normal = face if derive_normal else fields['normal']
    normal_gap, normal_speed = _projections(cx, normal, active, gap, relative)
    if derive_normal:
        cx.release(face)
    tangent_gap = cx.binary('sub', gap, normal_gap)
    tangent_speed = cx.binary('sub', relative, normal_speed)
    normal_force = _force(cx, normal_gap, normal_speed, fields['normal_stiffness'], fields['normal_damping'], active)
    tangent_force = _force(cx, tangent_gap, tangent_speed, fields['tangent_stiffness'],
                           fields['tangent_damping'], active)
    load = cx.binary('add', normal_force, tangent_force)
    negative = cx.binary('neg', load)
    opposite = _masked(cx, active, negative)
    cx.release(negative)
    result = []
    for sampled, side, force in zip(points, sides, (load, opposite), strict=True):
        nodes, position, velocity, weights, mass, fixed = side
        advanced = _advance(cx, nodes, position, velocity, weights, force, mass, fixed, active, fields['dt'])
        result.extend((*sampled, force, *advanced))
    return (*result, gap, relative, normal_gap, tangent_gap, normal_speed, tangent_speed, normal_force, tangent_force)


def build(fem_nodes, cloth_nodes, nfem, ncloth, G=1, *, derive_normal=False):
    """Specialize connectivity, not weights, coefficients, normals, masks or states."""
    fem_nodes, cloth_nodes = np.asarray(fem_nodes), np.asarray(cloth_nodes)
    if fem_nodes.ndim != 2 or fem_nodes.shape[1] not in (3, 4) or cloth_nodes.shape != (len(fem_nodes), 3):
        raise ValueError('expected paired FEM face/tet and cloth triangle rows')
    ties = len(fem_nodes)
    if not ties:
        raise ValueError('use fem_cloth_coupling for empty bindings')
    for nodes, size in ((fem_nodes, nfem), (cloth_nodes, ncloth)):
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer node indices')
        if (nodes < 0).any() or (nodes >= size).any():
            raise IndexError('node index out of range')
    sizes = ((nfem, 3), (nfem, 3), fem_nodes.shape, (ncloth, 3), (ncloth, 3), cloth_nodes.shape,
             (ties, 3), *((ties, 1),) * 4, (nfem, 1), (ncloth, 1), (1, 1), (nfem, 1), (ncloth, 1), (ties, 1))
    cx = Context(G)
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _MASKS else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, fem_nodes, cloth_nodes, derive_normal))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(fp, fv, fw, cp, cv, cw, normal, kn, kt, dn, dtan, fm, cm, dt, ff, cf, active):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((fp, fv, fw, cp, cv, cw, normal, kn, kt, dn, dtan, fm, cm, dt, ff, cf, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)], dtypes)


def fem_cloth_coupling(
    fem_position, fem_velocity, fem_nodes, fem_weights,
    cloth_position, cloth_velocity, cloth_nodes, cloth_weights,
    normal, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping,
    fem_inv_mass, cloth_inv_mass, dt, *, fem_fixed=False, cloth_fixed=False, active=True, G=1,
):
    """Run float32 ties. None for normal selects the current nondegenerate cloth face."""
    count = len(fem_position)
    ties = len(fem_nodes)
    data = SimpleNamespace(nenv=count)

    def mask(value, shape):
        field = np.broadcast_to(value, shape)
        if field.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return field

    enabled = mask(active, (count, ties))
    data.active = enabled if ties else np.zeros((count, 1), np.bool_)
    topology = []
    for side, position, velocity, nodes, weights, mass, fixed in (
        ('fem', fem_position, fem_velocity, fem_nodes, fem_weights, fem_inv_mass, fem_fixed),
        ('cloth', cloth_position, cloth_velocity, cloth_nodes, cloth_weights, cloth_inv_mass, cloth_fixed),
    ):
        if position.ndim != 3 or position.shape[::2] != (count, 3) or position.shape != velocity.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        nodes = np.asarray(nodes).copy()
        if nodes.ndim != 2 or len(nodes) != ties:
            raise ValueError('expected paired node rows')
        invalid = ((nodes < 0) | (nodes >= position.shape[1])).any(axis=1)
        nodes[invalid & ~enabled.any(axis=0)] = 0
        topology.append(nodes if ties else np.zeros((1, nodes.shape[1]), nodes.dtype))
        bary = np.broadcast_to(np.asarray(weights, np.float32), (count, *nodes.shape))
        used = bary[enabled]
        tolerance = nodes.shape[1] * np.finfo(np.float32).eps
        if not ((used >= 0) & (used <= 1)).all() or (abs(used.sum(axis=1) - 1) > tolerance).any():
            raise ValueError('expected barycentric weights summing to one')
        setattr(data, side + '_position', position)
        setattr(data, side + '_velocity', velocity)
        setattr(data, side + '_weights', bary if ties else np.zeros((count, 1, nodes.shape[1]), np.float32))
        setattr(data, side + '_inv_mass', np.broadcast_to(mass, position.shape[:2]))
        setattr(data, side + '_fixed', mask(fixed, position.shape[:2]))
    data.dt = np.broadcast_to(dt, (count, 1))
    data.normal = np.broadcast_to(np.asarray(normal if normal is not None else 0., np.float32),
                                  (count, ties, 3))
    if normal is not None:
        axes = data.normal[enabled]
        if not np.isfinite(axes).all() or (axes == 0).all(axis=1).any():
            raise ValueError('expected finite nonzero active normals')
    if not ties:
        data.normal = np.zeros((count, 1, 3), np.float32)
    for name, value in zip(_COEFF, (normal_stiffness, tangent_stiffness, normal_damping, tangent_damping), strict=True):
        field = np.broadcast_to(np.asarray(value, np.float32), (count, ties))
        used = field[enabled]
        if not (np.isfinite(used) & (used >= 0)).all():
            raise ValueError('expected finite nonnegative coefficients')
        setattr(data, name, field if ties else np.zeros((count, 1), np.float32))
    program = build(*topology, fem_position.shape[1], cloth_position.shape[1], G, derive_normal=normal is None)
    chunks = [[] for _ in program.writes]
    for args in program.batches(data):
        for parts, output in zip(chunks, program.simulate_batch(*args), strict=True):
            parts.append(output.reshape(128 * G, -1, 3))
    values = []
    for name, parts in zip(program.writes, chunks, strict=True):
        rows = ties
        for side in _SIDES:
            if name.startswith(side + '_') and not name.startswith(side + '_point_'):
                rows = getattr(data, side + '_position').shape[1]
        values.append(np.concatenate(parts)[:count, :rows] if parts else np.empty((0, rows, 3), np.float32))
    return FemClothCoupling(CoupledSide(*values[:7]), CoupledSide(*values[7:14]), *values[14:])
