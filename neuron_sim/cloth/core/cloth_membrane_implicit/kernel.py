"""Resident float32 membrane assembly and synchronous implicit velocity sweeps."""

from collections import namedtuple
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('cloth_membrane_implicit',
                  ('reference', 'position', 'velocity', 'mass', 'external_force', 'dt', 'material',
                   'fixed', 'target_velocity', 'active'),
                  ('valid', 'strain', 'face_force', 'tangent', 'damping', 'node_force', 'rhs', 'residual',
                   'reaction', 'velocity', 'position'))
ClothMembraneImplicit = namedtuple('ClothMembraneImplicit', BINDING.writes)


def _op(cx, name, dst, left, right=None):
    cx.ops.append((name, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['Vector'] += 1
    return dst


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name == 'scale_rows':
            dst = _conv._view(slots, dest)
            weight = _conv._view(slots, right)
            if weight.shape[2] == 1:
                weight = weight.broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=weight.broadcast(3, dst.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)
        elif name in ('outer', 'columns', 'reduce'):
            shape = slots[dest[0]].shape
            matrix = (128, shape[1] * shape[2], 9, 9)
            column = (128, shape[1] * shape[2], 9, 1)
            if name == 'reduce':
                nisa.tensor_reduce(dst=slots[dest[0]].reshape(column), data=slots[left[0]].reshape(matrix),
                                   axis=(3,), op=nl.add, engine=nisa.vector_engine)
            else:
                lhs = slots[left[0]]
                row = slots[right[0]].reshape((128, shape[1] * shape[2], 1, 9))
                source = lhs.reshape(column).broadcast(3, 9) if name == 'outer' else lhs.reshape(matrix)
                nisa.tensor_tensor(dst=slots[dest[0]].reshape(matrix), data1=source,
                                   data2=row.broadcast(2, 9), op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _scale(cx, vector, weight):
    return _op(cx, 'scale_rows', cx.temp(*vector.shape), vector, weight)


def _masked(cx, values, valid):
    result = cx.temp(*values.shape)
    cx.issue('fill', result, result, 0.)
    for index in range(values.shape[1]):
        cx.issue('copy_if', result.cols(index), values.cols(index), valid)
    return result


def _linear(cx, first, second, alpha, beta):
    result = _scale(cx, first, alpha)
    term = _scale(cx, second, beta)
    cx.issue('add', result, result, term)
    cx.release(term)
    return result


def _length(cx, edge):
    square = cx.binary('mul', edge, edge)
    total = cx.binary('add', square.cols(0), square.cols(1))
    cx.release(square)
    positive = cx.binary('ge', total, 2.**-126)
    safe = cx.select(positive, total, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', total, total, inverse)
    for tile in (positive, safe, inverse):
        cx.release(tile)
    return total


def _basis(cx, uv, active):
    first, second = (cx.binary('sub', uv.cols(start, 2), uv.cols(0, 2)) for start in (2, 4))
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    magnitude = cx.binary('abs', det)
    threshold, length = _length(cx, first), _length(cx, second)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, 2.**-23)
    valid = cx.binary('greater', magnitude, threshold)
    cx.issue('mul', valid, valid, active)
    inverse = emit_recip_or(cx, det, valid, 0.)
    area = cx.select(valid, magnitude, 0.)
    cx.issue('scale', area, area, 0.5)
    basis = []
    for axis in (1, 0):
        values = cx.temp(uv.shape[0], 3)
        cx.issue('mul', values.cols(1), second.cols(axis), inverse)
        cx.issue('mul', values.cols(2), first.cols(axis), inverse)
        negative = values.cols(axis + 1)
        cx.issue('neg', negative, negative)
        cx.issue('add', values.cols(0), values.cols(1), values.cols(2))
        cx.issue('neg', values.cols(0), values.cols(0))
        basis.append(_masked(cx, values, valid))
        cx.release(values)
    for tile in (first, second, det, cross, magnitude, threshold, length, inverse):
        cx.release(tile)
    return valid, area, basis


def _gather(cx, nodes, faces):
    packed = cx.temp(len(faces), 9)
    for index, face in enumerate(faces):
        for corner, node in enumerate(face):
            cx.issue('copy', packed.rows(index, 1).cols(3 * corner, 3), nodes.rows(node, 1))
    return packed


def _assemble(cx, local, faces, count):
    result = cx.temp(count, 3)
    cx.issue('fill', result, result, 0.)
    for index, face in enumerate(faces):
        for corner, node in enumerate(face):
            dst = result.rows(node, 1)
            cx.issue('add', dst, dst, local.rows(index, 1).cols(3 * corner, 3))
    return result


def _material(cx, faces, uv, position, material, active):
    rows = len(faces)
    valid, area, (du, dv) = _basis(cx, uv, active)
    points = _gather(cx, position, faces)
    edges = [cx.binary('sub', points.cols(start, 3), points.cols(0, 3)) for start in (3, 6)]
    cx.release(points)
    directions = []
    for basis in (du, dv):
        gradient = _linear(cx, *edges, basis.cols(1), basis.cols(2))
        directions.append(_masked(cx, gradient, valid))
        cx.release(gradient)
    warp, weft = directions
    for edge in edges:
        cx.release(edge)
    strain = cx.temp(rows, 3)
    for index, direction in enumerate((warp, weft)):
        norm = emit_dot3(cx, direction, direction)
        cx.issue('sub', norm, norm, valid)
        cx.issue('scale', strain.cols(index), norm, 0.5)
        cx.release(norm)
    shear = emit_dot3(cx, warp, weft)
    cx.issue('copy', strain.cols(2), shear)
    cx.release(shear)
    coeff = _masked(cx, material, valid)
    _op(cx, 'scale_rows', coeff, coeff, area)
    cx.release(area)
    stress = cx.binary('mul', coeff.cols(0, 3), strain)
    force, tangent, damping = cx.temp(rows, 9), cx.temp(rows, 81), cx.temp(rows, 81)
    for output in (force, tangent, damping):
        cx.issue('fill', output, output, 0.)
    mode = cx.temp(rows, 9)
    for index in range(3):
        for corner in range(3):
            block = mode.cols(3 * corner, 3)
            if index == 2:
                mixed = _linear(cx, warp, weft, dv.cols(corner), du.cols(corner))
                cx.issue('copy', block, mixed)
                cx.release(mixed)
            else:
                _op(cx, 'scale_rows', block, (warp, weft)[index], (du, dv)[index].cols(corner))
        load = _scale(cx, mode, stress.cols(index))
        cx.issue('sub', force, force, load)
        cx.release(load)
        for matrix, channel in ((tangent, index), (damping, 4 if index == 2 else 3)):
            weighted = _scale(cx, mode, coeff.cols(channel))
            outer = _op(cx, 'outer', cx.temp(rows, 81), mode, weighted)
            cx.issue('add', matrix, matrix, outer)
            cx.release(outer)
            cx.release(weighted)
    for tile in (mode, warp, weft, coeff):
        cx.release(tile)
    left = _linear(cx, du, dv, stress.cols(0), stress.cols(2))
    right = _linear(cx, du, dv, stress.cols(2), stress.cols(1))
    for row in range(3):
        geometric = _linear(cx, du, dv, left.cols(row), right.cols(row))
        for col in range(3):
            for axis in range(3):
                entry = tangent.cols(27 * row + 3 * col + 10 * axis)
                cx.issue('add', entry, entry, geometric.cols(col))
        cx.release(geometric)
    for tile in (du, dv, stress, left, right):
        cx.release(tile)
    return valid, strain, force, tangent, damping


def emit(cx, faces, iterations):
    """Read resident local binding fields and return the eleven outputs."""
    uv, position, velocity, mass, external, step, material, fixed, target, active = (
        cx.fields[name] for name in BINDING.reads)
    count = position.shape[0]
    outputs = _material(cx, faces, uv, position, material, active)
    force, tangent, damping = outputs[2:]
    node_force = _assemble(cx, force, faces, count)
    total = cx.binary('add', external, node_force)
    impulse = _scale(cx, total, step)
    cx.release(total)
    rhs = cx.binary('mul', mass, velocity)
    cx.issue('add', rhs, rhs, impulse)
    cx.release(impulse)
    operator = _scale(cx, tangent, step)
    cx.issue('add', operator, operator, damping)
    _op(cx, 'scale_rows', operator, operator, step)
    updated = cx.select(fixed, target, velocity)
    if iterations:
        absolute = cx.binary('abs', operator)
        sums = _op(cx, 'reduce', cx.temp(len(faces), 9), absolute)
        cx.release(absolute)
        divisor = _assemble(cx, sums, faces, count)
        cx.release(sums)
        cx.issue('add', divisor, divisor, mass)
        free = cx.binary('lt', fixed, 0.5)
        inverse = emit_recip_or(cx, divisor, free, 0.)
        cx.release(divisor)
        cx.release(free)
    for sweep in range(iterations + 1):
        local = _gather(cx, updated, faces)
        products = _op(cx, 'columns', cx.temp(len(faces), 81), operator, local)
        cx.release(local)
        action = _op(cx, 'reduce', cx.temp(len(faces), 9), products)
        cx.release(products)
        residual = _assemble(cx, action, faces, count)
        cx.release(action)
        inertia = cx.binary('mul', mass, updated)
        cx.issue('add', residual, residual, inertia)
        cx.release(inertia)
        cx.issue('sub', residual, residual, rhs)
        if sweep < iterations:
            cx.issue('mul', residual, residual, inverse)
            cx.issue('sub', updated, updated, residual)
            cx.issue('copy_if', updated, target, fixed)
            cx.release(residual)
    if iterations:
        cx.release(inverse)
    cx.release(operator)
    reciprocal = emit_recip(cx, step)
    rate = _scale(cx, residual, reciprocal)
    reaction = cx.select(fixed, rate, 0.)
    cx.release(rate)
    cx.release(reciprocal)
    advanced = _scale(cx, updated, step)
    cx.issue('add', advanced, advanced, position)
    return (*outputs, node_force, rhs, residual, reaction, updated, advanced)


def build(faces, nodes, iterations=8, *, G=1):
    """Specialize only topology, node count and sweep count; UVs remain inputs."""
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle indices')
    if ((faces < 0) | (faces >= nodes)).any():
        raise IndexError('face vertex out of bounds')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    topology = faces.tolist() or [[0, 0, 0]]
    rows = len(topology)
    vector = (max(nodes, 1), 3)
    sizes = ((rows, 6), vector, vector, vector, vector, (1, 1), (rows, 5), vector, vector, (rows, 1))
    cx.fields = {name: cx.temp(*size) for name, size in zip(BINDING.reads, sizes, strict=True)}
    outputs = tuple(tile.slot for tile in emit(cx, topology, iterations))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(reference, position, velocity, mass, external_force, dt, material, fixed, target_velocity, active):
        inputs = (reference, position, velocity, mass, external_force, dt, material, fixed, target_velocity, active)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(sizes)])


def _prepare(reference, position, velocity, faces, mass, external_force, dt, warp, weft, shear,
             stretch_damping=0., shear_damping=0., *, fixed=False, target_velocity=0., active=True):
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == external_force.shape):
        raise ValueError('expected matching node vectors (env, node, 3)')
    if any(array.dtype != np.float32 for array in (reference, position, velocity, external_force)):
        raise TypeError('expected float32 arrays')
    envs, nodes, _ = position.shape
    rows = len(faces)
    if reference.shape == (nodes, 2):
        reference = reference[faces]
    if reference.shape != (rows, 3, 2):
        raise ValueError('expected UVs per node or face corner')
    fixed = np.broadcast_to(fixed, (envs, nodes))
    active = np.broadcast_to(active, (envs, rows))
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    mass = np.broadcast_to(np.asarray(mass, np.float32), fixed.shape)
    if not (np.isfinite(mass) & (mass >= 0)).all() or (mass[~fixed] == 0).any():
        raise ValueError('expected nonnegative mass, positive on free nodes')
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')
    material = np.stack([np.broadcast_to(np.asarray(value, np.float32), active.shape)
                         for value in (warp, weft, shear, stretch_damping, shear_damping)], axis=-1)
    target = np.broadcast_to(np.asarray(target_velocity, np.float32), position.shape)
    data = SimpleNamespace(nenv=envs, nodes=nodes, rows=rows, reference=np.broadcast_to(reference, (envs, rows, 3, 2)),
                           position=position, velocity=velocity, mass=np.broadcast_to(mass[..., None], position.shape),
                           external_force=external_force, dt=np.broadcast_to(dt, (envs,)), material=material,
                           fixed=np.broadcast_to(fixed[..., None], position.shape), target_velocity=target,
                           active=active)
    if not rows:
        data.reference = np.zeros((envs, 1, 6), np.float32)
        data.active = np.zeros((envs, 1), bool)
        data.material = np.zeros((envs, 1, 5), np.float32)
    if not nodes:
        for name in ('position', 'velocity', 'external_force', 'mass', 'fixed', 'target_velocity'):
            setattr(data, name, np.full((envs, 1, 3), float(name == 'mass'), np.float32))
    return data


def _run(program, data, launch):
    rows, nodes = data.rows, data.nodes
    tails = ((rows,), (rows, 3), (rows, 3, 3), (rows, 9, 9), (rows, 9, 9)) + ((nodes, 3),) * 6
    result = ClothMembraneImplicit(*(np.empty((data.nenv, *tail), bool if index == 0 else np.float32)
                                     for index, tail in enumerate(tails)))
    batch = 128 * program.G
    for index, args in enumerate(program.batches(data)):
        for field, output in zip(result, launch(*args), strict=True):
            chunk = field[index * batch:(index + 1) * batch]
            chunk[:] = output.reshape(batch, -1)[:len(chunk), :prod(field.shape[1:])].reshape(chunk.shape)
    enabled = data.material[:, :rows][result.valid]
    if not (np.isfinite(enabled) & (enabled >= 0)).all():
        raise ValueError('expected finite nonnegative material coefficients')
    return result


def cloth_membrane_implicit(reference, position, velocity, faces, mass, external_force, dt, warp, weft, shear,
                            stretch_damping=0., shear_damping=0., *, fixed=False, target_velocity=0., active=True,
                            iterations=8, G=1):
    """Simulate a float32 step with static connectivity and runtime material axes."""
    program = build(faces, position.shape[1], iterations, G=G)
    data = _prepare(reference, position, velocity, faces, mass, external_force, dt, warp, weft, shear,
                    stretch_damping, shear_damping, fixed=fixed, target_velocity=target_velocity, active=active)
    return _run(program, data, program.simulate_batch)
