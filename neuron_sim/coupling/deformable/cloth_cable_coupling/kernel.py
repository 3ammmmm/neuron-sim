"""Triangle-to-segment links with both meshes resident in one NKI launch."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CoupledSide(NamedTuple):
    point_position: np.ndarray
    point_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


class ClothCableCoupling(NamedTuple):
    cloth: CoupledSide
    cable: CoupledSide


_SIDES = ('cloth_', 'cable_')
BINDING = Binding(
    'cloth_cable_coupling',
    ('cloth_position', 'cloth_velocity', 'cable_position', 'cable_velocity', 'weights', 'coordinate',
     'stiffness', 'damping', 'cloth_mass', 'cable_mass', 'dt', 'cloth_fixed', 'cable_fixed', 'active'),
    tuple(side + field for side in _SIDES for field in CoupledSide._fields),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _scale(cx, vectors, factors):
    result = cx.temp(*vectors.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vectors.cols(axis), factors)
    return result


def _active_vectors(cx, vectors):
    result = cx.binary('fill', vectors, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vectors.cols(axis), cx.fields['active'])
    return result


def _interpolate(cx, source, indices, basis):
    point = cx.temp(len(indices), 3)
    cx.issue('fill', point, point, 0.)
    for nodes, weight in zip(zip(*indices, strict=True), basis, strict=True):
        gathered = _conv.gather_static(cx, source, nodes)
        term = _scale(cx, gathered, weight)
        cx.issue('add', point, point, term)
        cx.release(term)
        cx.release(gathered)
    return point


def _assemble(cx, side, indices, basis):
    total = cx.temp(*cx.fields[side + 'position'].shape)
    cx.issue('fill', total, total, 0.)
    terms = [_scale(cx, cx.fields[side + 'point_force'], weight) for weight in basis]
    for link, nodes in enumerate(indices):
        for node, term in zip(nodes, terms, strict=True):
            target = total.rows(node, 1)
            cx.issue('add', target, target, term.rows(link, 1))
    for term in terms:
        cx.release(term)
    cx.fields[side + 'node_force'] = total


def _advance(cx, side):
    position, velocity, total, mass, fixed = (cx.fields[side + name] for name in
                                             ('position', 'velocity', 'node_force', 'mass', 'fixed'))
    free = cx.binary('lt', fixed, 1.)
    inverse = emit_recip_or(cx, mass, free, 0.)
    ones = cx.binary('fill', mass, 1.)
    step = cx.binary('mul_rows', ones, cx.fields['dt'])
    cx.release(ones)
    interval = cx.select(free, step, 0.)
    cx.release(step)
    moving = cx.binary('mask_bits', interval, 0x7fffffff)
    cx.release(free)
    reaction = cx.binary('fill', total, 0.)
    next_position = cx.binary('copy', position)
    next_velocity = cx.binary('copy', velocity)
    work = cx.temp(*mass.shape)
    for axis in range(3):
        cx.issue('neg', work, total.cols(axis))
        cx.issue('copy_if', reaction.cols(axis), work, fixed)
        cx.issue('mul', work, total.cols(axis), inverse)
        cx.issue('mul', work, work, interval)
        cx.issue('add', work, velocity.cols(axis), work)
        cx.issue('copy_if', next_velocity.cols(axis), work, moving)
        cx.issue('mul', work, work, interval)
        cx.issue('add', work, position.cols(axis), work)
        cx.issue('copy_if', next_position.cols(axis), work, moving)
    for tile in (work, moving, interval, inverse):
        cx.release(tile)
    cx.fields[side + 'reaction'] = reaction
    cx.fields[side + 'velocity'] = next_velocity
    cx.fields[side + 'position'] = next_position


def emit(cx, bindings):
    """Emit from resident input fields; retain the original state until both loads are assembled."""
    active = cx.fields['active']
    fraction = cx.select(active, cx.fields['coordinate'], 0.)
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    bary = tuple(cx.select(active, cx.fields['weights'].cols(axis), 0.) for axis in range(3))
    meshes = (('cloth_', [row[:3] for row in bindings], bary),
              ('cable_', [row[3:] for row in bindings], (complement, fraction)))
    for side, indices, basis in meshes:
        for field in ('position', 'velocity'):
            point = _interpolate(cx, cx.fields[side + field], indices, basis)
            cx.fields[side + 'point_' + field] = _active_vectors(cx, point)
            cx.release(point)

    force = cx.temp(len(bindings), 3)
    cx.issue('fill', force, force, 0.)
    for field, coefficient in (('point_position', 'stiffness'), ('point_velocity', 'damping')):
        diff = cx.binary('sub', cx.fields['cable_' + field], cx.fields['cloth_' + field])
        factor = cx.select(active, cx.fields[coefficient], 0.)
        term = _scale(cx, diff, factor)
        cx.issue('add', force, force, term)
        for tile in (diff, factor, term):
            cx.release(tile)
    cx.fields['cloth_point_force'] = force
    opposite = cx.binary('neg', force)
    cx.fields['cable_point_force'] = _active_vectors(cx, opposite)
    cx.release(opposite)
    for side, indices, basis in meshes:
        _assemble(cx, side, indices, basis)
        for tile in basis:
            cx.release(tile)
    for side in _SIDES:
        _advance(cx, side)


def build(bindings, ncloth, ncable, G=1):
    """Specialize static connectivity. Empty link sets use one disabled physical row."""
    rows = tuple(tuple(map(int, row)) for row in bindings) or ((0, 0, 0, 0, 0),)
    links = len(rows)
    cx = _conv.Context(G)
    sizes = (ncloth, ncloth, ncable, ncable, links, links, links, links, ncloth, ncable, 1, ncloth, ncable, links)
    for index, (name, size) in enumerate(zip(BINDING.reads, sizes, strict=True)):
        cx.fields[name] = cx.temp(size, 3 if index < 5 else 1, nl.int32 if index >= 11 else nl.float32)
    emit(cx, rows)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(cloth_position, cloth_velocity, cable_position, cable_velocity, weights, coordinate,
               stiffness, damping, cloth_mass, cable_mass, dt, cloth_fixed, cable_fixed, active):
        inputs = (cloth_position, cloth_velocity, cable_position, cable_velocity, weights, coordinate,
                  stiffness, damping, cloth_mass, cable_mass, dt, cloth_fixed, cable_fixed, active)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,) * 3)


def prepare(cloth_position, cloth_velocity, cable_position, cable_velocity, bindings, weights, coordinate,
            stiffness, damping, cloth_mass, cable_mass, dt, *, cloth_fixed=False, cable_fixed=False, active=True):
    """Validate cloth/cable coupling inputs and pack runtime ports without evaluating any forces."""
    nenv = len(cloth_position)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    shape = (nenv, len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active')
    fields = {'active': active, 'dt': np.broadcast_to(np.asarray(dt, np.float32), (nenv, 1))}
    for name, value in (('weights', weights), ('coordinate', coordinate),
                        ('stiffness', stiffness), ('damping', damping)):
        target = (*shape, 3) if name == 'weights' else shape
        array = np.broadcast_to(np.asarray(value, np.float32), target)
        valid = array[active]
        if not (np.isfinite(valid) & (valid >= 0)).all():
            raise ValueError(name)
        if name in ('weights', 'coordinate') and (valid > 1).any():
            raise ValueError(name)
        if name == 'weights' and (abs(valid.sum(axis=1) - 1) > 3 * np.finfo(np.float32).eps).any():
            raise ValueError(name)
        fields[name] = array
    used = active.any(axis=0)
    invalid = (bindings < 0).any(axis=1)
    for side, position, velocity, mass, fixed, nodes in (
        ('cloth_', cloth_position, cloth_velocity, cloth_mass, cloth_fixed, bindings[:, :3]),
        ('cable_', cable_position, cable_velocity, cable_mass, cable_fixed, bindings[:, 3:]),
    ):
        if position.ndim != 3 or position.shape != (nenv, position.shape[1], 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        invalid |= (nodes >= position.shape[1]).any(axis=1)
        if (invalid & used).any():
            raise IndexError('active binding index out of range')
        if any(len(set(row)) != len(row) for row in nodes[used]):
            raise ValueError('expected distinct element indices')
        fixed = np.broadcast_to(fixed, position.shape[:2])
        mass = np.broadcast_to(np.asarray(mass, np.float32), position.shape[:2])
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed masks')
        if not (mass[~fixed] > 0).all():
            raise ValueError('free nodes require positive mass')
        for name, value in (('position', position), ('velocity', velocity), ('mass', mass), ('fixed', fixed)):
            fields[side + name] = value
        for name in ('node_force', 'reaction'):
            fields[side + name] = np.empty_like(position)
        for name in ('point_position', 'point_velocity', 'point_force'):
            fields[side + name] = np.empty((nenv, max(1, len(bindings)), 3), np.float32)
    topology = bindings.copy()
    topology[invalid] = 0
    if not len(bindings):
        for name in ('weights', 'coordinate', 'stiffness', 'damping', 'active'):
            array = fields[name]
            fields[name] = np.zeros((nenv, 1, *array.shape[2:]), array.dtype)
    kernel = build(topology, cloth_position.shape[1], cable_position.shape[1])
    return kernel, _Data(nenv, np.dtype(np.float32), **fields), len(bindings)


def run(*args, **kwargs):
    kernel, data, links = prepare(*args, **kwargs)
    result = kernel.simulate(data)

    def side_result(side):
        values = [getattr(result, side + name) for name in CoupledSide._fields]
        return CoupledSide(*(value[:, :links] for value in values[:3]), *values[3:])

    return ClothCableCoupling(*(side_result(side) for side in _SIDES))
