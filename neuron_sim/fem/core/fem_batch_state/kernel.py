"""Runtime snapshot join, tetrahedral material update and nodal commit."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_plasticity import kernel as fem_plasticity
from neuron_sim.fem.material.fem_viscoelastic import kernel as fem_viscoelastic
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, Data


def _expand(value, dst):
    if value.shape[2] != dst.shape[2]:
        value = value.broadcast(2, dst.shape[2])
    if value.shape[3] != dst.shape[3]:
        value = value.broadcast(3, dst.shape[3])
    return value


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('eq', 'min', 'max', 'put'):
            dst = _conv._view(slots, dest)
            lhs = _expand(_conv._view(slots, left), dst)
            rhs = _conv._view(slots, right)
            if op == 'put':
                nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=_expand(rhs.view(nl.uint32), dst))
            else:
                func = nl.equal if op == 'eq' else (nl.minimum if op == 'min' else nl.maximum)
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=_expand(rhs, dst), op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _row(tile, index):
    return tile.rows(index, 1)


class _Graph:
    def __init__(self, cx):
        self.cx = cx
        self.constants = {}

    def fill(self, value, rows=1, width=1, dtype=nl.int32):
        tile = self.cx.temp(rows, width, dtype)
        self.cx.issue('fill', tile, tile, value)
        return tile

    def const(self, value):
        if value not in self.constants:
            self.constants[value] = self.fill(value)
        return self.constants[value]

    def op(self, name, left, right, dst=None):
        if dst is None:
            dst = self.cx.temp(*left.shape, nl.int32)
        if name in ('eq', 'min', 'max', 'put'):
            self.cx.ops.append((name, dst.ref(), left.ref(), right.ref()))
            self.cx.instructions['Vector'] += 1
        else:
            self.cx.issue(name, dst, left, right)
        return dst

    def put(self, dst, value, mask):
        self.op('put', value, mask, dst)


class FemStep(NamedTuple):
    state: Data
    stress: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


_FIELDS = ('env_id', 'node_id', 'source_id', 'reference', 'fixed', 'inv_mass', 'position', 'velocity',
           'temperature', 'element_id', 'tets', 'material_id', 'plastic', 'parameters', 'history',
           'plastic_strain', 'equivalent_plastic_strain')
BINDING = Binding('fem_batch_state', _FIELDS, _FIELDS)


class _Join(_Graph):
    def clear(self, dst, mask):
        self.put(dst, self.fill(0., dtype=nl.float32), mask)

    def equal(self, left, right):
        bits = self.op('eq', left, right, self.cx.temp(*left.shape))
        if left.shape[1] == 1:
            return bits
        result = self.cx.temp(left.shape[0], 1)
        self.cx.issue('min_cols', result, bits)
        return result

    def both(self, first, *others):
        for other in others:
            first = self.cx.binary('mul', first, other)
        return first

    def choose(self, mask, value, default=0.):
        result = self.cx.binary('copy', default) if isinstance(default, _conv.Tile) else self.cx.binary(
            'fill', value, default)
        self.put(result, value, mask)
        return result

    def lookup(self, indices, *tables):
        outputs = [self.fill(0, indices.shape[0], table.shape[1], self.cx.dtypes[table.slot]) for table in tables]
        for slot in range(tables[0].shape[0]):
            match = self.equal(indices, self.const(slot))
            for out, table in zip(outputs, tables, strict=True):
                self.put(out, _row(table, slot), match)
        return outputs

    def claim(self, keys, table):
        slots = self.fill(-1, keys.shape[0])
        for slot in range(table.shape[0]):
            self.put(slots, self.const(slot), self.equal(keys, _row(table, slot)))
        self.put(slots, self.const(-1), self.cx.binary('lt', keys.cols(3), 0.))
        return slots


def _unpack(cx, integers, reals, nnode, ntet):
    def rows(record, start, count, width):
        result = cx.temp(count, width, cx.dtypes[record.slot])
        for slot in range(count):
            cx.issue('copy', _row(result, slot), record.cols(start + width * slot, width))
        return result

    return (rows(integers, 4, nnode, 9), rows(reals, 0, nnode, 11),
            rows(integers, 4 + 9 * nnode, ntet, 13), rows(reals, 11 * nnode, ntet, 24))


def _restore(graph, old, target, reuse):
    cx = graph.cx
    before, old_motion, cells, old_material = old
    nodes, motion, elements, material = target
    nnode, ntet = nodes.shape[0], elements.shape[0]
    parents = graph.claim(nodes.cols(0, 4), before.cols(0, 4))
    owners = graph.claim(elements.cols(0, 4), cells.cols(0, 4))
    previous, prior = graph.lookup(owners, cells, old_material)
    matched = cx.binary('ge', owners, 0.)
    active = cx.binary('ge', elements.cols(3), 0.)
    fresh = graph.both(cx.binary('lt', parents, 0.),
                       cx.binary('lt', graph.equal(nodes.cols(0, 4), nodes.cols(4, 4)), .5))
    ancestry = matched
    compatible = graph.both(matched, graph.equal(elements.cols(4, 5), previous.cols(4, 5)),
                            graph.equal(material.cols(0, 5), prior.cols(0, 5)))
    slots = graph.fill(0, nnode)
    for index in range(nnode):
        cx.issue('fill', _row(slots, index), _row(slots, index), index)
    references = []
    connectivity = graph.fill(-1, ntet, 4)
    for corner in range(4):
        index = elements.cols(9 + corner)
        source, ref, local = graph.lookup(index, nodes.cols(4, 4), motion.cols(0, 3), slots)
        old_source, old_ref = graph.lookup(previous.cols(9 + corner), before.cols(4, 4), old_motion.cols(0, 3))
        ancestry = graph.both(ancestry, graph.equal(source, old_source))
        compatible = graph.both(compatible, graph.equal(ref, old_ref))
        references.append(ref)
        cx.issue('copy', connectivity.cols(corner), index)
        graph.put(connectivity.cols(corner), local, active)

    incidence = []
    for elem in range(ntet):
        for corner in range(4):
            hit = graph.equal(slots, _row(connectivity, elem).cols(corner))
            incidence.append(hit)
            split = graph.both(hit, fresh)
            graph.clear(split, cx.binary('lt', _row(ancestry, elem), .5))
            graph.put(parents, _row(previous, elem).cols(9 + corner), split)
    for corner in range(4):
        parent, = graph.lookup(connectivity.cols(corner), parents)
        compatible = graph.both(compatible, graph.equal(parent, previous.cols(9 + corner)))

    fixed, saved = graph.lookup(parents, before.cols(8), old_motion.cols(4, 7))
    found = cx.binary('ge', parents, 0.)
    graph.clear(found, cx.binary('lt', reuse, .5))
    movable = cx.binary('le', nodes.cols(8), 0.)
    graph.put(movable, graph.fill(1., dtype=nl.float32), fixed)
    restored = cx.binary('copy', motion.cols(4, 7))
    graph.put(restored.cols(6), saved.cols(6), found)
    graph.put(restored.cols(0, 6), saved.cols(0, 6), graph.both(found, movable))
    inherited = graph.choose(compatible, prior.cols(5, 19))
    history = cx.binary('copy', material.cols(5, 19))
    restore = cx.binary('copy', active)
    graph.clear(restore, cx.binary('lt', reuse, .5))
    graph.put(history, inherited, restore)
    return restored, history, connectivity, active, references, incidence


def _geometry(cx, reference, active):
    edges = [cx.binary('sub', vertex, reference[0]) for vertex in reference[1:]]
    normals = [emit_cross(cx, edges[axis - 2], edges[axis - 1]) for axis in range(3)]
    signed = cx.select(active, emit_dot3(cx, edges[0], normals[0]), 1.)
    inverse = emit_recip(cx, signed, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    gradients = [_scale(cx, inverse, normal) for normal in normals]
    base = cx.binary('add', gradients[0], gradients[1])
    base = cx.binary('neg', cx.binary('add', base, gradients[2]))
    volume = cx.binary('scale', cx.binary('mask_bits', signed, 0x7fffffff), -1. / 6.)
    return _join(cx, base, *gradients, volume, *gradients, signed)


def _response(graph, elements, material, restored, history, connectivity, active, references, dt):
    cx = graph.cx
    ntet = elements.shape[0]
    geometry = _geometry(cx, references, active)
    current = cx.temp(4 * ntet, 3)
    rest = cx.temp(4 * ntet, 3)
    for corner, ref in enumerate(references):
        vertex, = graph.lookup(connectivity.cols(corner), restored.cols(0, 3))
        cx.issue('copy', current.rows(corner * ntet, ntet), vertex)
        cx.issue('copy', rest.rows(corner * ntet, ntet), ref)
    local = np.arange(4 * ntet).reshape(4, ntet).T
    plastic = graph.both(active, elements.cols(8))
    maxwell = cx.temp(ntet, 1, nl.int32)
    cx.issue('mul', maxwell, active, cx.binary('le', elements.cols(8), 0.))
    params = [material.cols(index) for index in range(4)]
    tau = cx.select(maxwell, material.cols(4), 1.)
    interval = graph.fill(0., ntet, dtype=nl.float32)
    graph.put(interval, dt, graph.const(1))
    visc = fem_viscoelastic.emit(cx, local, geometry, current, history.cols(0, 9), *params, tau, interval,
                                maxwell, graph.fill(0, ntet))
    solid = fem_plasticity.emit(cx, cx.binary('sub', current, rest), *params, history.cols(9, 9), history.cols(18),
                                plastic, geometry.cols(0, 13), local)
    updated = _join(cx, visc[2], solid[6], solid[7])
    stress = graph.choose(plastic, solid[5], visc[6])
    forces = graph.choose(plastic, solid[8], visc[7])
    return updated, stress, forces


def emit(cx, bank, values, ids, fields, reset, dt, saved_shape, shape):
    graph = _Join(cx)
    matches = graph.equal(bank.cols(0, 4), ids.cols(0, 4))
    selected = graph.fill(-1, 1, bank.shape[1])
    saved = graph.fill(0., 1, values.shape[1], nl.float32)
    for index in range(bank.shape[0]):
        graph.put(selected, _row(bank, index), _row(matches, index))
        graph.put(saved, _row(values, index), _row(matches, index))
    reuse = graph.both(graph.equal(selected.cols(0, 4), ids.cols(0, 4)), cx.binary('le', reset, 0.))
    old = _unpack(cx, selected, saved, *saved_shape)
    target = _unpack(cx, ids, fields, *shape)
    nodes, motion, elements, material = target
    restored, history, connectivity, active, references, incidence = _restore(graph, old, target, reuse)
    updated, stress, forces = _response(graph, elements, material, restored, history, connectivity,
                                        active, references, dt)
    nodal = cx.binary('fill', restored.cols(0, 3), 0.)
    for index, hit in enumerate(incidence):
        force = _row(forces, index // 4).cols(3 * (index % 4), 3)
        term = cx.binary('fill', nodal, 0.)
        graph.put(term, force, hit)
        cx.issue('add', nodal, nodal, term)
    free = graph.both(cx.binary('ge', nodes.cols(3), 0.), cx.binary('le', nodes.cols(8), 0.))
    graph.clear(free, cx.binary('le', dt, 0.))
    interval = cx.binary('fill', free, 0.)
    graph.put(interval, dt, free)
    position, velocity = restored.cols(0, 3), restored.cols(3, 3)
    delta = _scale(cx, interval, _scale(cx, motion.cols(3), nodal))
    speed = graph.choose(free, cx.binary('add', velocity, delta), velocity)
    moved = graph.choose(free, cx.binary('add', position, _scale(cx, interval, speed)), position)
    return restored, history, connectivity, _join(cx, moved, speed), updated, stress, forces, nodal


def _words(ids):
    """Four exact signed limbs: vector comparisons never round a 64-bit identity."""
    return np.ascontiguousarray(ids, dtype='<i8').view('<i2').reshape(*ids.shape, 4).astype(np.int32)


def _pack(state, shape):
    if state.dtype != np.float32:
        raise TypeError('expected float32 FEM snapshot')
    if (state.node_id.shape[1], state.element_id.shape[1]) != shape:
        raise ValueError('snapshot capacity differs from build')

    def flatten(*parts):
        return np.concatenate([part.reshape(state.nenv, -1) for part in parts], axis=1)

    nodes = np.concatenate((_words(state.node_id), _words(state.source_id), state.fixed[..., None]), axis=2)
    cells = np.concatenate((_words(state.element_id), _words(state.material_id), state.plastic[..., None],
                            state.tets.astype(np.int32)), axis=2)
    motion = np.concatenate((state.reference, state.inv_mass[..., None], state.position, state.velocity,
                             state.temperature[..., None]), axis=2)
    material = np.concatenate((state.parameters, state.history.reshape(state.nenv, shape[1], 9),
                               state.plastic_strain.reshape(state.nenv, shape[1], 9),
                               state.equivalent_plastic_strain[..., None]), axis=2)
    return flatten(_words(state.env_id), nodes, cells), flatten(motion, material)


def _snapshot(initial, motion, history, tets, temperature):
    fields = dict(position=motion[..., :3], velocity=motion[..., 3:6], temperature=temperature,
                  tets=tets.astype(initial.tets.dtype, copy=False),
                  history=history[..., :9].reshape(initial.history.shape),
                  plastic_strain=history[..., 9:18].reshape(initial.history.shape),
                  equivalent_plastic_strain=history[..., 18])
    return initial.replace(**{name: fields.get(name, getattr(initial, name)).copy() for name in BINDING.writes})


@dataclass(kw_only=True)
class BatchKernel(_conv.Kernel):
    saved_shape: tuple
    shape: tuple

    def run(self, saved, initial, dt, reset=None, *, launch=None):
        """Return the pre-integration snapshot and the fully committed step."""
        count, capacity = initial.nenv, self.shapes[0][2]
        if not count or not 0 < saved.nenv <= capacity:
            raise ValueError('expected nonempty snapshots within saved capacity')
        if reset is None:
            reset = np.zeros(count, bool)
        if not isinstance(reset, np.ndarray) or reset.shape != (count,) or reset.dtype != bool:
            raise ValueError('expected boolean destination reset mask')
        dt = np.asarray(dt, np.float32)
        if dt.ndim or not np.isfinite(dt) or dt < 0:
            raise ValueError('expected finite nonnegative scalar dt')
        width = 128 * self.G
        bank = []
        for array, shape in zip(_pack(saved, self.saved_shape), self.shapes[:2], strict=True):
            padded = np.full((capacity, array.shape[1]), -1, array.dtype)
            padded[:saved.nenv] = array
            bank.append(np.broadcast_to(padded, shape).copy())
        inputs = (*_pack(initial, self.shape), reset.astype(np.int32), np.full(count, dt, np.float32))
        chunks = []
        for start in range(0, count, width):
            indices = np.arange(start, start + width)
            indices[indices >= count] = 0
            args = [array[indices].reshape(shape) for array, shape in zip(inputs, self.shapes[2:], strict=True)]
            chunks.append((launch or self.simulate_batch)(*bank, *args))
        motion, prior, tets, final, history, stress, forces, nodal = (
            np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count] for parts in zip(*chunks, strict=True))
        restored = _snapshot(initial, motion, prior, tets, motion[..., 6])
        result = _snapshot(initial, final, history, tets, motion[..., 6])
        return restored, FemStep(result, stress.reshape(initial.history.shape), forces.reshape(*tets.shape, 3), nodal)


def build(saved, initial=None, G=1, *, capacity=None):
    """Specialize only on the two slot capacities and the saved environment bound."""
    initial = saved if initial is None else initial
    capacity = saved.nenv if capacity is None else capacity
    saved_shape = (saved.node_id.shape[1], saved.element_id.shape[1])
    shape = (initial.node_id.shape[1], initial.element_id.shape[1])
    if min(capacity, *saved_shape, *shape) < 1:
        raise ValueError('expected positive capacities')
    cx = _conv.Context(G)

    def records(rows, nnode, ntet):
        return cx.temp(rows, 4 + 9 * nnode + 13 * ntet, nl.int32), cx.temp(rows, 11 * nnode + 24 * ntet)

    inputs = (*records(capacity, *saved_shape), *records(1, *shape), cx.temp(1, 1, nl.int32), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, saved_shape, shape))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('batch state exceeds static partition storage')

    @nki.jit
    def kernel(bank, values, ids, fields, reset, dt):
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((bank, values, ids, fields, reset, dt)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    # The ports are packed tables, not the binding's fields: name them for a launch on the device.
    return BatchKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:6], (np.int32, np.float32) * 3,
                       input_names=('bank', 'values', 'ids', 'fields', 'reset', 'dt'),
                       output_names=('motion', 'prior', 'tets', 'final', 'history', 'stress', 'forces', 'nodal'),
                       saved_shape=saved_shape, shape=shape)
