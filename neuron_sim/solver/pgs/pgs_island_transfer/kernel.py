"""Resident mixed-row PGS. Disjoint islands commute in a global slot scan."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

HISTORY = ('history_row_id', 'history_kind', 'history_body_id', 'history_valid', 'history_frame', 'history_impulse')
BINDING = Binding('pgs_island_transfer',
                  ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'efc_J', 'bias', 'efc_active', 'row_id',
                   'kind', 'frame', 'friction', *HISTORY),
                  ('body_island', 'row_island', 'source', 'warmstart', 'cvel', *HISTORY))


def _expand(data, target):
    if data.shape[2] != target.shape[2]:
        data = data.broadcast(2, target.shape[2])
    if data.shape[3] != target.shape[3]:
        data = data.broadcast(3, target.shape[3])
    return data


def execute_ops(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name in ('product', 'same', 'xor', 'where'):
            dst = _conv._view(slots, dest)
            lhs = _expand(_conv._view(slots, left), dst)
            rhs = _expand(_conv._view(slots, right), dst)
            if name == 'where':
                nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=rhs.view(nl.uint32))
            else:
                func = nl.multiply if name == 'product' else nl.equal if name == 'same' else nl.bitwise_xor
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        elif name == 'zero':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


class _Work:
    """Scratch owned by one emission phase; all arguments are borrowed."""

    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def temp(self, rows, width, dtype=nl.float32):
        tile = self.cx.temp(rows, width, dtype)
        self.temps.append(tile)
        return tile

    def finish(self, *keep):
        for tile in self.temps:
            if tile not in keep:
                self.cx.release(tile)
        self.temps.clear()

    def issue(self, name, dst, left, right=None):
        self.cx.ops.append((name, dst.ref(), left.ref(), None if right is None else right.ref()))
        self.cx.instructions['Vector'] += 1

    def op(self, name, left, right=None):
        if name in ('same', 'product', 'xor'):
            shape = tuple(map(max, left.shape, right.shape))
            dst = self.temp(*shape, nl.int32 if name == 'xor' else nl.float32)
            self.issue(name, dst, left, right)
        elif name == 'zero':
            dst = self.temp(*left.shape)
            self.issue(name, dst, left)
        else:
            dst = self.temp(left.shape[0], 1 if name in ('min_cols', 'sum_cols') else left.shape[1])
            self.cx.issue(name, dst, left, right)
        return dst

    def select(self, mask, value, default=0.):
        dst = self.op('fill', value, float(default))
        self.issue('where', dst, value, mask)
        return dst

    def dot(self, left, right):
        return self.op('sum_cols', self.op('product', left, right))

    def integer(self, value):
        dst = self.temp(*value.shape, nl.int32)
        self.cx.issue('copy', dst, value)
        return dst


def _partition(cx, mass, inertia, ends, active):
    work = _Work(cx)
    op = work.op
    bodies = mass.shape[1]
    indices = work.temp(1, bodies)
    labels = work.temp(1, bodies)
    for body in range(bodies):
        cx.issue('fill', indices.cols(body), indices.cols(body), float(body))
        magnitude = op('sum_cols', op('abs', inertia.rows(body, 1)))
        fixed = op('le', op('add', magnitude, op('abs', mass.cols(body))), 0.)
        cx.issue('copy', labels.cols(body), work.select(fixed, op('fill', fixed, float(bodies)), body))
    if ends is None:
        body_labels = work.integer(work.select(op('lt', labels, float(bodies)), labels, -1))
        work.finish(body_labels)
        return body_labels
    masks = [op('product', op('same', ends.cols(side), indices), active) for side in range(2)]
    edges = op('add', *masks)
    for row in range(ends.shape[0]):
        step = _Work(cx)
        edge = edges.rows(row, 1)
        roots = step.select(edge, labels, bodies)
        low = step.op('min_cols', roots)
        high = step.op('sub', step.dot(edge, labels), low)
        merge = step.op('product', step.op('same', labels, high), step.op('lt', high, float(bodies)))
        step.issue('where', labels, low, merge)
        step.finish()
    dynamic = op('lt', labels, float(bodies))
    body_labels = work.integer(work.select(dynamic, labels, -1))
    candidates = work.temp(*edges.shape)
    cx.issue('fill', candidates, candidates, float(bodies))
    work.issue('where', candidates, labels, edges)
    owners = op('min_cols', candidates)
    row_labels = work.integer(work.select(op('lt', owners, float(bodies)), owners, -1))
    work.finish(body_labels, row_labels, dynamic, *masks)
    return body_labels, row_labels, dynamic, masks


def _axis(cx, jac, masks, mass, inertia, enabled):
    """Expand signed endpoints into body columns once, before all sweeps."""
    bodies = mass.shape[1]
    dense = cx.temp(jac.shape[0], 6 * bodies)
    response = cx.temp(*dense.shape)
    for body in range(bodies):
        work = _Work(cx)
        block = dense.cols(6 * body, 6)
        delta = response.cols(6 * body, 6)
        cx.issue('fill', block, block, 0.)
        for side, mask in enumerate(masks):
            use = work.op('mul', enabled, mask.cols(body))
            work.issue('where', block, jac.cols(side * 6, 6), use)
        for axis in range(3):
            angular = work.dot(block.cols(0, 3), inertia.rows(body, 1).cols(axis * 3, 3))
            cx.issue('copy', delta.cols(axis), angular)
        work.issue('product', delta.cols(3, 3), block.cols(3, 3), mass.cols(body))
        work.finish()
    work = _Work(cx)
    diagonal = work.dot(dense, response)
    work.finish(diagonal)
    return dense, response, diagonal


def _project(cx, force, friction, contact):
    tangent = force.cols(1, 2)
    projected = friction_disk_projection.emit(cx, force.cols(0), friction, tangent, contact)
    cx.issue('copy', tangent, projected)
    cx.release(projected)


def _claim(cx, keys, old_keys, valid, old_valid, old_force):
    work = _Work(cx)
    source = work.op('fill', valid, -1.)
    finite = work.op('min_cols', work.op('lt', work.op('abs', old_force), float('inf')))
    available = work.op('mul', finite, old_valid)
    for old in reversed(range(old_valid.shape[0])):
        step = _Work(cx)
        match = step.op('product', valid, available.rows(old, 1))
        for current, previous in zip(keys, old_keys, strict=True):
            bits = step.op('xor', current, previous.rows(old, 1))
            equal = step.op('min_cols', step.op('zero', bits))
            cx.issue('mul', match, match, equal)
        cx.issue('copy_if', source, step.op('fill', source, float(old)), match)
        step.finish()
    for row in range(1, valid.shape[0]):
        step = _Work(cx)
        tail = source.rows(row, valid.shape[0] - row)
        duplicate = step.op('same', tail, source.rows(row - 1, 1))
        cx.issue('copy_if', tail, step.op('fill', tail, -1.), duplicate)
        step.finish()
    work.finish(source)
    return source


def _migrate(cx, source, frame, friction, contact, equality, old_frame, old_force):
    work = _Work(cx)
    op = work.op
    previous = op('fill', frame.cols(0, 3), 0.)
    basis = op('fill', frame, 0.)
    for old in range(old_force.shape[0]):
        hit = op('same', source, op('fill', source, float(old)))
        work.issue('where', previous, old_force.rows(old, 1), hit)
        work.issue('where', basis, old_frame.rows(old, 1), hit)
    world = op('product', basis.cols(0, 3), previous.cols(0))
    for axis in (1, 2):
        cx.issue('add', world, world, op('product', basis.cols(3 * axis, 3), previous.cols(axis)))
    warm = op('fill', previous, 0.)
    cx.issue('copy', warm.cols(0), previous.cols(0))
    for axis in range(3):
        cx.issue('copy_if', warm.cols(axis), work.dot(frame.cols(axis * 3, 3), world), contact)
    _clamp(work, warm.cols(0), equality)
    _project(cx, warm, friction, contact)
    work.finish(warm)
    return warm


def _clamp(work, value, equality):
    negative = work.op('mul', work.op('lt', value, 0.), work.op('le', equality, 0.))
    work.cx.issue('copy_if', value, work.op('fill', value, 0.), negative)


def _commit(work, velocity, response, row, delta, axes):
    changes = [work.op('product', response[axis].rows(row, 1), delta.cols(index))
               for index, axis in enumerate(axes)]
    for change in changes[1:]:
        work.cx.issue('add', changes[0], changes[0], change)
    work.cx.issue('add', velocity, velocity, changes[0])


def _solve(cx, velocity, jac, response, bias, inverse, friction, equality, valid, contact, warm, iterations):
    force = cx.binary('copy', warm)
    for row in range(force.shape[0]):
        work = _Work(cx)
        _commit(work, velocity, response, row, force.rows(row, 1), range(3))
        work.finish()
    for _ in range(iterations):
        for row in range(force.shape[0]):
            work = _Work(cx)
            op = work.op
            block = force.rows(row, 1)
            for axes, enabled in (((0,), valid), ((1, 2), contact)):
                part = block.cols(axes[0], len(axes))
                before = op('copy', part)
                for axis in axes:
                    speed = op('add', work.dot(jac[axis].rows(row, 1), velocity), bias.rows(row, 1).cols(axis))
                    step = op('mul', speed, inverse.rows(row, 1).cols(axis))
                    trial = op('sub', block.cols(axis), step)
                    cx.issue('copy_if', block.cols(axis), trial, enabled.rows(row, 1))
                if axes[0] == 0:
                    _clamp(work, part, equality.rows(row, 1))
                else:
                    _project(cx, block, friction.rows(row, 1), enabled.rows(row, 1))
                _commit(work, velocity, response, row, op('sub', part, before), axes)
            work.finish()
    return force


def emit(cx, cvel, mass, inertia, ends, efc_J, bias, active, row_id, kind, frame, friction,
         old_id, old_kind, old_ends, old_valid, old_frame, old_force, iterations):
    work = _Work(cx)
    op = work.op
    active = op('ge', active, 1.)
    bodies, rows, dynamic, masks = _partition(cx, mass, inertia, ends, active)
    equality = op('le', kind, 0.)
    contact = op('ge', kind, 2.)
    jac, response = [], []
    diagonal = work.temp(*bias.shape)
    for axis in range(3):
        enabled = active if not axis else contact
        dense, change, scale = _axis(cx, efc_J.cols(axis * 12, 12), masks, mass, inertia, enabled)
        jac.append(dense)
        response.append(change)
        cx.issue('copy', diagonal.cols(axis), scale)
        cx.release(scale)
    positive = op('greater', diagonal, op('fill', diagonal, 0.))
    valid = op('copy', positive.cols(0))
    cx.issue('copy_if', valid, op('min_cols', positive), contact)
    cx.issue('mul', contact, contact, valid)
    inverse = emit_recip(cx, work.select(positive, diagonal, 1.), seed=_vector_recip, steps=0)
    if old_valid is None:
        source = cx.binary('fill', valid, -1.)
        warm = cx.binary('fill', bias, 0.)
    else:
        source = _claim(cx, (row_id, kind, ends), (old_id, old_kind, old_ends), valid, old_valid, old_force)
        warm = _migrate(cx, source, frame, friction, contact, equality, old_frame, old_force)
    velocity = op('copy', cvel)
    force = _solve(cx, velocity, jac, response, bias, inverse, friction, equality, valid, contact, warm, iterations)
    for body in range(mass.shape[1]):
        work.issue('where', velocity.cols(6 * body, 6), cvel.cols(6 * body, 6), op('le', dynamic.cols(body), 0.))
    outputs = bodies, rows, work.integer(source), warm, velocity, row_id, kind, ends, work.integer(valid), frame, force
    for tile in (*jac, *response, *masks, dynamic, inverse, source):
        cx.release(tile)
    work.finish(*outputs)
    return outputs


def build(m=None, G=1, *, nbody=None, rows, iterations, history_rows=None):
    """Specialize capacities only. Omit transfers for zero-width ports."""
    if nbody is None:
        nbody = m.nbody
    if history_rows is None:
        history_rows = rows
    if nbody < 1 or rows < 0 or history_rows < 0 or type(iterations) is not int or iterations < 0:
        raise ValueError('expected positive body count and nonnegative row, history and sweep counts')
    if m is not None:
        return m.cache((__name__, G, nbody, rows, iterations, history_rows),
                       lambda: build(G=G, nbody=nbody, rows=rows, iterations=iterations, history_rows=history_rows))
    old = history_rows
    cx = _conv.Context(G)
    specs = ((1, 6 * nbody), (1, nbody), (nbody, 9), (rows, 2), (rows, 36), (rows, 3), (rows, 1),
             (rows, 1), (rows, 1), (rows, 9), (rows, 1), (old, 1), (old, 1), (old, 2), (old, 1), (old, 9), (old, 3))
    specs = specs[:3] if not rows else specs[:11] if not old else specs
    types = tuple(np.int32 if index in (3, 6, 7, 8, 11, 12, 13, 14) else np.float32 for index in range(len(specs)))
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(specs, types, strict=True)]
    if rows:
        ports = inputs if old else [*inputs, *([None] * len(HISTORY))]
        outputs = tuple(tile.slot for tile in emit(cx, *ports, iterations))
        names = BINDING.writes
    else:
        outputs = (_partition(cx, inputs[1], inputs[2], None, None).slot, inputs[0].slot)
        names = ('body_island', 'cvel')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, mass, inertia, ends=None, jac=None, bias=None, active=None, row_id=None, kind=None,
               frame=None, friction=None, old_id=None, old_kind=None, old_ends=None, old_valid=None,
               old_frame=None, old_force=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((cvel, mass, inertia, ends, jac, bias, active, row_id, kind, frame, friction,
                                       old_id, old_kind, old_ends, old_valid, old_frame, old_force)):
            if value is not None:
                nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types, input_names=BINDING.reads[:len(inputs)],
                        output_names=names)
