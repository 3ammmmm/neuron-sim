"""Resident first-fit batches and fixed-round two-body PGS."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_color_sweep',
                  ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'arm', 'frame', 'valid', 'friction'),
                  ('color', 'impulse', 'cvel', 'active'))


def _owners(cx, ids, dynamic):
    owners = []
    moving = []
    for body in range(dynamic.shape[0]):
        lower = cx.binary('ge', ids, body)
        upper = cx.binary('lt', ids, body + 1)
        mask = cx.binary('mul', lower, upper)
        _math._release(cx, lower, upper)
        owners.append(mask)
        moving.append(cx.binary('mul_rows', mask, dynamic.rows(body, 1)))
    return owners, moving


def _gather(cx, source, owners):
    result = cx.temp(owners[0].shape[0], source.shape[1])
    cx.issue('fill', result, result, 0.)
    for body, owner in enumerate(owners):
        mask = _math._join(cx, *([owner] * source.shape[1]))
        term = cx.binary('mul_rows', mask, source.rows(body, 1))
        cx.issue('add', result, result, term)
        _math._release(cx, mask, term)
    return result


def _color(cx, active, moving):
    """Propagate each slot's dynamic incidence to later slots of its color."""
    count = active.shape[0]
    color = cx.temp(count, 1, nl.int32)
    cx.issue('fill', color, color, -1)
    incidence = [cx.binary('add', *ends) for ends in zip(*moving, strict=True)]
    blocked = []
    batches = []
    label = cx.temp(1, 1, nl.int32)
    for slot in range(count):
        conflict = cx.binary('fill', active, 0.)
        for owner in incidence:
            shared = cx.binary('mul_rows', owner, owner.rows(slot, 1))
            cx.issue('add', conflict, conflict, shared)
            cx.release(shared)
        pending = cx.binary('copy', active.rows(slot, 1))
        blocked.append(cx.binary('fill', active, 0.))
        batches.append(cx.binary('fill', active, 0.))
        for number, busy in enumerate(blocked):
            free = cx.binary('le', busy.rows(slot, 1), 0.)
            take = batches[number].rows(slot, 1)
            cx.issue('mul', take, pending, free)
            cx.issue('sub', pending, pending, take)
            cx.issue('fill', label, label, number)
            cx.issue('copy_if', color.rows(slot, 1), label, take)
            mark = cx.binary('mul_rows', conflict, take)
            cx.issue('add', busy, busy, mark)
            _math._release(cx, mark, free)
        _math._release(cx, conflict, pending)
    _math._release(cx, label, *blocked, *incidence)
    return color, batches


def _geometry(cx, mass, inertia, arm, frame, side):
    rows, response = [], []
    for axis in range(3):
        linear = frame.cols(axis * 3, 3)
        if not side:
            linear = cx.binary('neg', linear)
        angular = _math.emit_cross(cx, arm, linear)
        spin = _math.emit_mat_vec(cx, inertia, angular)
        translation = _math._scale(cx, mass, linear)
        rows.append(_math._join(cx, angular, linear))
        response.append(_math._join(cx, spin, translation))
        _math._release(cx, angular, spin, translation)
        if not side:
            cx.release(linear)
    return rows, response


def _dot(cx, rows, vectors):
    total = cx.temp(rows[0].shape[0], 1)
    for side in range(2):
        product = cx.binary('mul', rows[side], vectors[side])
        part = cx.temp(*total.shape) if side else total
        cx.issue('sum_cols', part, product)
        cx.release(product)
        if side:
            cx.issue('add', total, total, part)
            cx.release(part)
    return total


def _solve(cx, relative, inverse, coupling, friction, batch, impulse):
    trial = cx.temp(*impulse.shape)
    delta = cx.temp(*impulse.shape)
    for axis, speed in enumerate(relative):
        if axis:
            correction = cx.binary('mul', coupling[axis - 1], delta.cols(0))
            cx.issue('add', speed, speed, correction)
            cx.release(correction)
        cx.issue('mul', speed, speed, inverse[axis])
        candidate = trial.cols(axis)
        cx.issue('sub', candidate, impulse.cols(axis), speed)
        cx.release(speed)
        if not axis:
            positive = cx.binary('ge', candidate, 0.)
            normal = cx.select(positive, candidate, 0.)
            cx.issue('sub', delta.cols(0), normal, impulse.cols(0))
            cx.release(positive)
    tangent = friction_disk_projection.emit(cx, normal, friction, trial.cols(1, 2), batch)
    cx.release(trial)
    cx.issue('sub', delta.cols(1, 2), tangent, impulse.cols(1, 2))
    for axis, value in enumerate((normal, tangent.cols(0), tangent.cols(1))):
        cx.issue('copy_if', impulse.cols(axis), value, batch)
    _math._release(cx, normal, tangent)
    return delta


def _commit(cx, velocity, response, moving, delta, batch):
    change = _math._scale(cx, delta.cols(0), response[0])
    for axis in (1, 2):
        term = _math._scale(cx, delta.cols(axis), response[axis])
        cx.issue('add', change, change, term)
        cx.release(term)
    for body, owner in enumerate(moving):
        selected = cx.binary('mul', owner, batch)
        mask = _math._join(cx, *([selected] * 6))
        dest = velocity.rows(body, 1)
        for slot in range(batch.shape[0]):
            updated = cx.binary('add', dest, change.rows(slot, 1))
            cx.issue('copy_if', dest, updated, mask.rows(slot, 1))
            cx.release(updated)
        _math._release(cx, selected, mask)
    cx.release(change)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction, iterations):
    """Borrow the eight input tiles; return four owned result tiles."""
    magnitude = cx.binary('abs', inv_inertia)
    total = cx.binary('abs', inv_mass)
    for col in range(9):
        cx.issue('add', total, total, magnitude.cols(col))
    zero = cx.binary('fill', total, 0.)
    dynamic = cx.binary('greater', total, zero)
    _math._release(cx, magnitude, total, zero)
    owners, moving, rows, response = [], [], [], []
    for side in range(2):
        masks, mobile = _owners(cx, body_id.cols(side), dynamic)
        owners.append(masks)
        moving.append(mobile)
        mass = _gather(cx, inv_mass, masks)
        inertia = _gather(cx, inv_inertia, masks)
        jac, action = _geometry(cx, mass, inertia, arm.cols(3 * side, 3), frame, side)
        rows.append(jac)
        response.append(action)
        _math._release(cx, mass, inertia)
    cx.release(dynamic)
    axes = list(zip(*rows, strict=True))
    actions = list(zip(*response, strict=True))
    diagonal = [_dot(cx, axes[axis], actions[axis]) for axis in range(3)]
    active = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', active, valid)
    zero = cx.binary('fill', valid, 0.)
    for entry in diagonal:
        positive = cx.binary('greater', entry, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.release(zero)
    color, batches = _color(cx, active, moving)
    impulse = cx.temp(valid.shape[0], 3)
    cx.issue('fill', impulse, impulse, 0.)
    velocity = cx.binary('copy', cvel)
    if iterations:
        inverse = [emit_recip_or(cx, entry, active, 0.) for entry in diagonal]
        coupling = [_dot(cx, axes[axis], actions[0]) for axis in (1, 2)]
        for _ in range(iterations):
            for batch in batches:
                snapshot = [_gather(cx, velocity, masks) for masks in owners]
                relative = [_dot(cx, axis, snapshot) for axis in axes]
                _math._release(cx, *snapshot)
                delta = _solve(cx, relative, inverse, coupling, friction, batch, impulse)
                for side in range(2):
                    _commit(cx, velocity, response[side], moving[side], delta, batch)
                cx.release(delta)
        _math._release(cx, *inverse, *coupling)
    for group in (*owners, *moving, *rows, *response, diagonal, batches):
        _math._release(cx, *group)
    return color, impulse, velocity, active


def build(m=None, G=1, *, nbody, nslot, iterations):
    if type(nbody) is not int or nbody < 1 or type(nslot) is not int or nslot < 0:
        raise ValueError('expected a positive body count and nonnegative slot count')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, iterations),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, iterations=iterations))
    cx = _conv.Context(G)
    if not nslot:
        velocity = cx.temp(nbody, 6)
        shape = cx.shapes[velocity.slot]
        cx.instructions['DMA'] = 2

        @nki.jit
        def empty(cvel):
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=cvel)
            nisa.dma_copy(dst=result, src=tile)
            return result

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            empty, (shape,), input_names=('cvel',), output_names=('cvel',))

    inputs = (cx.temp(nbody, 6), cx.temp(nbody, 1), cx.temp(nbody, 9), cx.temp(nslot, 2, nl.int32),
              cx.temp(nslot, 6), cx.temp(nslot, 9), cx.temp(nslot, 1, nl.int32), cx.temp(nslot, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(dtype).type for dtype in dtypes[:len(inputs)]))
