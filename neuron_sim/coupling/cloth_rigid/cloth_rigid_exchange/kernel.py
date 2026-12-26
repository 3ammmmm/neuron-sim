"""Snapshot cloth reactions with device-resolved material and body routes."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cloth.loads.cloth_attachment import kernel as cloth_attachment
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor.kernel import _corners, _routes, _scatter
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import (
    execute_compare_ops as _execute, vector_op as _op,
    same_bits as _same, zeros as _zeros)

Exchange = namedtuple('Exchange', BINDING.writes)
_MASKS = ('active', 'face_active', 'seam_active')
_INTS = ('count', 'faces', 'face_id', 'seam_id', 'attachment_id', 'attachment_face', 'attachment_seam', 'body')


def _resolve(cx, family, corners=None):
    fields = cx.fields
    ids, enabled = fields[family + '_id'], fields[family + '_active']
    reference = fields['attachment_' + family]
    found = (_zeros(cx, reference.shape[0], 1) if corners is not None
             else cx.binary('lt', reference, 0))
    for slot in range(ids.shape[0]):
        match = _same(cx, reference, ids.rows(slot, 1))
        cx.issue('mul_rows', match, match, enabled.rows(slot, 1))
        cx.issue('add', found, found, match)
        if corners is not None:
            _op(cx, 'put', corners, fields['faces'].rows(slot, 1), match)
        cx.release(match)
    return found


def _read(cx, routes, source):
    result = _zeros(cx, routes[0].shape[0], source.shape[1])
    for slot, mask in enumerate(routes):
        _op(cx, 'put', result, source.rows(slot, 1), mask)
    return result


def emit(cx):
    """Gather a private triangle and anchor per link, then transpose the routes."""
    fields = cx.fields
    links = fields['active'].shape[0]
    corners = _zeros(cx, links, 3, nl.int32)
    live = _resolve(cx, 'face', corners)
    seams = _resolve(cx, 'seam')
    cx.issue('mul', live, live, seams)
    cx.issue('mul', live, live, fields['active'])
    cx.release(seams)
    count = _zeros(cx, links, 3, nl.int32)
    _op(cx, 'put', count, fields['count'], live)
    valid = cx.binary('greater', count, corners)
    complete = cx.temp(links, 1)
    cx.issue('min_cols', complete, valid)
    cx.issue('mul', live, live, complete)
    _math._release(cx, count, valid, complete)
    identity = cx.temp(links, 1, nl.int32)
    cx.issue('fill', identity, identity, -1)
    cx.issue('copy_if', identity, fields['attachment_id'], live)

    nodes = _corners(cx, corners, fields['position'].shape[0], live)
    cx.release(corners)
    bodies = _routes(cx, fields['body'], fields['xpos'].shape[0], live)
    position, velocity = (_read(cx, nodes, fields[name]) for name in ('position', 'velocity'))
    state = {name: _read(cx, bodies, fields[name]) for name in ('xpos', 'xquat', 'body_velocity', 'omega')}
    local = tuple((3 * row, 3 * row + 1, 3 * row + 2, row) for row in range(links))
    target, speed, arm = cloth_rigid_coupling._targets(cx, local, dict(fields, **state, active=live))
    loads = cloth_attachment.emit(cx, local, position, velocity, fields['weights'], state['xpos'],
                                  state['body_velocity'], fields['stiffness'], fields['damping'], arm,
                                  state['omega'], live)
    _math._release(cx, position, velocity, arm, live, *state.values())
    force = _scatter(cx, nodes, loads.node_force)
    reaction = _scatter(cx, bodies, loads.anchor_force)
    torque = _scatter(cx, bodies, loads.anchor_torque)
    _math._release(cx, *nodes, *bodies, *loads[3:])
    return Exchange(identity, loads.point_position, loads.point_velocity, target, speed, loads.point_force,
                    force, reaction, torque)


def _sizes(model):
    nodes, faces, seams, bodies, links = model
    return ((nodes, 3), (nodes, 3), (1, 1), (faces, 3), (faces, 1), (faces, 1), (seams, 1), (seams, 1),
            (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3), *((links, 1),) * 5,
            (links, 3), (links, 3), (links, 1), (links, 1))


def build(m, G=1):
    """Specialize only on (node, face, seam, body, attachment) capacities."""
    if min(m) < 1:
        raise ValueError('physical capacities must be positive')
    cx = _conv.Context(G)
    types = tuple(np.int32 if name in _INTS + _MASKS else np.float32 for name in BINDING.reads)
    for name, size, dtype in zip(BINDING.reads, _sizes(m), types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(types) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
               xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
               attachment_seam, body, weights, local_offset, stiffness, damping):
        args = (position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
                xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
                attachment_seam, body, weights, local_offset, stiffness, damping)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
        xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
        attachment_seam, body, weights, local_offset, stiffness, damping, *, G=1, program=None, launch=None):
    """Pack valid snapshots; use one disabled physical row for empty axes."""
    inputs = locals()
    batch, nodes, _ = position.shape
    bodies, links = xpos.shape[1], attachment_id.shape[1]
    model = (nodes, face_id.shape[1], seam_id.shape[1], bodies, links)
    physical = tuple(max(1, size) for size in model)
    data = SimpleNamespace(nenv=batch)
    for name, (rows, width) in zip(BINDING.reads, _sizes(model), strict=True):
        value = np.asarray(inputs[name])
        if name in _MASKS and value.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        if name in _INTS and (value.dtype.kind not in 'iu' or (value >= 2**31).any() or (value < -(2**31)).any()):
            raise ValueError('expected int32-compatible indices and IDs')
        shape = (batch,) if name == 'count' else (batch, rows) if width == 1 else (batch, rows, width)
        if name in ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega'):
            if value.dtype != np.float32 or value.shape != shape:
                raise TypeError('expected matching float32 states')
        value = np.broadcast_to(value, shape)
        if not rows:
            value = np.zeros((batch, 1, *shape[2:]), value.dtype)
        setattr(data, name, value)
    if program is None:
        program = build(physical, G)
    if program.shapes != tuple((128, program.G, *size) for size in _sizes(physical)):
        raise ValueError('incompatible exchange capacities')
    tails = ((links,), *((links, 3),) * 5, (nodes, 3), (bodies, 3), (bodies, 3))
    result = Exchange(*(np.empty((batch, *tail), np.int64 if index == 0 else np.float32)
                        for index, tail in enumerate(tails)))
    chunk = 128 * program.G
    for index, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for dest, output in zip(result, outputs, strict=True):
            part = dest[index * chunk:(index + 1) * chunk]
            if part.size:
                part[:] = output.reshape(chunk, *dest.shape[1:])[:len(part)]
    return result
