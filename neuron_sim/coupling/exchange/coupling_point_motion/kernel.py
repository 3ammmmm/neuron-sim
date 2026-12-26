"""Sample attached points from one device snapshot of rigid body motion."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime.conv import execute_compare_ops as _execute, vector_op as _op, zeros as _zeros
from neuron_sim.coupling.exchange.coupling_point_motion.static import BINDING

Motion = namedtuple('Motion', BINDING.writes)


def emit(cx):
    """Route each body to all matching live points within its own environment."""
    fields = cx.fields
    indices = fields['body_id']
    points = indices.shape[0]
    enabled = cx.binary('mul', fields['valid'], fields['active'])
    live = _zeros(cx, points, 1)
    state = {name: _zeros(cx, points, fields[name].shape[1]) for name in BINDING.reads[:5]}
    for body in range(fields['xpos'].shape[0]):
        match = cx.binary('ge', indices, body)
        upper = cx.binary('le', indices, body)
        cx.issue('mul', match, match, upper)
        cx.issue('mul', match, match, enabled)
        cx.issue('add', live, live, match)
        for name, target in state.items():
            _op(cx, 'put', target, fields[name].rows(body, 1), match)
        _math._release(cx, match, upper)
    cx.release(enabled)

    anchor = _zeros(cx, points, 3)
    for axis in range(3):
        cx.issue('copy_if', anchor.cols(axis), fields['local_anchor'].cols(axis), live)
    position = _math.emit_rotate(cx, anchor, state['xquat'])
    cx.issue('add', position, state['xpos'], position)
    cx.release(state['xpos'])
    cx.issue('sub', anchor, anchor, state['body_ipos'])
    cx.release(state['body_ipos'])
    arm = _math.emit_rotate(cx, anchor, state['xquat'])
    _math._release(cx, anchor, state['xquat'])
    velocity = _math.emit_cross(cx, state['omega'], arm)
    cx.issue('add', velocity, state['body_velocity'], velocity)
    _math._release(cx, arm, state['omega'], state['body_velocity'])
    return Motion(position, velocity, live)


def _sizes(bodies, points):
    return ((bodies, 3), (bodies, 4), *((bodies, 3),) * 3, (points, 1), (points, 3), (points, 1), (points, 1))


def build(m, G=1):
    """Specialize on physical (body, point) capacities, not assignments or masks."""
    if min(m) < 1:
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    types = tuple(np.int32 if name in ('body_id', 'valid', 'active') else np.float32 for name in BINDING.reads)
    for name, size, dtype in zip(BINDING.reads, _sizes(*m), types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(types) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(xpos, xquat, body_ipos, body_velocity, omega, body_id, local_anchor, valid, active):
        inputs = (xpos, xquat, body_ipos, body_velocity, omega, body_id, local_anchor, valid, active)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(xpos, xquat, body_ipos, body_velocity, omega, body_id, local_anchor, valid, active,
        *, G=1, program=None, launch=None):
    """Pack float32 snapshots and return world positions, velocities and boolean validity."""
    inputs = locals()
    batch, bodies, _ = xpos.shape
    if body_id.ndim != 2 or len(body_id) != batch or body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer (env, point) body slots')
    points = body_id.shape[1]
    physical = max(1, bodies), max(1, points)
    data = SimpleNamespace(nenv=batch)
    for name, (rows, width) in zip(BINDING.reads, _sizes(bodies, points), strict=True):
        value = np.asarray(inputs[name])
        shape = (batch, rows) if width == 1 else (batch, rows, width)
        if name == 'body_id':
            if not bodies:
                value = np.full(shape, -1, np.int32)
            elif value.dtype != np.int32:
                packed = value.astype(np.int32)
                packed[packed != value] = -1
                value = packed
        elif name in ('valid', 'active'):
            if value.dtype != bool:
                raise TypeError('expected boolean masks')
        elif value.dtype != np.float32:
            raise TypeError('expected float32 state and offsets')
        if name in ('xpos', 'xquat', 'body_velocity', 'omega') and value.shape != shape:
            raise ValueError('inconsistent body state shapes')
        value = np.broadcast_to(value, shape)
        if not rows:
            value = np.zeros((batch, 1, *shape[2:]), value.dtype)
        setattr(data, name, value)
    if program is None:
        program = build(physical, G)
    if program.shapes != tuple((128, program.G, *size) for size in _sizes(*physical)):
        raise ValueError('incompatible body or point capacity')
    result = Motion(np.empty((batch, points, 3), np.float32), np.empty((batch, points, 3), np.float32),
                    np.empty((batch, points), bool))
    chunk = 128 * program.G
    for index, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for dest, output in zip(result, outputs, strict=True):
            part = dest[index * chunk:(index + 1) * chunk]
            if part.size:
                part[:] = output.reshape(chunk, *dest.shape[1:])[:len(part)]
    return result
